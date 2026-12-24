#!/usr/bin/env python3
"""A.I. Miser - find the strongest currently-free coding models on connected OpenCode providers.

What it does:
  1. Discovers connected providers and available models from the live OpenCode API.
  2. Applies current provider free-tier rules (live provider/month docs, with daily caching).
  3. Looks up coding benchmark scores on Artificial Analysis (public pages, no API key needed).
  4. Prints a chart of the top free provider/model combinations.

Only Python's standard library is required.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import html
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

APP_NAME = "A.I. Miser"
VERSION = "1.0"

CACHE_DIR = Path(os.environ.get("AIMISER_CACHE_DIR", str(Path.home() / ".cache" / "aimiser")))
OPENCODE_DB = Path(
    os.environ.get("OPENCODE_DB", str(Path.home() / ".local" / "share" / "opencode" / "opencode.db"))
)

DEFAULT_TTL = 12 * 60 * 60          # 12h: docs, pricing, AA leaderboard
AA_PAGE_TTL = 7 * 24 * 60 * 60      # 7d: individual AA model pages
OR_QUOTA_TTL = 5 * 60               # unused (live lookup), kept for documentation

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) aimiser/1.0"

URL_OPENCODE_CONSOLE_DOCS = "https://opencode.ai/docs/console/models.md"
OPENCODE_PROBE_SOURCE = "OpenCode client test message"
URL_OPENROUTER_KEY = "https://openrouter.ai/api/v1/key"
URL_GROQ_CHAT = "https://api.groq.com/openai/v1/chat/completions"
URL_GOOGLE_MODEL_BASE = "https://generativelanguage.googleapis.com/v1beta/models/"
URL_GOOGLE_PRICING = "https://ai.google.dev/gemini-api/docs/pricing"
URL_GROQ_LIMITS = "https://console.groq.com/docs/rate-limits"
URL_MISTRAL_TIERS = "https://docs.mistral.ai/deployment/laplateforme/tier/"
URL_OLLAMA_PRICING = "https://ollama.com/pricing"
URL_AA_LEADERBOARD = "https://artificialanalysis.ai/leaderboards/models"
URL_AA_MODEL_BASE = "https://artificialanalysis.ai/models/"

PROVIDER_LABELS = {
    "opencode": "opencode",
    "openrouter": "openrouter",
    "google": "google",
    "groq": "groq",
    "mistral": "mistral",
    "ollama-cloud": "ollama-cloud",
    "github-copilot": "github-copilot",
}

PROVIDER_PRIORITY = {
    "google": 10,
    "opencode": 20,
    "openrouter": 30,
    "groq": 40,
    "github-copilot": 50,
    "mistral": 60,
    "ollama-cloud": 70,
}

AA_SLUG_ALIASES = {
    "hy4-flash": "tencent-hy4-flash",
    "hy4": "tencent-hy4",
    "lfm-3-1-7b": "lfm3-1-7b",
    "gemma-4-31b-it": "gemma-4-31b",
    "gemma-4-26b-a4b-it": "gemma-4-26b-a4b",
}

# Coding benchmarks used for the composite. Each tuple is:
#   (primary key, older fallback key, weight, short label, fallback label)
SCORE_COMPONENTS = [
    ("frontiercode-2-0", "frontiercode", 0.40, "FC2.0", "FC"),
    ("terminalbench-4-1", "terminalbench-4-0", 0.35, "TB4.1", "TB4.0"),
    ("scicode", None, 0.15, "SciCode", ""),
    ("livecodebench", None, 0.10, "LiveCode", ""),
]

WARNINGS: list[str] = []
SOURCE_NOTES: list[str] = []

ANSI = {
    "bold": "\033[1m",
    "dim": "\033[2m",
    "reset": "\033[0m",
    "cyan": "\033[36m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "red": "\033[31m",
    "magenta": "\033[35m",
    "blue": "\033[34m",
}


def color(text: str, code: str, enabled: bool) -> str:
    if not enabled or code not in ANSI:
        return str(text)
    return f"{ANSI[code]}{text}{ANSI['reset']}"


def warn(message: str) -> None:
    if message not in WARNINGS:
        WARNINGS.append(message)


class Progress:
    """Phase progress on stderr, so stdout (chart / --json) stays clean.

    On a TTY this shows a braille-dots spinner with elapsed time (frames
    inlined, in the spirit of benjilx/cli-kit -- no dependency, and no
    fake percentage for these indeterminate phases); otherwise it prints
    one line per phase (useful in cron logs).
    """

    _FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    _INTERVAL = 0.08

    def __init__(self, enabled: bool, spinner: bool, color_enabled: bool = False):
        self.enabled = enabled
        self.spinner = spinner
        self.color_enabled = color_enabled
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start = 0.0
        self._label = ""

    def _spin_line(self, frame: str, elapsed: float) -> str:
        if self.color_enabled:
            return (f"{ANSI['cyan']}{frame}{ANSI['reset']} {self._label}… "
                    f"{ANSI['dim']}{elapsed:.1f}s{ANSI['reset']}")
        return f"{frame} {self._label}… {elapsed:.1f}s"

    def _done_line(self, elapsed: float, ok: bool) -> str:
        mark = "✓" if ok else "✗"
        if self.color_enabled:
            mark = color(mark, "green" if ok else "red", True)
            return f"{mark} {self._label} {ANSI['dim']}({elapsed:.1f}s){ANSI['reset']}"
        return f"{mark} {self._label} ({elapsed:.1f}s)"

    def _spin(self) -> None:
        i = 0
        while not self._stop.is_set():
            elapsed = time.time() - self._start
            frame = self._FRAMES[i % len(self._FRAMES)]
            i += 1
            # \033[K clears to end-of-line so a shrinking frame never leaves residue.
            print(f"\r{self._spin_line(frame, elapsed)}\033[K", end="", file=sys.stderr, flush=True)
            self._stop.wait(self._INTERVAL)

    @contextlib.contextmanager
    def phase(self, label: str):
        if not self.enabled:
            yield
            return
        self._label = label
        self._start = time.time()
        self._stop.clear()
        if self.spinner:
            self._thread = threading.Thread(target=self._spin, daemon=True)
            self._thread.start()
        else:
            print(f"{label}...", file=sys.stderr, flush=True)
        ok = False
        try:
            yield
            ok = True
        finally:
            elapsed = time.time() - self._start
            if self.spinner:
                self._stop.set()
                if self._thread is not None:
                    self._thread.join(timeout=1)
                print(f"\r{self._done_line(elapsed, ok)}\033[K", file=sys.stderr, flush=True)
            else:
                print(f"{label} done ({elapsed:.1f}s)", file=sys.stderr, flush=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def safe_filename(value: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_.-]+", "_", value)
    return s[:100] or "item"


def cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / safe_filename(name)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_json_atomic(path: Path, data) -> None:
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=1))


def read_cached(name: str) -> tuple[str, float] | None:
    path = cache_path(name)
    try:
        if path.exists():
            return path.read_text(encoding="utf-8", errors="replace"), path.stat().st_mtime
    except OSError:
        pass
    return None


def fetch_text(
    url: str,
    ctx: dict,
    *,
    cache_key: str,
    ttl: int = DEFAULT_TTL,
    headers: dict | None = None,
    timeout: int = 25,
) -> tuple[str, dict]:
    """Fetch text with a disk cache. Falls back to stale cache on network errors."""
    offline = bool(ctx.get("offline"))
    refresh = bool(ctx.get("refresh"))
    path = cache_path(cache_key)
    now = time.time()
    cached = read_cached(cache_key)
    if cached is not None:
        text, mtime = cached
        age = now - mtime
        if offline or (not refresh and age <= ttl):
            return text, {"url": url, "cached": True, "stale": age > ttl, "age": age, "path": str(path)}
    if offline:
        if cached is not None:
            text, mtime = cached
            warn(f"Offline mode: using stale cache for {url}")
            return text, {"url": url, "cached": True, "stale": True, "age": now - mtime, "path": str(path)}
        raise RuntimeError(f"offline cache miss for {url}")

    req_headers = {"User-Agent": UA, "Accept": "*/*"}
    if headers:
        req_headers.update(headers)
    try:
        req = urllib.request.Request(url, headers=req_headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        write_text_atomic(path, raw)
        return raw, {"url": url, "cached": False, "stale": False, "age": 0, "path": str(path)}
    except Exception as exc:  # noqa: BLE001
        if cached is not None:
            text, mtime = cached
            warn(f"Network fetch failed for {url} ({exc}); using cached copy.")
            return text, {"url": url, "cached": True, "stale": True, "age": now - mtime, "path": str(path)}
        raise RuntimeError(f"fetch failed for {url}: {exc}") from exc


def http_json_live(url: str, headers: dict | None = None, timeout: int = 15):
    req_headers = {"User-Agent": UA, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _parse_json_safe(raw: bytes):
    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return None


def http_post_json_live(url: str, headers: dict | None = None, payload: dict | None = None, timeout: int = 15):
    """POST JSON and return (status, lower-cased headers, parsed body).

    Auth is sent only in headers supplied by the caller -- never in the URL,
    never logged, and never cached. Network errors return status=None so
    callers can treat the result as inconclusive rather than exhausted.
    """
    req_headers = {"User-Agent": UA, "Accept": "application/json", "Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, _parse_json_safe(resp.read(65536))
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        try:
            raw = exc.read(65536)
        except Exception:  # noqa: BLE001
            raw = b""
        return exc.code, hdrs, _parse_json_safe(raw)
    except Exception:  # noqa: BLE001
        return None, {}, None


def make_quota(status: str = "unknown", note: str = "", source: str = "",
               remaining=None, limit=None, window=None) -> dict:
    """Live quota state for one provider/model route. Contains no secrets."""
    return {
        "status": status,
        "note": note,
        "source": source,
        "remaining": remaining,
        "limit": limit,
        "window": window,
        "checked_at": now_iso() if status != "unknown" else None,
    }


def quota_exhausted(cand: dict) -> bool:
    return ((cand.get("quota") or {}).get("status") == "exhausted")


def _redact(text, secrets) -> str:
    """Strip any credential values that might appear in provider error text."""
    out = str(text or "")
    for secret in secrets or []:
        if isinstance(secret, str) and len(secret) >= 8:
            out = out.replace(secret, "***")
    return out


def _cred_secrets(creds: dict, pid: str | None) -> list[str]:
    entry = (creds or {}).get(pid or "") or {}
    if not isinstance(entry, dict):
        return []
    return [v for v in entry.values() if isinstance(v, str) and len(v) >= 8]


def _cred_value(creds: dict, pid: str, *fields: str) -> str | None:
    entry = (creds or {}).get(pid) or {}
    if not isinstance(entry, dict):
        return None
    for field in fields:
        value = entry.get(field)
        if isinstance(value, str) and value:
            return value
    return None


def _header_int(headers: dict, name: str) -> int | None:
    raw = (headers or {}).get(name)
    try:
        return int(float(raw)) if raw is not None else None
    except (TypeError, ValueError):
        return None


def html_to_text(raw: str) -> str:
    t = re.sub(r"<script\b.*?</script>|<style\b.*?</style>", " ", raw, flags=re.S | re.I)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    # Some docs pages embed escaped Markdown/tables that become tags after unescaping.
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def normalize_identifier(value: str) -> str:
    s = (value or "").strip().lower()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = s.replace("+", " ")
    s = s.replace(".", "-").replace("_", "-")
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s


def slug_from_model_id(model_id: str) -> str:
    s = (model_id or "").strip().lower()
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    s = re.sub(r":(free|tee|nitro|extended|online)$", "", s)
    s = normalize_identifier(s)
    s = re.sub(r"-(free|latest)$", "", s)
    return s


def slug_from_model_name(name: str) -> str:
    s = re.sub(r"\([^)]*\)", " ", name or "")
    s = re.sub(r"\bfree\b", " ", s, flags=re.I)
    s = re.sub(r"\blatest\b", " ", s, flags=re.I)
    s = normalize_identifier(s)
    return s


def clean_display_name(name: str) -> str:
    s = re.sub(r"\s*\([^)]*\)\s*$", "", name or "")
    s = re.sub(r"\s+free\s*$", "", s, flags=re.I)
    return s.strip() or (name or "")


def fmt_context(n) -> str:
    if not is_number(n) or n <= 0:
        return "—"
    n = int(n)
    if n >= 1_000_000:
        value = n / 1_000_000
        return (f"{value:.1f}" if value < 10 else f"{value:.0f}") + "M"
    if n >= 1000:
        value = n / 1000
        return (f"{value:.0f}" if value >= 10 else f"{value:.1f}") + "K"
    return str(n)


def fmt_num(value) -> str:
    if not is_number(value):
        return "—"
    v = float(value)
    if v.is_integer():
        return str(int(v))
    return f"{v:.1f}"


# ---------------------------------------------------------------------------
# OpenCode discovery + local credential metadata
# ---------------------------------------------------------------------------


def find_opencode_cli() -> str | None:
    env_cli = os.environ.get("OPENCODE_CLI")
    if env_cli and Path(env_cli).expanduser().exists():
        return str(Path(env_cli).expanduser())
    for name in ("opencode-cli", "opencode"):
        found = shutil.which(name)
        if found:
            return found
    patterns = [
        "/Applications/OpenCode.app/Contents/Resources/opencode-cli",
        str(Path.home() / "Applications/OpenCode.app/Contents/Resources/opencode-cli"),
        str(Path.home() / "Library/Application Support/ai.opencode.desktop/cli/*/opencode-cli"),
        str(Path.home() / ".local/share/opencode/cli/*/opencode-cli"),
        str(Path.home() / ".config/opencode/cli/*/opencode-cli"),
    ]
    matches: list[Path] = []
    for pattern in patterns:
        for p in glob.glob(pattern):
            path = Path(p)
            if path.is_file() and os.access(path, os.X_OK):
                matches.append(path)
    if matches:
        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return str(matches[0])
    return None


def sanitize_provider(p: dict) -> dict:
    return {"id": p.get("id") or p.get("integrationID"), "name": p.get("name") or p.get("id")}


def sanitize_model(m: dict) -> dict:
    keys = [
        "id", "modelID", "providerID", "type", "family", "name", "capabilities",
        "time", "cost", "status", "enabled", "limit",
    ]
    out = {k: m.get(k) for k in keys if k in m}
    return out


def load_credentials() -> dict:
    """Return integration_id -> parsed credential JSON. Never print or cache this."""
    if not OPENCODE_DB.exists():
        return {}
    try:
        uri = f"file:{OPENCODE_DB}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=3)
        try:
            rows = con.execute(
                "select integration_id, value from credential where active=1"
            ).fetchall()
        finally:
            con.close()
        creds = {}
        for integration_id, value in rows:
            if not integration_id:
                continue
            try:
                creds[integration_id] = json.loads(value) if isinstance(value, str) else (value or {})
            except (TypeError, ValueError):
                creds[integration_id] = {}
        return creds
    except Exception as exc:  # noqa: BLE001
        warn(f"Could not read OpenCode credential metadata: {exc}")
        return {}


def load_opencode_snapshot(ctx: dict, creds: dict) -> tuple[list[dict], list[dict], str]:
    cache_file = cache_path("opencode_snapshot.json")
    cli = find_opencode_cli()
    if cli and not ctx.get("offline"):
        try:
            def call(endpoint: str):
                proc = subprocess.run(
                    [cli, "api", "get", endpoint],
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
                if proc.returncode != 0:
                    raise RuntimeError((proc.stderr or proc.stdout or "command failed").strip()[:200])
                return json.loads(proc.stdout)

            providers_raw = call("/api/provider")
            models_raw = call("/api/model")
            providers_data = providers_raw.get("data", providers_raw) if isinstance(providers_raw, dict) else providers_raw
            models_data = models_raw.get("data", models_raw) if isinstance(models_raw, dict) else models_raw
            providers = [sanitize_provider(p) for p in providers_data if isinstance(p, dict)]
            models = [sanitize_model(m) for m in models_data if isinstance(m, dict)]
            snapshot = {"fetched_at": now_iso(), "providers": providers, "models": models}
            write_json_atomic(cache_file, snapshot)
            return providers, models, "live OpenCode API"
        except Exception as exc:  # noqa: BLE001
            warn(f"OpenCode API unavailable ({exc}); falling back to cached snapshot/credentials.")

    if cache_file.exists():
        try:
            snapshot = json.loads(cache_file.read_text(encoding="utf-8"))
            return snapshot.get("providers", []), snapshot.get("models", []), "cached OpenCode snapshot"
        except Exception as exc:  # noqa: BLE001
            warn(f"Could not read cached OpenCode snapshot: {exc}")

    # Last resort: connected provider IDs from credentials; no model catalog.
    providers = [{"id": pid, "name": pid} for pid in creds.keys()]
    return providers, [], "OpenCode credential table only (no model catalog)"


def provider_label(pid: str, api_name: str | None = None) -> str:
    return PROVIDER_LABELS.get(pid) or (api_name or pid)


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------


def _cost_pair(model: dict | None) -> tuple[float, float] | None:
    cost = (model or {}).get("cost")
    row = cost[0] if isinstance(cost, list) and cost else cost
    if not isinstance(row, dict):
        return None
    inp, out = row.get("input"), row.get("output")
    if is_number(inp) and is_number(out):
        return float(inp), float(out)
    return None


def is_zero_cost(model: dict) -> bool:
    pair = _cost_pair(model)
    return bool(pair and pair[0] == 0 and pair[1] == 0)


def is_coding_capable(model: dict) -> bool:
    mtype = (model.get("type") or "chat").lower()
    if mtype not in ("chat", "language", "text"):
        return False
    caps = model.get("capabilities") or {}
    if caps.get("tools") is not True:
        return False
    inputs = caps.get("input") or []
    outputs = caps.get("output") or []
    if inputs and "text" not in inputs:
        return False
    if outputs and "text" not in outputs:
        return False
    return True


def models_for_provider(models: list[dict], pid: str) -> list[dict]:
    result = []
    for m in models:
        if m.get("providerID") != pid:
            continue
        if m.get("status") == "deprecated":
            continue
        if m.get("enabled") is False:
            continue
        result.append(m)
    return result


def make_candidate(
    pid: str,
    provider: str,
    model: dict | None,
    *,
    model_id: str | None = None,
    model_name: str | None = None,
    display_name: str | None = None,
    context=None,
    free_note: str = "",
    free_details: str = "",
    source: str = "",
    match_slug: str | None = None,
    quota: dict | None = None,
) -> dict:
    if model:
        model_id = model_id or model.get("id") or model.get("modelID")
        model_name = model_name or model.get("name") or model_id
        if context is None:
            context = (model.get("limit") or {}).get("context")
    return {
        "provider_id": pid,
        "provider": provider,
        "model_id": model_id or "",
        "model_name": model_name or model_id or "",
        "display_name": display_name or clean_display_name(model_name or model_id or ""),
        "context": context,
        "cost": (sum(_cost_pair(model)) if model and _cost_pair(model) else None),
        "free_note": free_note.strip(" ;·"),
        "free_details": (free_details or free_note).strip(),
        "source": source,
        "match_slug": match_slug,
        "quota": quota or make_quota(),
    }


# ---------------------------------------------------------------------------
# Provider free-tier rules
# ---------------------------------------------------------------------------


def parse_console_free_notes(markdown: str) -> list[tuple[tuple[str, ...], str, str]]:
    m = re.search(r"###\s+Free models\s*(.*?)(?=\n###\s|\Z)", markdown, re.S)
    notes = []
    if not m:
        return notes
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line.startswith("- "):
            continue
        full = line[2:].strip()
        name_part = re.split(r"\s+(?:is|are)\s+", full, maxsplit=1)[0].strip()
        tokens = tuple(t for t in re.findall(r"[a-z0-9]+", normalize_identifier(name_part)) if t != "free")
        if tokens:
            notes.append((tokens, name_part, full))
    return notes


def match_console_note(notes, model: dict):
    mtokens = set(re.findall(r"[a-z0-9]+", normalize_identifier(
        f"{model.get('name', '')} {model.get('id', '')}"
    )))
    mtokens.discard("free")
    best = None
    for tokens, name_part, full in notes:
        if tokens and set(tokens).issubset(mtokens):
            if best is None or len(tokens) > len(best[0]):
                best = (tokens, name_part, full)
    return best


def short_console_note(full: str) -> str:
    tags = []
    rules = [
        ("zero-retention", "zero-retention"),
        ("certain regions", "region-limited"),
        ("daily request limit", "daily request limit"),
        ("stealth model", "stealth model"),
        ("limited time", "limited-time"),
        ("does not use your data for training", "no training on data"),
    ]
    for needle, tag in rules:
        if needle in full.lower() and tag not in tags:
            # zero-retention already implies no-training; avoid redundant duplicate tags
            if tag == "no training on data" and "zero-retention" in tags:
                continue
            tags.append(tag)
    if tags:
        return ", ".join(tags)
    return full[:72] + ("…" if len(full) > 72 else "")


def rule_opencode(pid, label, pmodels, ctx, creds):
    notes = []
    try:
        doc, _ = fetch_text(URL_OPENCODE_CONSOLE_DOCS, ctx, cache_key="opencode_console_models.md")
        notes = parse_console_free_notes(doc)
    except Exception as exc:  # noqa: BLE001
        warn(f"OpenCode free-model docs unavailable ({exc}); using live zero-cost catalog only.")

    free = []
    for m in pmodels:
        if not is_zero_cost(m) or not is_coding_capable(m):
            continue
        matched = match_console_note(notes, m)
        full_note = matched[2] if matched else (
            "Free in the live OpenCode catalog for a limited time; check OpenCode Console docs for current terms."
        )
        note = short_console_note(full_note) if matched else "zero-cost live catalog"
        free.append(make_candidate(
            pid, label, m,
            free_note=note,
            free_details=full_note,
            source=URL_OPENCODE_CONSOLE_DOCS,
        ))
    summary = "Live zero-cost catalog; limited-time campaign models, some with daily caps/region limits."
    return free, summary, URL_OPENCODE_CONSOLE_DOCS, "ok" if free else "none-found"


def get_openrouter_quota(ctx: dict, creds: dict) -> dict | None:
    if ctx.get("offline"):
        return None
    key = (creds.get("openrouter") or {}).get("key")
    if not key:
        return None
    try:
        payload = http_json_live(
            URL_OPENROUTER_KEY,
            headers={"Authorization": f"Bearer {key}"},
            timeout=12,
        )
        data = payload.get("data", payload) if isinstance(payload, dict) else {}
        fdr = data.get("free_model_daily_requests")
        if isinstance(fdr, dict):
            return {
                "used": fdr.get("used"),
                "limit": fdr.get("limit"),
                "remaining": fdr.get("remaining"),
                "is_free_tier": data.get("is_free_tier"),
            }
    except Exception as exc:  # noqa: BLE001
        warn(f"OpenRouter live quota lookup failed ({type(exc).__name__}); continuing without quota.")
    return None


def openrouter_quota_note(quota: dict | None) -> str:
    if not quota:
        return ""
    rem, lim = quota.get("remaining"), quota.get("limit")
    if is_number(rem) and is_number(lim):
        return f"{int(rem)}/{int(lim)} free req left today"
    return ""


def openrouter_candidate_quota(quota: dict | None) -> dict:
    if not quota:
        return make_quota("unknown", "Live OpenRouter quota unavailable.", URL_OPENROUTER_KEY)
    rem, lim = quota.get("remaining"), quota.get("limit")
    note = openrouter_quota_note(quota)
    if is_number(rem) and rem == 0:
        return make_quota("exhausted", note or "Daily free-model quota exhausted.",
                          URL_OPENROUTER_KEY, remaining=rem, limit=lim, window="day")
    if is_number(rem):
        return make_quota("ok", note, URL_OPENROUTER_KEY, remaining=rem, limit=lim, window="day")
    return make_quota("unknown", note, URL_OPENROUTER_KEY, remaining=rem, limit=lim, window="day")


def rule_openrouter(pid, label, pmodels, ctx, creds):
    quota = get_openrouter_quota(ctx, creds)
    qnote = openrouter_quota_note(quota)
    cand_quota = openrouter_candidate_quota(quota)
    router_ids = {"openrouter/auto", "openrouter/fusion", "openrouter/pareto-code"}
    free = []
    for m in pmodels:
        mid = m.get("id") or ""
        if not is_coding_capable(m):
            continue
        is_free_route = mid.endswith(":free") or mid == "openrouter/free"
        if not is_free_route or mid in router_ids:
            continue
        if mid == "openrouter/free":
            base_note = "free-model router (routes across free models)"
        else:
            base_note = ":free route"
        note = base_note + (f"; {qnote}" if qnote else "")
        free.append(make_candidate(
            pid, label, m,
            free_note=note,
            free_details=f"OpenRouter free model route ({mid}); {qnote or 'rate-limited free tier'}.",
            source=URL_OPENROUTER_KEY,
            quota=dict(cand_quota),
        ))
    if quota and is_number(quota.get("remaining")) and quota.get("remaining") == 0:
        qsummary = f"Daily free-model quota exhausted ({qnote})."
    elif qnote:
        qsummary = f"Live free-model quota: {qnote}."
    else:
        qsummary = "Free models are rate-limited; daily cap depends on account credits (live quota unavailable)."
    summary = f"{len(free)} free routes; {qsummary}"
    status = "exhausted" if quota and quota.get("remaining") == 0 else ("ok" if free else "none-found")
    return free, summary, URL_OPENROUTER_KEY, status


def parse_google_pricing(raw: str) -> dict:
    text = html_to_text(raw)
    heads = list(re.finditer(r"## ([^#{}]+?) \{#([A-Za-z0-9_.\-]+)\}", text))
    sections = {}
    for i, m in enumerate(heads):
        title = m.group(1).strip()
        hid = m.group(2).strip()
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[m.end():end]
        batch_idx = body.find(" Batch Feature")
        std = body[:batch_idx] if batch_idx >= 0 else body
        im = re.search(r"Input price(?: \([^)]*\))?\s+(Free of charge|Not available|Not supported)", std)
        om = re.search(r"Output price(?: \([^)]*\))?\s+(Free of charge|Not available|Not supported)", std)
        is_free = bool(im and om and im.group(1) == "Free of charge" and om.group(1) == "Free of charge")
        paid_in = re.search(r"Input price(?: \([^)]*\))?\s+(?:Free of charge|Not available|Not supported)\s+(\$[0-9.]+|Free of charge|Not available|Not supported)", std)
        paid_out = re.search(r"Output price(?: \([^)]*\))?\s+(?:Free of charge|Not available|Not supported)\s+(\$[0-9.]+|Free of charge|Not available|Not supported)", std)
        paid_free = bool(
            paid_in and paid_out
            and paid_in.group(1) in ("Free of charge", "$0", "$0.00")
            and paid_out.group(1) in ("Free of charge", "$0", "$0.00")
        )
        improve = bool(re.search(r"Used to improve our products\s*\[Yes\]", std))
        sections[hid] = {
            "title": title,
            "free": is_free,
            "paid_free": paid_free,
            "improve": improve,
            "input": im.group(1) if im else None,
            "output": om.group(1) if om else None,
            "paid_input": paid_in.group(1) if paid_in else None,
            "paid_output": paid_out.group(1) if paid_out else None,
        }
    return sections


def rule_google(pid, label, pmodels, ctx, creds):
    try:
        raw, _ = fetch_text(URL_GOOGLE_PRICING, ctx, cache_key="google_pricing.html")
        sections = parse_google_pricing(raw)
    except Exception as exc:  # noqa: BLE001
        warn(f"Google pricing docs unavailable ({exc}); using zero-cost model metadata only.")
        sections = {}

    billing = google_billing_tier(ctx, creds)
    if billing == "paid":
        summary = (
            "Connected Google API key is on a billed tier, so Gemini/Gemma usage is charged "
            "at paid rates and is not recommended as free. OpenCode's title-bar cost counter "
            "uses those paid catalog prices."
        )
        return [], summary, URL_GOOGLE_PRICING, "no-free-tier"

    free = []
    for m in pmodels:
        mid = m.get("id") or ""
        if not is_coding_capable(m):
            continue
        info = sections.get(mid)
        # Gemma models are grouped under the "gemma-4" section on Google's pricing page.
        if info is None and mid.startswith("gemma-4"):
            info = sections.get("gemma-4")
        if info is not None:
            if not info.get("free"):
                continue
            if billing == "paid" and not info.get("paid_free"):
                continue
            improved = bool(info.get("improve"))
            note = "free tier ($0)"
            if billing == "free":
                note += "; unpaid key verified"
            if improved:
                note += "; data may be used to improve products"
            note += "; limits vary (AI Studio)"
            details = (
                f"Google Gemini API Free tier: input/output free of charge for {mid} "
                f"({'prompts may be used to improve Google products' if improved else 'see Google terms'}). "
                "Rate limits vary by model/account; check AI Studio."
            )
            free.append(make_candidate(pid, label, m, free_note=note, free_details=details, source=URL_GOOGLE_PRICING))
        elif is_zero_cost(m) and billing != "paid":
            free.append(make_candidate(
                pid, label, m,
                free_note="free tier ($0); limits vary (AI Studio)",
                free_details="Zero-cost model in live OpenCode catalog and Google pricing lists it as free of charge.",
                source=URL_GOOGLE_PRICING,
            ))
    billing_note = {
        "free": " Connected key verified on Google's unpaid free tier.",
        "paid": " Connected key is billed, so free-tier prices do not apply.",
        "unknown": " Google billing tier could not be verified; free-tier pricing assumed.",
    }.get(billing, "")
    summary = (
        f"{len(free)} free-tier models parsed from Google pricing docs; free-tier rate limits vary by "
        "model/account (check AI Studio), some prompts may be used to improve products. "
        "Quota checks here cover only the AI Studio API-key pool OpenCode routes through; "
        "Antigravity's weekly agent quota (and Vertex AI quota) are separate pools and are not checked."
        + billing_note
    )
    return free, summary, URL_GOOGLE_PRICING, "ok" if free else "none-found"


def parse_groq_free_limits(raw: str, pmodels: list[dict]) -> dict:
    text = html_to_text(raw)
    i = text.find("Free Plan Limits")
    if i < 0:
        return {}
    j = text.find("Rate Limit Headers", i)
    if j < 0:
        j = i + 6000
    section = text[i:j]
    limits = {}
    for m in pmodels:
        mid = m.get("id") or ""
        pat = re.escape(mid) + r"\s+(\d+)\s+(\d+)\s+([\d.]+[KMG]?|-)\s+([\d.]+[KMG]?|-)"
        mm = re.search(pat, section)
        if mm:
            limits[mid] = {
                "rpm": mm.group(1),
                "rpd": mm.group(2),
                "tpm": mm.group(3),
                "tpd": mm.group(4),
            }
    return limits


def rule_groq(pid, label, pmodels, ctx, creds):
    limits = {}
    try:
        raw, _ = fetch_text(URL_GROQ_LIMITS, ctx, cache_key="groq_rate_limits.html")
        limits = parse_groq_free_limits(raw, pmodels)
    except Exception as exc:  # noqa: BLE001
        warn(f"Groq rate-limit docs unavailable ({exc}).")

    free = []
    for m in pmodels:
        mid = m.get("id") or ""
        if not is_coding_capable(m):
            continue
        lim = limits.get(mid)
        if lim:
            note = f"Free plan: {lim['rpm']} RPM / {lim['rpd']} RPD / {lim['tpm']} TPM / {lim['tpd']} TPD"
            details = f"Groq Free plan limits for {mid}: {lim['rpm']} RPM, {lim['rpd']} RPD, {lim['tpm']} TPM, {lim['tpd']} TPD."
            free.append(make_candidate(pid, label, m, free_note=note, free_details=details, source=URL_GROQ_LIMITS))
        elif is_zero_cost(m):
            free.append(make_candidate(
                pid, label, m,
                free_note="zero-cost model in live catalog (verify Groq free-plan limits)",
                free_details="Zero-cost in live OpenCode catalog; no matching row in Groq's parsed free-plan table.",
                source=URL_GROQ_LIMITS,
            ))
    summary = (
        f"{len(free)} Free-plan models with parsed rate limits."
        if limits else "Could not parse Groq Free-plan table; using zero-cost fallback."
    )
    return free, summary, URL_GROQ_LIMITS, "ok" if free else "none-found"


def rule_mistral(pid, label, pmodels, ctx, creds):
    try:
        raw, _ = fetch_text(URL_MISTRAL_TIERS, ctx, cache_key="mistral_tier.html")
        text = html_to_text(raw)
    except Exception as exc:  # noqa: BLE001
        warn(f"Mistral tier docs unavailable ({exc}).")
        return [], "Could not verify Mistral free-tier/API availability.", URL_MISTRAL_TIERS, "error"

    if re.search(r"no API usage|fail with HTTP status 402", text, re.I):
        summary = "No free API usage on Mistral Free plan (API requests fail with HTTP 402; enable pay-as-you-go)."
        return [], summary, URL_MISTRAL_TIERS, "no-free-tier"

    free = []
    for m in pmodels:
        if is_zero_cost(m) and is_coding_capable(m):
            free.append(make_candidate(
                pid, label, m,
                free_note="zero-cost model in live catalog",
                free_details="Zero-cost model; Mistral docs no longer state that free mode excludes API usage. Verify plan limits.",
                source=URL_MISTRAL_TIERS,
            ))
    summary = (
        f"{len(free)} zero-cost models detected; verify Mistral plan terms."
        if free else "Mistral docs do not indicate any free API tier for these models."
    )
    return free, summary, URL_MISTRAL_TIERS, "ok" if free else "no-free-tier"


def rule_ollama(pid, label, pmodels, ctx, creds):
    try:
        raw, _ = fetch_text(URL_OLLAMA_PRICING, ctx, cache_key="ollama_pricing.html")
        text = html_to_text(raw)
    except Exception as exc:  # noqa: BLE001
        warn(f"Ollama pricing docs unavailable ({exc}).")
        return [], "Could not verify Ollama Cloud free-tier availability.", URL_OLLAMA_PRICING, "error"

    pay_per_token = bool(re.search(r"pay per token|buy usage credits|usage credits", text, re.I))
    has_free = bool(re.search(r"\bfree\b|\bno cost\b|\bincluded credits\b", text, re.I)) and not pay_per_token
    if re.search(r"Pay as you go \$?0.*?Pay per token", text, re.I) or (pay_per_token and not has_free):
        summary = (
            "No free API tier: $0 pay-as-you-go subscription billed per token via usage credits "
            "(models.dev zero-cost metadata for Beam is stale; pricing page lists paid token rates)."
        )
        return [], summary, URL_OLLAMA_PRICING, "no-free-tier"

    free = []
    for m in pmodels:
        if is_zero_cost(m) and is_coding_capable(m):
            free.append(make_candidate(
                pid, label, m,
                free_note="zero-cost model metadata (verify Ollama billing)",
                free_details="Zero-cost in live OpenCode catalog; Ollama pricing page did not clearly exclude free usage.",
                source=URL_OLLAMA_PRICING,
            ))
    summary = f"{len(free)} zero-cost models detected; verify Ollama billing terms." if free else (
        "No free API tier detected; Ollama Cloud is pay-as-you-go per token."
    )
    return free, summary, URL_OLLAMA_PRICING, "ok" if free else "no-free-tier"


def load_copilot_meta(ctx: dict, creds: dict) -> dict | None:
    cache_file = cache_path("copilot_meta.json")
    cached = None
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            cached = None
    if ctx.get("offline"):
        if cached:
            warn("Offline mode: using cached GitHub Copilot plan/quota metadata.")
            return cached
        return None
    token = (creds.get("github-copilot") or {}).get("access") or (creds.get("github-copilot") or {}).get("token")
    if not token:
        if cached:
            return cached
        return None
    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "opencode",
        "Accept": "application/json",
        "Editor-Version": "opencode/2.5.1",
        "Copilot-Integration-Id": "vscode-chat",
    }
    try:
        user = http_json_live("https://api.github.com/copilot_internal/user", headers=headers, timeout=15)
        models_payload = http_json_live("https://api.githubcopilot.com/models", headers=headers, timeout=15)
        quotas = {}
        for name, snap in (user.get("quota_snapshots") or {}).items():
            if not isinstance(snap, dict):
                continue
            quotas[name] = {
                "remaining": snap.get("quota_remaining"),
                "entitlement": snap.get("entitlement"),
                "percent_remaining": snap.get("percent_remaining"),
                "unlimited": snap.get("unlimited"),
            }
        free_routes = []
        for item in models_payload.get("data", []) if isinstance(models_payload, dict) else []:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or "")
            if "free" not in mid.lower():
                continue
            caps = item.get("capabilities") or {}
            limits = caps.get("limits") or {}
            free_routes.append({
                "id": mid,
                "name": item.get("name") or mid,
                "family": caps.get("family"),
                "context": limits.get("max_context_window_tokens"),
                "max_output": limits.get("max_output_tokens"),
                "tool_calls": bool((caps.get("supports") or {}).get("tool_calls")),
            })
        meta = {
            "fetched_at": now_iso(),
            "sku": user.get("access_type_sku"),
            "plan": user.get("copilot_plan"),
            "quotas": quotas,
            "free_routes": free_routes,
        }
        write_json_atomic(cache_file, meta)
        meta["_live"] = True  # set after caching so the cache file stays clean
        return meta
    except Exception as exc:  # noqa: BLE001
        if cached:
            warn(f"GitHub Copilot API unavailable ({type(exc).__name__}); using cached plan/quota metadata.")
            return cached
        warn(f"GitHub Copilot API unavailable ({type(exc).__name__}); cannot verify free plan.")
        return None


def copilot_quota_note(meta: dict) -> str:
    quotas = meta.get("quotas") or {}
    parts = []
    short = {"chat": "chat", "completions": "completions", "premium_interactions": "premium"}
    for key in ("chat", "completions", "premium_interactions"):
        q = quotas.get(key)
        if not isinstance(q, dict):
            continue
        rem, ent = q.get("remaining"), q.get("entitlement")
        if is_number(rem) or is_number(ent):
            parts.append(f"{short[key]} {fmt_num(rem)}/{fmt_num(ent)}")
    return ", ".join(parts)


def copilot_candidate_quota(meta: dict) -> dict:
    """Quota governing the Copilot Free auto route.

    The free auto route is served from the `chat` pool, not the
    `premium_interactions` pool (which can legitimately read 0/0 on a Free
    plan), so only the chat snapshot decides exhaustion here. A zero in a
    cached snapshot does not verify current exhaustion (it may be stale),
    so only a live-fetched snapshot (`_live`) can mark this exhausted;
    anything unverified is assumed usable.
    """
    quotas = meta.get("quotas") or {}
    snap = quotas.get("chat") if isinstance(quotas.get("chat"), dict) else None
    source = "https://api.github.com/copilot_internal/user"
    checked = meta.get("fetched_at")
    if snap is None:
        q = make_quota("unknown", copilot_quota_note(meta), source)
        q["checked_at"] = q["checked_at"] or checked
        return q
    rem, ent = snap.get("remaining"), snap.get("entitlement")
    note = copilot_quota_note(meta) or "Copilot chat quota snapshot unavailable."
    if snap.get("unlimited"):
        q = make_quota("ok", note, source, remaining=rem, limit=ent, window="chat")
    elif is_number(rem) and rem == 0 and meta.get("_live"):
        q = make_quota("exhausted", note, source, remaining=rem, limit=ent, window="chat")
    elif is_number(rem) and rem == 0:
        q = make_quota("unknown", note + " (cached snapshot; exhaustion not verified live, assuming usable)",
                       source, remaining=rem, limit=ent, window="chat")
    elif is_number(rem):
        q = make_quota("ok", note, source, remaining=rem, limit=ent, window="chat")
    else:
        q = make_quota("unknown", note, source, remaining=rem, limit=ent, window="chat")
    q["checked_at"] = checked or q["checked_at"]
    return q


def rule_github_copilot(pid, label, pmodels, ctx, creds):
    meta = load_copilot_meta(ctx, creds)
    if not meta:
        return [], "Could not verify Copilot plan/quota (API unavailable).", "https://api.github.com/copilot_internal/user", "error"
    sku = str(meta.get("sku") or "")
    qnote = copilot_quota_note(meta)
    is_free_plan = "free" in sku.lower()
    if not is_free_plan:
        summary = f"Connected Copilot plan is not Free (SKU: {sku or 'unknown'}); skipping free-tier recommendation."
        return [], summary, "https://api.github.com/copilot_internal/user", "no-free-tier"

    auto_model = next((m for m in pmodels if (m.get("id") or "") == "auto"), None)
    if auto_model is None:
        auto_model = next((m for m in pmodels if is_coding_capable(m)), None)
    if auto_model is None:
        return [], "Copilot Free verified, but OpenCode exposes no compatible Copilot model.", "https://api.github.com/copilot_internal/user", "none-found"

    free_routes = meta.get("free_routes") or []
    route = free_routes[0] if free_routes else None
    route_name = (route or {}).get("name") or "Free auto route"
    route_family = (route or {}).get("family") or ""
    match_slug = normalize_identifier(route_family) if route_family else slug_from_model_name(route_name)
    # If family is not present, try the display name; AA pages use gpt-5-6-luna for GPT-5.6 Luna.
    if route_name and not match_slug:
        match_slug = slug_from_model_name(route_name)
    context = (route or {}).get("context") or (auto_model.get("limit") or {}).get("context")
    note = f"Copilot Free auto → {route_name}" + (f"; {qnote}" if qnote else "")
    details = (
        f"GitHub Copilot Free (SKU: {sku}). OpenCode model 'auto' maps to Copilot Free route "
        f"'{route_name}' (API id: {(route or {}).get('id', 'unknown')})."
        + (f" Live quota snapshot: {qnote}." if qnote else "")
    )
    cand_quota = copilot_candidate_quota(meta)
    cand = make_candidate(
        pid, label, auto_model,
        display_name=f"Auto → {route_name}" if route else "Auto",
        context=context,
        free_note=note,
        free_details=details,
        source="https://api.github.com/copilot_internal/user",
        match_slug=match_slug or None,
        quota=cand_quota,
    )
    exhausted = cand_quota.get("status") == "exhausted"
    summary = "Copilot Free verified" + (f"; live quota: {qnote}." if qnote else ".")
    if exhausted:
        summary += " Chat quota exhausted; route excluded from recommendations."
    return [cand], summary, "https://api.github.com/copilot_internal/user", "exhausted" if exhausted else "ok"


def rule_generic(pid, label, pmodels, ctx, creds):
    free = [
        make_candidate(
            pid, label, m,
            free_note="zero-cost live catalog (generic rule; verify provider free-tier terms)",
            free_details="No provider-specific free-tier rule; detected from zero input/output cost in live model metadata.",
            source="OpenCode live model catalog",
        )
        for m in pmodels if is_zero_cost(m) and is_coding_capable(m)
    ]
    return free, f"Generic zero-cost detection ({len(free)} model{'s' if len(free) != 1 else ''}); verify provider terms.", "OpenCode live model catalog", "ok" if free else "none-found"


# ---------------------------------------------------------------------------
# Live quota probes for providers without a usage/quota endpoint
#
# OpenRouter and GitHub Copilot expose account usage directly and are handled
# passively in their rules above. Google, Groq and OpenCode do not publish
# remaining quota for an API key/OAuth token, so (unless --skip-quota-probes
# or --offline) free routes get a minimal live check:
#   200             -> route currently usable ("ok")
#   verified daily exhaustion (explicit zero daily quota, or OpenCode's
#                    free-limit refusal from a client test message) -> "exhausted" (excluded)
#   any other 429   -> "limited" (flagged, but kept: exhaustion not verified)
#   anything else   -> "unknown" (inconclusive; assumed usable, never excluded)
# Policy: err on the side of assuming a route is good. A route is excluded
# only when exhaustion is positively verified right now. OpenCode's free-limit
# error is treated as verified because it is the same refusal the app shows
# the signed-in user ("You've used today's free messages"); a shared network
# pool still means those models are not usable for free from this client.
# OpenCode free models are checked by sending that client a short test
# message: a raw inference API call can return FreeUsageLimitError even
# while the signed-in app still answers.
# Credentials travel only in Authorization/x-goog-api-key headers and are
# redacted from every note/error string derived from a response.
# ---------------------------------------------------------------------------

PROBE_PROVIDERS = ("google", "groq", "opencode")
GOOGLE_PAID_TIER_PROBE_MODEL = "gemini-4-carbon"


def _google_quota_ids(err: dict) -> list[str]:
    """Collect Google quota IDs from error details and nested QuotaFailure rows."""
    ids: list[str] = []
    for detail in err.get("details") or []:
        if not isinstance(detail, dict):
            continue
        if detail.get("quotaId"):
            ids.append(str(detail["quotaId"]))
        for viol in detail.get("violations") or []:
            if isinstance(viol, dict) and viol.get("quotaId"):
                ids.append(str(viol["quotaId"]))
    return ids


def _probe_error_fields(obj) -> tuple[str, str, str]:
    """Return (code/status/type text, message, quota_id) from an error body."""
    err = obj.get("error") if isinstance(obj, dict) else None
    if not isinstance(err, dict):
        return "", "", ""
    head = " ".join(str(err.get(k) or "") for k in ("code", "status", "type"))
    ids = _google_quota_ids(err)
    # Prefer a daily quota ID when Google reports more than one violation.
    quota_id = next((qid for qid in ids if "PerDay" in qid), ids[0] if ids else "")
    return head.strip(), str(err.get("message") or ""), quota_id


def _probe_google(model_id: str, key: str, secrets: list[str]) -> dict:
    url = URL_GOOGLE_MODEL_BASE + model_id + ":generateContent"
    payload = {
        "contents": [{"parts": [{"text": "ping"}]}],
        "generationConfig": {"maxOutputTokens": 1, "temperature": 0},
    }
    status, _hdrs, obj = http_post_json_live(url, headers={"x-goog-api-key": key}, payload=payload)
    if status == 200:
        return make_quota("ok", "Live probe OK; Google does not report remaining quota via API.",
                          URL_GOOGLE_MODEL_BASE, window="unknown")
    if status == 429:
        _head, message, quota_id = _probe_error_fields(obj)
        quota_id = _redact(quota_id, secrets)
        # Only an explicit daily signal verifies daily exhaustion; a bare
        # 429 (often a per-minute limit) is flagged as limited, not excluded.
        daily = "PerDay" in quota_id or "per day" in (message or "").lower()
        minute = "PerMinute" in quota_id or "per minute" in (message or "").lower()
        if daily:
            qstatus, window = "exhausted", "day"
        elif minute:
            qstatus, window = "limited", "minute"
        else:
            qstatus, window = "limited", "unknown"
        label = "Google daily quota exhausted" if window == "day" else (
            "Google per-minute quota exhausted right now" if window == "minute"
            else "Google rate-limited right now; daily exhaustion not verified")
        note = label + (f" [{quota_id}]" if quota_id else "") + "."
        return make_quota(qstatus, _redact(note, secrets), URL_GOOGLE_MODEL_BASE, window=window)
    if status == 503:
        # Verified unavailable right now (model high demand), though not
        # verified quota exhaustion: keep the route, flag it as limited.
        return make_quota("limited", "Google model unavailable right now (HTTP 503, high demand); daily quota not verified.",
                          URL_GOOGLE_MODEL_BASE, window="unknown")
    return make_quota("unknown", f"Quota probe inconclusive (HTTP {status or 'network error'}); assuming usable.",
                      URL_GOOGLE_MODEL_BASE)


def _google_error_text(obj, secrets: list[str]) -> str:
    _head, message, quota_id = _probe_error_fields(obj)
    return _redact(" ".join(part for part in (message, quota_id) if part), secrets).lower()


def probe_google_billing_tier(key: str, secrets: list[str]) -> str:
    """Return 'paid', 'free', or 'unknown' for a Gemini API key.

    Paid-only models such as Gemini 4 Carbon are unavailable on the unpaid
    free tier. A successful Carbon call therefore means this key is billed.
    """
    url = URL_GOOGLE_MODEL_BASE + GOOGLE_PAID_TIER_PROBE_MODEL + ":generateContent"
    payload = {
        "contents": [{"parts": [{"text": "ping"}]}],
        "generationConfig": {"maxOutputTokens": 1, "temperature": 0},
    }
    status, _hdrs, obj = http_post_json_live(url, headers={"x-goog-api-key": key}, payload=payload)
    text = _google_error_text(obj, secrets)
    if status == 200:
        return "paid"
    if status == 402:
        return "paid"
    free_markers = (
        "not available",
        "not supported",
        "free tier",
        "free_tier",
        "limit: 0",
        "limit:0",
        "billing",
    )
    if status in (400, 403, 404, 429) and any(marker in text for marker in free_markers):
        return "free"
    if status == 429:
        # Carbon is reachable enough to be rate-limited, so the key is not on
        # the unpaid free tier where the model is unavailable.
        return "paid"
    return "unknown"


def google_billing_tier(ctx: dict, creds: dict) -> str:
    cached = ctx.get("_google_billing_tier")
    if cached in ("paid", "free", "unknown"):
        return cached
    if ctx.get("offline") or ctx.get("skip_quota_probes"):
        ctx["_google_billing_tier"] = "unknown"
        return "unknown"
    key = _cred_value(creds, "google", "key", "apiKey", "access", "token")
    if not key:
        ctx["_google_billing_tier"] = "unknown"
        return "unknown"
    secrets = _cred_secrets(creds, "google")
    try:
        tier = probe_google_billing_tier(key, secrets)
    except Exception:  # noqa: BLE001
        tier = "unknown"
    ctx["_google_billing_tier"] = tier
    return tier


def _probe_groq(model_id: str, key: str, secrets: list[str]) -> dict:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "temperature": 0,
    }
    status, hdrs, _obj = http_post_json_live(
        URL_GROQ_CHAT, headers={"Authorization": f"Bearer {key}"}, payload=payload)
    rem_req = _header_int(hdrs, "x-ratelimit-remaining-requests")
    lim_req = _header_int(hdrs, "x-ratelimit-limit-requests")
    rem_tok = _header_int(hdrs, "x-ratelimit-remaining-tokens")
    lim_tok = _header_int(hdrs, "x-ratelimit-limit-tokens")
    reset_req = str(hdrs.get("x-ratelimit-reset-requests") or "")
    if status == 200 or status == 429:
        if rem_req is not None and lim_req is not None and rem_req == 0:
            note = f"Groq daily requests exhausted (0/{lim_req} left today"
            if re.fullmatch(r"[0-9hms.]+", reset_req):
                note += f"; resets in {reset_req}"
            return make_quota("exhausted", _redact(note + ").", secrets), URL_GROQ_CHAT,
                              remaining=rem_req, limit=lim_req, window="day")
        if rem_tok is not None and rem_tok == 0:
            note = f"Groq tokens-per-minute exhausted right now (0/{lim_tok or '?'} left this minute)."
            return make_quota("limited", _redact(note, secrets), URL_GROQ_CHAT,
                              remaining=rem_tok, limit=lim_tok, window="minute")
        if status == 429:
            return make_quota("limited", "Groq rate-limited right now (HTTP 429).", URL_GROQ_CHAT,
                              remaining=rem_req, limit=lim_req, window="unknown")
        note = ""
        if rem_req is not None and lim_req is not None:
            note = f"{rem_req}/{lim_req} free requests left today."
        return make_quota("ok", note, URL_GROQ_CHAT, remaining=rem_req, limit=lim_req, window="day")
    return make_quota("unknown", f"Quota probe inconclusive (HTTP {status or 'network error'}); assuming usable.", URL_GROQ_CHAT)


def _opencode_free_limit_text(text: str) -> bool:
    blob = (text or "").lower()
    return (
        "freeusagelimit" in blob
        or "free usage limit" in blob
        or "free messages" in blob
        or "provider.free-limit" in blob
        or "used today's free" in blob
        or "used today’s free" in blob
    )


def _opencode_run_events(stdout: str) -> tuple[list[str], list[str], str]:
    texts: list[str] = []
    errors: list[str] = []
    session_id = ""
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except (TypeError, ValueError):
            continue
        if not isinstance(obj, dict):
            continue
        session_id = session_id or str(obj.get("sessionID") or obj.get("sessionId") or "")
        kind = str(obj.get("type") or "")
        part = obj.get("part") if isinstance(obj.get("part"), dict) else {}
        if kind == "text" and part.get("text"):
            texts.append(str(part.get("text")))
        err = obj.get("error") if isinstance(obj.get("error"), dict) else {}
        if kind == "error" or err:
            errors.append(" ".join(
                str(item) for item in (
                    err.get("type"), err.get("name"), err.get("message"), obj.get("message")
                ) if item
            ))
    return texts, errors, session_id


def _delete_opencode_session(cli: str, session_id: str, cwd: str) -> None:
    if not session_id:
        return
    try:
        subprocess.run(
            [cli, "session", "delete", session_id],
            capture_output=True,
            text=True,
            timeout=15,
            cwd=cwd,
        )
    except Exception:  # noqa: BLE001 - leftover archived probe sessions are harmless
        return


def _cheapest_opencode_model(cands: list[dict]) -> str:
    """Pick the lowest catalog-cost OpenCode free route; ties go to smaller context."""
    usable = [c for c in cands if c.get("model_id")]
    if not usable:
        return ""

    def key(cand: dict):
        cost = cand.get("cost")
        cost_n = float(cost) if is_number(cost) else 0.0
        ctx = cand.get("context")
        ctx_n = float(ctx) if is_number(ctx) else float("inf")
        return (cost_n, ctx_n, str(cand.get("model_id") or ""))

    return str(min(usable, key=key).get("model_id") or "")


def _probe_opencode(model_id: str, secrets: list[str]) -> dict:
    """Send one short OpenCode client message and see whether the free pool answers."""
    cli = find_opencode_cli()
    if not cli:
        return make_quota(
            "unknown",
            "Quota probe inconclusive (OpenCode CLI not found); assuming usable.",
            OPENCODE_PROBE_SOURCE,
        )
    prompt = "Reply with exactly OK. Do not use tools or edit files."
    session_id = ""
    try:
        with tempfile.TemporaryDirectory(prefix="aimiser-opencode-") as tmp:
            proc = subprocess.run(
                [
                    cli, "run",
                    "--archived",
                    "--format", "json",
                    "--agent", "plan",
                    "--title", "aimiser quota probe",
                    "--model", f"opencode/{model_id}",
                    "--log-level", "error",
                    prompt,
                ],
                capture_output=True,
                text=True,
                timeout=90,
                cwd=tmp,
            )
            texts, errors, session_id = _opencode_run_events(proc.stdout)
            blob = "\n".join(
                part for part in (proc.stdout, proc.stderr, "\n".join(texts), "\n".join(errors)) if part
            )
            if _opencode_free_limit_text(blob):
                return make_quota(
                    "exhausted",
                    "OpenCode free usage limit reached; reset time not published.",
                    OPENCODE_PROBE_SOURCE,
                    window="pool",
                )
            if texts or (proc.returncode == 0 and not errors and (proc.stdout or "").strip()):
                return make_quota(
                    "ok",
                    "OpenCode client test message answered; remaining free quota is unpublished.",
                    OPENCODE_PROBE_SOURCE,
                    window="unknown",
                )
            detail = _redact((proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:180], secrets)
            note = "Quota probe inconclusive"
            if detail:
                note += f" ({detail})"
            note += "; assuming usable."
            return make_quota("unknown", note, OPENCODE_PROBE_SOURCE)
    except subprocess.TimeoutExpired:
        return make_quota(
            "unknown",
            "Quota probe inconclusive (OpenCode test message timed out); assuming usable.",
            OPENCODE_PROBE_SOURCE,
        )
    except Exception as exc:  # noqa: BLE001
        return make_quota(
            "unknown",
            f"Quota probe inconclusive ({type(exc).__name__}); assuming usable.",
            OPENCODE_PROBE_SOURCE,
        )
    finally:
        if session_id:
            _delete_opencode_session(cli, session_id, str(Path.home()))


def opencode_local_quota() -> dict | None:
    """Passive quota from OpenCode's local session history. No network, no secrets."""
    if not OPENCODE_DB.exists():
        return None
    try:
        uri = f"file:{OPENCODE_DB}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=3)
        try:
            rows = con.execute(
                "select time_created, data from session_message where type='assistant' "
                "order by time_created desc limit 80"
            ).fetchall()
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        return None

    latest_limit = None
    latest_ok = None
    for created, raw in rows:
        try:
            obj = json.loads(raw) if isinstance(raw, str) else {}
        except (TypeError, ValueError):
            continue
        if not isinstance(obj, dict):
            continue
        model = obj.get("model") or {}
        if (model.get("providerID") or "") != "opencode":
            continue
        err = obj.get("error") or {}
        err_type = str(err.get("type") or "")
        err_msg = str(err.get("message") or "")
        if err_type == "provider.free-limit" or "Free usage limit" in err_msg or "free messages" in err_msg.lower():
            if latest_limit is None:
                latest_limit = created
            continue
        if obj.get("finish") and obj.get("finish") != "error":
            if latest_ok is None:
                latest_ok = created
        if latest_limit is not None and latest_ok is not None:
            break
    if latest_limit is None:
        return None
    if latest_ok is not None and latest_ok > latest_limit:
        return None
    return make_quota(
        "exhausted",
        "OpenCode reported today's free messages used.",
        "OpenCode local session history",
        window="pool",
    )


def probe_candidate_quota(pid: str, model_id: str, creds: dict) -> dict | None:
    """One minimal live probe for a route; None means no probe was possible."""
    if not model_id:
        return None
    secrets = _cred_secrets(creds, pid)
    if pid == "google":
        key = _cred_value(creds, pid, "key", "apiKey", "access", "token")
        return _probe_google(model_id, key, secrets) if key else None
    if pid == "groq":
        key = _cred_value(creds, pid, "key", "apiKey", "access", "token")
        return _probe_groq(model_id, key, secrets) if key else None
    if pid == "opencode":
        return _probe_opencode(model_id, secrets)
    return None


def apply_quota_probes(candidates: list[dict], creds: dict, ctx: dict) -> None:
    """Fill in live quota for probed providers, deduped by (provider, model)."""
    opencode_cands = [c for c in candidates if c.get("provider_id") == "opencode"]
    local_opencode = opencode_local_quota() if opencode_cands else None

    if not (ctx.get("offline") or ctx.get("skip_quota_probes")):
        keys: dict[tuple[str, str], None] = {}
        opencode_model = ""
        for cand in candidates:
            pid = cand.get("provider_id") or ""
            if pid not in PROBE_PROVIDERS:
                continue
            if ((cand.get("quota") or {}).get("status") or "unknown") != "unknown":
                continue
            model_id = cand.get("model_id") or ""
            if not model_id:
                continue
            if pid == "opencode":
                # One shared free-message pool covers every OpenCode free route.
                continue
            keys[(pid, model_id)] = None
        opencode_model = _cheapest_opencode_model(opencode_cands)
        if opencode_model:
            keys[("opencode", opencode_model)] = None
        results: dict[tuple[str, str], dict] = {}
        if keys:
            def run(key: tuple[str, str]):
                pid, model_id = key
                return key, probe_candidate_quota(pid, model_id, creds)

            with ThreadPoolExecutor(max_workers=5) as pool:
                futures = {pool.submit(run, key): key for key in keys}
                for fut in as_completed(futures):
                    try:
                        key, quota = fut.result()
                    except Exception:  # noqa: BLE001 - a failed probe stays "unknown"
                        continue
                    if quota:
                        results[key] = quota
        opencode_quota = results.get(("opencode", opencode_model)) if opencode_model else None
        if (not opencode_quota or opencode_quota.get("status") == "unknown") and local_opencode:
            opencode_quota = local_opencode
        for cand in candidates:
            pid = cand.get("provider_id") or ""
            if pid == "opencode" and opencode_quota:
                cand["quota"] = dict(opencode_quota)
                continue
            quota = results.get((pid, cand.get("model_id") or ""))
            if quota:
                cand["quota"] = dict(quota)
        return

    if local_opencode:
        for cand in opencode_cands:
            cand["quota"] = dict(local_opencode)


PROVIDER_RULES = {
    "opencode": rule_opencode,
    "openrouter": rule_openrouter,
    "google": rule_google,
    "groq": rule_groq,
    "mistral": rule_mistral,
    "ollama-cloud": rule_ollama,
    "github-copilot": rule_github_copilot,
}


# ---------------------------------------------------------------------------
# Artificial Analysis parsing + scoring
# ---------------------------------------------------------------------------


def rsc_join(raw: str) -> str:
    pattern = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)')
    chunks = []
    for m in pattern.finditer(raw):
        try:
            chunks.append(json.loads(m.group(1)))
        except Exception:  # noqa: BLE001
            continue
    return "".join(chunks)


def normalize_leaderboard_record(x: dict) -> dict | None:
    if not isinstance(x, dict):
        return None
    rel = x.get("release") if isinstance(x.get("release"), dict) else {}
    base = rel.get("slug") or x.get("slug")
    if not base:
        return None
    scores = {}
    for k, v in (x.get("scores") or {}).items():
        if is_number(v):
            scores[k] = float(v)
    if not scores and not is_number(x.get("intelligenceIndex")):
        return None
    ii = x.get("intelligenceIndex") if is_number(x.get("intelligenceIndex")) else None
    return {
        "slug": base,
        "variant_slug": x.get("slug"),
        "release_name": rel.get("name") or x.get("name") or x.get("shortName") or base,
        "display_name": x.get("name") or rel.get("name") or base,
        "suffix": x.get("suffix"),
        "intelligenceIndex": float(ii) if ii is not None else None,
        "scores": scores,
        "source": "leaderboard",
    }


PAGE_SCORE_FIELDS = [
    ("frontiercode-2-0", "frontierCode20"),
    ("frontiercode", "frontierCode"),
    ("terminalbench-4-1", "terminalBench41"),
    ("terminalbench-4-0", "terminalBench40"),
    ("terminalbench-2-1", "terminalBench21"),
    ("terminalbench-hard", "terminalbenchHard"),
    ("scicode", "scicode"),
    ("livecodebench", "livecodebench"),
]


def normalize_page_record(x: dict, target_base: str) -> dict | None:
    if not isinstance(x, dict):
        return None
    rel = x.get("release") if isinstance(x.get("release"), dict) else {}
    scores = {}
    for kebab, camel in PAGE_SCORE_FIELDS:
        v = x.get(camel)
        if is_number(v):
            scores[kebab] = float(v)
    ii = x.get("intelligenceIndex") if is_number(x.get("intelligenceIndex")) else None
    if not scores and ii is None:
        return None
    return {
        "slug": rel.get("slug") or target_base,
        "variant_slug": x.get("slug"),
        "release_name": rel.get("name") or re.sub(r"\s*\([^)]*\)\s*$", "", str(x.get("name") or "")).strip() or target_base,
        "display_name": x.get("name") or rel.get("name") or target_base,
        "suffix": x.get("suffix"),
        "intelligenceIndex": float(ii) if ii is not None else None,
        "scores": scores,
        "source": "model-page",
    }


def parse_aa_leaderboard(raw: str) -> list[dict]:
    joined = rsc_join(raw)
    arrays = []
    for m in re.finditer(r'\[\{"id":"[^"]+","release":', joined):
        try:
            arr, _ = json.JSONDecoder().raw_decode(joined[m.start():])
        except Exception:  # noqa: BLE001
            continue
        if isinstance(arr, list) and len(arr) > 10 and isinstance(arr[0], dict) and "scores" in arr[0]:
            arrays.append(arr)
    if not arrays:
        # Fallback: look for any JSON array under a likely initialModels marker.
        for m in re.finditer(r'"initialModels"\s*:\s*\[', joined):
            start = joined.find("[", m.start())
            try:
                arr, _ = json.JSONDecoder().raw_decode(joined[start:])
            except Exception:  # noqa: BLE001
                continue
            if isinstance(arr, list) and len(arr) > 10 and isinstance(arr[0], dict):
                arrays.append(arr)
    if not arrays:
        raise ValueError("could not locate model data array in AA leaderboard page")
    best = max(arrays, key=len)
    records = []
    for x in best:
        rec = normalize_leaderboard_record(x)
        if rec:
            records.append(rec)
    return records


def parse_aa_model_page(raw: str, target_slug: str) -> list[dict]:
    joined = rsc_join(raw)
    records = []
    seen_keys = set()
    started = set()
    for m in re.finditer(r'"initialModels"\s*:\s*\[', joined):
        start = joined.find("[", m.start())
        if start in started:
            continue
        started.add(start)
        try:
            arr, _ = json.JSONDecoder().raw_decode(joined[start:])
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(arr, list):
            continue
        for x in arr:
            if not isinstance(x, dict):
                continue
            rel = x.get("release") if isinstance(x.get("release"), dict) else {}
            rel_slug = rel.get("slug")
            xs = x.get("slug") or ""
            if not (xs == target_slug or rel_slug == target_slug or xs.startswith(target_slug + "-")):
                continue
            rec = normalize_page_record(x, target_slug)
            if not rec:
                continue
            key = (rec.get("variant_slug"), rec.get("suffix"), rec.get("display_name"))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            rec["slug"] = target_slug
            records.append(rec)
    return records


class AALibrary:
    def __init__(self, ctx: dict, records: list[dict]):
        self.ctx = ctx
        self.groups: dict[str, list[dict]] = defaultdict(list)
        for rec in records:
            self.groups[rec["slug"]].append(rec)
        self.slug_set = set(self.groups)
        self.page_memory: dict[str, list[dict]] = {}

    def evaluate_group(self, slug: str, records: list[dict]) -> dict | None:
        best = None
        for rec in records:
            scored = compute_coding_score(rec.get("scores") or {})
            if not scored:
                continue
            ii = rec.get("intelligenceIndex")
            key = (scored["coding_score"], ii if is_number(ii) else -999.0)
            if best is None or key > best[0]:
                best = (key, rec, scored)
        if best is None:
            return None
        _, rec, scored = best
        base_name = rec.get("release_name") or rec.get("display_name") or slug
        suffix = rec.get("suffix")
        display = f"{base_name} ({suffix})" if suffix else base_name
        return {
            "aa_slug": slug,
            "aa_base_name": base_name,
            "aa_suffix": suffix,
            "aa_display_name": display,
            "aa_intelligence_index": rec.get("intelligenceIndex"),
            "coding_score": scored["coding_score"],
            "score_details": scored,
            "source": rec.get("source"),
        }

    def _load_page(self, slug: str) -> list[dict]:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug or ""):
            return []
        cache_name = f"aa_model_{slug}.json"
        path = cache_path(cache_name)
        if not path.exists() and (self.ctx.get("offline") or not self.ctx.get("refresh")):
            pass
        cached_data = None
        if path.exists():
            try:
                cached_data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                cached_data = None
        now = time.time()
        offline = bool(self.ctx.get("offline"))
        refresh = bool(self.ctx.get("refresh"))
        if cached_data is not None:
            fetched_ts = cached_data.get("fetched_ts") or path.stat().st_mtime
            age = now - fetched_ts
            if offline or (not refresh and age <= AA_PAGE_TTL):
                return cached_data.get("entries") or []
        if offline:
            if cached_data is not None:
                warn(f"Offline mode: using stale cached AA page for {slug}.")
                return cached_data.get("entries") or []
            return []

        url = URL_AA_MODEL_BASE + slug
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            entries = parse_aa_model_page(raw, slug)
            write_json_atomic(path, {"slug": slug, "fetched_ts": now, "fetched_at": now_iso(), "entries": entries})
            return entries
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                write_json_atomic(path, {"slug": slug, "fetched_ts": now, "fetched_at": now_iso(), "entries": [], "missing": True})
                return []
            if cached_data is not None:
                warn(f"AA model page failed for {slug} ({exc}); using stale cache.")
                return cached_data.get("entries") or []
            warn(f"AA model page lookup failed for {slug} ({exc}).")
            return []
        except Exception as exc:  # noqa: BLE001
            if cached_data is not None:
                warn(f"AA model page failed for {slug} ({exc}); using stale cache.")
                return cached_data.get("entries") or []
            warn(f"AA model page lookup failed for {slug} ({exc}).")
            return []

    def get_group(self, slug: str) -> list[dict]:
        if slug in self.groups:
            return self.groups[slug]
        if slug in self.page_memory:
            return self.page_memory[slug]
        entries = self._load_page(slug)
        self.page_memory[slug] = entries
        if entries:
            self.groups[slug] = entries
            self.slug_set.add(slug)
        return entries


def compute_coding_score(scores: dict) -> dict | None:
    if not scores:
        return None
    components = []
    total_weight = 0.0
    for primary, fallback, weight, label, fallback_label in SCORE_COMPONENTS:
        value = scores.get(primary)
        used_key = primary
        used_label = label
        if value is None and fallback:
            value = scores.get(fallback)
            used_key = fallback
            used_label = fallback_label
        if is_number(value):
            v = float(value)
            components.append({
                "key": used_key,
                "label": used_label,
                "value": round(v * 100.0, 1),
                "weight": weight,
            })
            total_weight += weight
    if total_weight <= 0:
        return None
    raw = sum((c["value"] / 100.0) * c["weight"] for c in components) / total_weight
    coverage = min(1.0, total_weight / 0.75)
    score = raw * coverage
    return {
        "coding_score": round(score * 100.0, 1),
        "raw_fraction": round(score, 5),
        "coverage": round(coverage, 2),
        "available_weight": round(total_weight, 2),
        "components": components,
    }


def candidate_slugs(model: dict) -> list[str]:
    raw_values = []
    if model.get("match_slug"):
        raw_values.append(model["match_slug"])
    raw_values.append(slug_from_model_id(model.get("model_id") or ""))
    raw_values.append(slug_from_model_name(model.get("model_name") or ""))

    out: list[str] = []

    def add(value: str):
        if value and value not in out:
            out.append(value)

    for raw in raw_values:
        base = normalize_identifier(raw)
        if not base:
            continue
        variants = [base]
        if base.endswith("-free"):
            variants.append(base[: -len("-free")].rstrip("-"))
        if base.endswith("-latest"):
            variants.append(base[: -len("-latest")].rstrip("-"))
        if base.endswith("-it"):
            variants.append(base[: -len("-it")].rstrip("-"))
        if base.startswith("lfm-"):
            variants.append("lfm" + base[3:])
        if base.startswith("hy4"):
            variants.append("tencent-" + base)
        for v in list(variants):
            if v in AA_SLUG_ALIASES:
                variants.append(AA_SLUG_ALIASES[v])
        for v in variants:
            add(v)
    return out


def match_aa_model(model: dict, lib: AALibrary) -> dict:
    candidates = candidate_slugs(model)
    # 1) Direct exact slug in the leaderboard.
    for cand in candidates:
        if cand in lib.groups:
            evaluated = lib.evaluate_group(cand, lib.groups[cand])
            if evaluated:
                return {"match_type": "exact", "matched_slug": cand, "evaluation": evaluated, "candidates": candidates}

    # 2) Dated family proxy, e.g. DeepSeek V4.1 Flash 1214 -> nearest dated AA release 1017.
    for cand in candidates:
        m = re.match(r"^(.*)-(\d{4})$", cand)
        if not m:
            continue
        base = m.group(1)
        target_num = int(m.group(2))
        dated = []
        for s in lib.slug_set:
            if not s.startswith(base + "-"):
                continue
            mm = re.search(r"-(\d{4})$", s)
            if mm:
                dated.append((abs(int(mm.group(1)) - target_num), s))
        if dated:
            dated.sort(key=lambda t: (t[0], t[1]))
            proxy_slug = dated[0][1]
            evaluated = lib.evaluate_group(proxy_slug, lib.groups[proxy_slug])
            if evaluated:
                return {
                    "match_type": "proxy",
                    "matched_slug": proxy_slug,
                    "proxy_reason": f"dated variant proxy for {cand}",
                    "evaluation": evaluated,
                    "candidates": candidates,
                }

    # 3) Vendor-prefixed suffix fuzzy match in leaderboard (e.g. hy4-flash -> tencent-hy4-flash).
    for cand in candidates:
        if len(cand) < 4:
            continue
        for s in sorted(lib.slug_set):
            if s != cand and s.endswith("-" + cand):
                evaluated = lib.evaluate_group(s, lib.groups[s])
                if evaluated:
                    return {
                        "match_type": "proxy",
                        "matched_slug": s,
                        "proxy_reason": f"vendor-prefix alias for {cand}",
                        "evaluation": evaluated,
                        "candidates": candidates,
                    }

    # 4) Exact AA model pages for models missing from the leaderboard array.
    for cand in candidates:
        if len(cand) < 2:
            continue
        entries = lib.get_group(cand)
        if entries:
            evaluated = lib.evaluate_group(cand, entries)
            if evaluated:
                return {
                    "match_type": "exact",
                    "matched_slug": cand,
                    "evaluation": evaluated,
                    "candidates": candidates,
                    "source": "model-page",
                }

    return {"match_type": "unmatched", "matched_slug": None, "evaluation": None, "candidates": candidates}


def prefetch_aa_pages(lib: AALibrary, model_matches: list[dict], ctx: dict, max_workers: int = 5) -> None:
    """Fetch AA model pages concurrently for models not yet resolved."""
    # The matching step above may already have fetched pages sequentially. This helper is
    # intentionally unused by default; kept as a clean extension point for future tuning.
    return None


def evaluate_candidates(candidates: list[dict], ctx: dict) -> tuple[AALibrary, list[dict]]:
    records = []
    try:
        raw, _ = fetch_text(URL_AA_LEADERBOARD, ctx, cache_key="aa_leaderboard.html")
        records = parse_aa_leaderboard(raw)
    except Exception as exc:  # noqa: BLE001
        warn(f"Artificial Analysis leaderboard unavailable ({exc}); scores will be missing/proxied from cache only.")
    lib = AALibrary(ctx, records)

    for cand in candidates:
        match = match_aa_model(cand, lib)
        cand["match"] = match
        evaluation = match.get("evaluation")
        if evaluation:
            cand["coding_score"] = evaluation["coding_score"]
            cand["score_details"] = evaluation["score_details"]
            cand["aa_intelligence_index"] = evaluation.get("aa_intelligence_index")
            cand["aa_display_name"] = evaluation.get("aa_display_name")
            cand["aa_suffix"] = evaluation.get("aa_suffix")
            cand["aa_slug"] = evaluation.get("aa_slug")
            if match["match_type"] == "exact":
                cand["display_name"] = evaluation["aa_display_name"]
            else:
                base = clean_display_name(cand.get("model_name") or cand.get("display_name") or "")
                suffix = evaluation.get("aa_suffix")
                cand["display_name"] = f"{base} ({suffix}*)" if suffix else f"{base}*"
                candidate_display = cand["display_name"]
                # avoid weird duplicate asterisk if base already had one
                cand["display_name"] = candidate_display.replace("**", "*")
        else:
            cand["coding_score"] = None
            cand["score_details"] = None
            cand["aa_intelligence_index"] = None
            cand["aa_display_name"] = None
            cand["aa_suffix"] = None
            cand["aa_slug"] = None
    return lib, candidates


def candidate_identity(cand: dict) -> tuple:
    match = cand.get("match") or {}
    if match.get("match_type") == "exact" and match.get("matched_slug"):
        return ("aa", match["matched_slug"])
    # Name-based identity merges the same free model offered by multiple providers.
    base = slug_from_model_name(cand.get("model_name") or "")
    if not base:
        base = slug_from_model_id(cand.get("model_id") or "")
    return ("name", base or cand.get("model_id") or cand.get("display_name"))


def provider_rank(cand: dict) -> int:
    return PROVIDER_PRIORITY.get(cand.get("provider_id") or "", 100)


def serialize_candidate(cand: dict) -> dict:
    return {
        "provider": cand.get("provider"),
        "provider_id": cand.get("provider_id"),
        "model_id": cand.get("model_id"),
        "model_name": cand.get("model_name"),
        "display_name": cand.get("display_name"),
        "context": cand.get("context"),
        "context_label": fmt_context(cand.get("context")),
        "coding_score": cand.get("coding_score"),
        "aa_intelligence_index": cand.get("aa_intelligence_index"),
        "aa_match": {
            "type": (cand.get("match") or {}).get("match_type"),
            "slug": (cand.get("match") or {}).get("matched_slug"),
            "proxy_reason": (cand.get("match") or {}).get("proxy_reason"),
            "source": (cand.get("match") or {}).get("source") or (cand.get("match") or {}).get("evaluation", {}).get("source") if (cand.get("match") or {}).get("evaluation") else None,
        },
        "score_details": cand.get("score_details"),
        "free_tier": {
            "note": cand.get("free_note"),
            "details": cand.get("free_details"),
            "source": cand.get("source"),
        },
        "quota": cand.get("quota") or make_quota(),
    }


def build_groups(candidates: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for cand in candidates:
        grouped[candidate_identity(cand)].append(cand)

    groups = []
    for identity, items in grouped.items():
        items_sorted = sorted(items, key=lambda c: (provider_rank(c), str(c.get("provider")), str(c.get("model_id"))))
        primary = items_sorted[0]
        alternatives = items_sorted[1:]
        score = primary.get("coding_score")
        groups.append({
            "identity": identity,
            "primary": primary,
            "alternatives": alternatives,
            "coding_score": score if is_number(score) else None,
            "aa_intelligence_index": primary.get("aa_intelligence_index"),
            "display_name": primary.get("display_name") or clean_display_name(primary.get("model_name") or ""),
            "provider": primary.get("provider"),
            "provider_id": primary.get("provider_id"),
            "free_note": primary.get("free_note") or "",
            "context": primary.get("context"),
            "quota": primary.get("quota") or make_quota(),
        })

    groups.sort(
        key=lambda g: (
            0 if g["coding_score"] is not None else 1,
            -(g["coding_score"] if g["coding_score"] is not None else -1.0),
            -(g["aa_intelligence_index"] if is_number(g["aa_intelligence_index"]) else -999.0),
            provider_rank(g["primary"]),
            g["display_name"] or "",
        )
    )
    return groups


# Providers whose free quota is one shared pool, not a per-model allowance.
SHARED_QUOTA_PROVIDERS = {
    "opencode": "shared free-message pool",
    "openrouter": "shared daily free-request pool",
    "github-copilot": "shared chat quota",
}


def collapse_exhausted_groups(groups: list[dict]) -> list[dict]:
    """Count a shared provider pool once instead of once per blocked model."""
    collapsed: list[dict] = []
    shared: dict[str, list[dict]] = {}
    for group in groups:
        pid = group.get("provider_id") or ""
        if pid in SHARED_QUOTA_PROVIDERS:
            shared.setdefault(pid, []).append(group)
        else:
            collapsed.append(group)
    for pid, members in shared.items():
        primary = members[0]
        n = len(members)
        pool = SHARED_QUOTA_PROVIDERS[pid]
        collapsed.append({
            **primary,
            "display_name": f"{pool} ({n} model{'s' if n != 1 else ''})",
            "coding_score": None,
            "collapsed_count": n,
        })
    return collapsed


def serialize_group(group: dict) -> dict:
    primary = group["primary"]
    data = serialize_candidate(primary)
    data["also_available_via"] = [
        {
            "provider": alt.get("provider"),
            "provider_id": alt.get("provider_id"),
            "model_id": alt.get("model_id"),
            "model_name": alt.get("model_name"),
            "free_note": alt.get("free_note"),
            "context": alt.get("context"),
            "source": alt.get("source"),
            "quota": alt.get("quota") or make_quota(),
        }
        for alt in group.get("alternatives", [])
    ]
    return data


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_provider_table(providers_report, use_color: bool) -> list[str]:
    lines = []
    lines.append(color(f"CONNECTED PROVIDERS ({len(providers_report)})", "bold", use_color))
    width = max([len("github-copilot"), 16] + [len(str(p.get("name") or p.get("id"))) for p in providers_report])
    free_w = 15
    for p in providers_report:
        name = str(p.get("name") or p.get("id"))
        free = p.get("free_count", 0)
        free_txt = f"{free} free model" + ("" if free == 1 else "s")
        status = p.get("status")
        status_color = {"ok": "green", "no-free-tier": "yellow", "partial": "yellow", "exhausted": "red", "error": "red"}.get(status, "dim")
        line = (
            f"  {name:<{width}}  "
            + color(f"{free_txt:<{free_w}}", status_color, use_color)
            + f"  {p.get('note') or ''}"
        )
        lines.append(line)
    return lines


def format_bar(score: float, top_score: float, width: int, use_color: bool) -> str:
    if top_score <= 0:
        filled = 0
    else:
        filled = max(0, min(width, int(round((score / top_score) * width))))
    bar = "█" * filled + "░" * (width - filled)
    return color(bar, "cyan", use_color)


TERMINAL_WIDTH = 80


def wrap_prefixed(text: str, prefix: str, width: int = TERMINAL_WIDTH, subsequent: str | None = None) -> list[str]:
    """Wrap text to width, prefixing the first line and indenting continuation lines."""
    subsequent = " " * len(prefix) if subsequent is None else subsequent
    available = max(10, width - max(len(prefix), len(subsequent)))
    chunks = textwrap.wrap(
        text,
        width=available,
        break_long_words=False,
        break_on_hyphens=False,
    ) or [""]
    out = [prefix + chunks[0]]
    out.extend(subsequent + chunk for chunk in chunks[1:])
    return out


def render_group_chart(groups: list[dict], top_n: int, use_color: bool, verbose: bool = False) -> list[str]:
    top_groups = groups[:top_n]
    lines = []
    lines.append(color(f"TOP {len(top_groups)} FREE CODING MODELS / PROVIDER ROUTES", "bold", use_color))
    if not top_groups:
        lines.append("  No free coding models found on connected providers.")
        return lines

    top_score = max([g["coding_score"] for g in top_groups if g["coding_score"] is not None] or [0.0])
    # Keep the default top-N table within 80 columns:
    # 30 fixed chars + provider width + model width + bar width <= 80.
    p_width = min(12, max([len("provider"), len("github-copilot")] + [len(str(g.get("provider") or "")) for g in top_groups]))
    m_width = min(32, max([len("model")] + [len(str(g.get("display_name") or "")) for g in top_groups]))
    bar_width = max(4, min(10, TERMINAL_WIDTH - 30 - p_width - m_width))
    header = (
        f"  {'#':>2}  {'provider':<{p_width}}  {'model':<{m_width}}  {'score':>5}  "
        f"{'bar':<{bar_width}}  {'AA-II':>5}  {'ctx':>4}"
    )
    lines.append(color(header, "dim", use_color))
    for idx, g in enumerate(top_groups, 1):
        score = g["coding_score"]
        score_txt = f"{score:5.1f}" if score is not None else "    —"
        ii = g["aa_intelligence_index"]
        ii_txt = f"{ii:5.1f}" if is_number(ii) else "    —"
        ctx_txt = fmt_context(g.get("context"))[:4]
        provider = str(g.get("provider") or "")
        if len(provider) > p_width:
            provider = provider[: p_width - 1] + "…"
        model = str(g.get("display_name") or "")
        if len(model) > m_width:
            model = model[: m_width - 1] + "…"
        bar = format_bar(score, top_score, bar_width, use_color) if score is not None else "·" * bar_width
        line = (
            f"  {idx:>2}  {provider:<{p_width}}  {model:<{m_width}}  {score_txt:>5}  "
            f"{bar}  {ii_txt:>5}  {ctx_txt:>4}"
        )
        lines.append(line)
        note = g.get("free_note") or ""
        alts = g.get("alternatives") or []
        if alts:
            alt_names = []
            seen = set()
            for alt in alts:
                p = alt.get("provider")
                if p and p not in seen:
                    alt_names.append(p)
                    seen.add(p)
            if alt_names:
                note = (note + "; " if note else "") + "also free via " + ", ".join(alt_names)
        quota = g.get("quota") or {}
        q_note = str(quota.get("note") or "")
        if quota.get("status") == "exhausted":
            note = (note + "; " if note else "") + "QUOTA EXHAUSTED" + (f" — {q_note}" if q_note else "")
        elif quota.get("status") == "limited" and q_note:
            note = (note + "; " if note else "") + f"rate-limited now — {q_note}"
        elif quota.get("status") == "unknown" and q_note:
            note = (note + "; " if note else "") + f"quota unverified — {q_note}"
        if note:
            for nline in wrap_prefixed(note, "      └ ", TERMINAL_WIDTH):
                lines.append(color(nline, "dim", use_color))

    # Explain proxy matches; show benchmark component detail only in verbose mode.
    proxies = [g for g in top_groups if ((g["primary"].get("match") or {}).get("match_type") == "proxy")]
    if proxies:
        lines.append("")
        for g in proxies:
            match = g["primary"].get("match") or {}
            proxy_text = (
                f"* Proxy score: {g['display_name']} uses Artificial Analysis model "
                f"'{match.get('matched_slug')}' ({match.get('proxy_reason') or 'closest available benchmark'})."
            )
            for pline in wrap_prefixed(proxy_text, "  ", TERMINAL_WIDTH, subsequent="    "):
                lines.append(color(pline, "yellow", use_color))
    if verbose:
        lines.append("")
        lines.append(color("Benchmark components used (0-100; missing shown as —):", "dim", use_color))
        for idx, g in enumerate(top_groups, 1):
            primary = g["primary"]
            details = primary.get("score_details") or {}
            comps = {c["label"]: c["value"] for c in details.get("components", [])}
            labels = ["FC2.0", "FC", "TB4.1", "TB4.0", "SciCode", "LiveCode"]
            parts = []
            for lab in labels:
                if lab in comps:
                    parts.append(f"{lab} {comps[lab]:.1f}")
            # If fallback labels were used, don't show empty primary labels.
            part_txt = " · ".join(parts) if parts else "no coding benchmarks available"
            coverage = details.get("coverage")
            cov_txt = f" · coverage {int(round(coverage * 100))}%" if is_number(coverage) else ""
            lines.append(f"  #{idx} {g['display_name']}: {part_txt}{cov_txt}")
    return lines


def render_other_models(groups: list[dict], top_n: int, use_color: bool) -> list[str]:
    remaining = groups[top_n:]
    if not remaining:
        return []
    lines = ["", color(f"OTHER FREE MODELS ({len(remaining)})", "bold", use_color)]
    p_width = max([len("provider"), len("github-copilot")] + [len(str(g.get("provider") or "")) for g in remaining])
    m_width = min(42, max([len("model"), 20] + [len(str(g.get("display_name") or "")) for g in remaining]))
    for g in remaining:
        score = g["coding_score"]
        score_txt = f"{score:5.1f}" if score is not None else "    —"
        model = str(g.get("display_name") or "")
        if len(model) > m_width:
            model = model[: m_width - 1] + "…"
        line = f"  {str(g.get('provider')):<{p_width}}  {model:<{m_width}}  {score_txt:>5}"
        details = g["primary"].get("score_details")
        if score is None:
            line += color("  (no confident AA match)", "dim", use_color)
        elif is_number(details.get("coverage") if details else None) and details.get("coverage", 1) < 0.99:
            line += color(f"  (coverage {int(round(details['coverage'] * 100))}%)", "dim", use_color)
        if g.get("free_note"):
            line += color(f"  · {g['free_note']}", "dim", use_color)
        lines.append(line)
    return lines


def render_exhausted_models(groups: list[dict], use_color: bool) -> list[str]:
    if not groups:
        return []
    lines = ["", color(f"EXHAUSTED TODAY — NOT RECOMMENDED ({len(groups)})", "red", use_color)]
    p_width = max([len("provider"), len("github-copilot")] + [len(str(g.get("provider") or "")) for g in groups])
    m_width = min(42, max([len("model"), 20] + [len(str(g.get("display_name") or "")) for g in groups]))
    for g in groups:
        score = g["coding_score"]
        score_txt = f"{score:5.1f}" if score is not None else "    —"
        model = str(g.get("display_name") or "")
        if len(model) > m_width:
            model = model[: m_width - 1] + "…"
        line = f"  {str(g.get('provider')):<{p_width}}  {model:<{m_width}}  {score_txt:>5}"
        q_note = str(((g.get("quota") or {}).get("note") or "")).strip()
        suffix = q_note or "quota exhausted"
        line += color(f"  · {suffix}", "red", use_color)
        lines.append(line)
    lines.append(color("  Exhausted quotas are excluded above; use --include-exhausted to rank them anyway.", "dim", use_color))
    return lines


def render_report(providers_report, groups, top_n, use_color, ctx, verbose: bool = False, exhausted_groups: list[dict] | None = None) -> str:
    exhausted_groups = exhausted_groups or []
    if not verbose:
        lines = render_group_chart(groups, top_n, use_color, verbose=False)
        if exhausted_groups:
            lines.append(color(
                f"  ({len(exhausted_groups)} exhausted quota(s) excluded — run with --verbose to list them.)",
                "yellow", use_color))
        return "\n".join(lines) + "\n"

    lines = []
    title = f"{APP_NAME} v{VERSION} — Free Coding Model Scout"
    lines.append(color(title, "bold", use_color))
    lines.append(
        color(
            f"Generated {now_iso()} · OpenCode connected providers: {len(providers_report)} · "
            f"free provider/model groups: {len(groups)}",
            "dim",
            use_color,
        )
    )
    lines.append("")
    lines.extend(render_provider_table(providers_report, use_color))
    lines.append("")
    lines.extend(render_group_chart(groups, top_n, use_color, verbose=True))
    lines.extend(render_other_models(groups, top_n, use_color))
    lines.extend(render_exhausted_models(exhausted_groups, use_color))
    lines.append("")
    lines.extend([
        color("SCORING", "bold", use_color),
        "  Coding score blends FrontierCode-AA 2.0 (40%), Terminal-Bench 4.1 (35%), SciCode (15%),",
        "  and LiveCodeBench (10%); older fallbacks are used when newer scores are absent. Scores are",
        "  renormalized over available benchmarks and multiplied by a coverage penalty (full coverage at 75%",
        "  benchmark weight). Missing benchmark ≠ zero; proxy matches are marked with *.",
        "",
        color("SOURCES & CACHE", "bold", use_color),
        "  OpenCode live provider/model catalog · provider pricing/limits docs · Artificial Analysis public leaderboard/model pages.",
        "  Quota: OpenRouter/Copilot usage APIs are checked live; Google/Groq get a minimal live probe. OpenCode gets one short client test message on the cheapest free model (a free-limit refusal excludes the shared free-message pool). Google also checks whether the connected key is billed.",
        "  (skip with --skip-quota-probes). Exhausted quotas are excluded from the chart and listed separately (--include-exhausted to rank them).",
        f"  Cache: {CACHE_DIR} (docs/leaderboard 12h; AA model pages 7d). Use --refresh to bypass cache, --offline for cache-only.",
        "  Free-tier availability and limits can change at any time; verify with the provider before relying on it.",
    ])
    if WARNINGS:
        lines.append("")
        lines.append(color("WARNINGS", "yellow", use_color))
        for w in WARNINGS:
            lines.append(color(f"  ! {w}", "yellow", use_color))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def discover(ctx: dict) -> tuple[dict, list[dict], list[dict]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    creds = load_credentials()
    providers, models, snapshot_source = load_opencode_snapshot(ctx, creds)
    if snapshot_source != "live OpenCode API":
        warning_msg = f"OpenCode data source: {snapshot_source}."
        if snapshot_source == "cached OpenCode snapshot":
            warn(warning_msg)
        elif providers and not models:
            warn("OpenCode model catalog unavailable; only provider credentials could be inspected.")
    SOURCE_NOTES.append(snapshot_source)

    # De-duplicate provider IDs while preserving order returned by OpenCode.
    seen = set()
    connected = []
    for p in providers:
        if not isinstance(p, dict):
            continue
        pid = p.get("id")
        if not pid or pid in seen:
            continue
        seen.add(pid)
        connected.append(p)

    # If the live API returned a model list but no provider list (unlikely), infer providers.
    if not connected and models:
        for m in models:
            pid = m.get("providerID")
            if pid and pid not in seen:
                seen.add(pid)
                connected.append({"id": pid, "name": pid})

    all_candidates = []
    providers_report = []
    for p in connected:
        pid = p.get("id")
        label = provider_label(pid, p.get("name"))
        pmodels = models_for_provider(models, pid)
        rule = PROVIDER_RULES.get(pid, rule_generic)
        try:
            free, summary, source, status = rule(pid, label, pmodels, ctx, creds)
        except Exception as exc:  # noqa: BLE001
            free, summary, source, status = [], f"Provider rule failed: {exc}", "", "error"
            warn(f"{pid}: {exc}")
        # Attach provider label id for downstream output.
        for cand in free:
            cand["provider_id"] = pid
            cand["provider"] = label
            all_candidates.append(cand)
        providers_report.append({
            "id": pid,
            "name": label,
            "free_count": len(free),
            "note": summary,
            "source": source,
            "status": status,
        })

    # Live quota: passive usage endpoints already ran inside the OpenRouter /
    # Copilot rules; probe the remaining providers, then reflect exhaustion in
    # each provider's summary (free_count counts only currently usable routes).
    apply_quota_probes(all_candidates, creds, ctx)
    for rep in providers_report:
        pid = rep["id"]
        mine = [c for c in all_candidates if c.get("provider_id") == pid]
        exhausted_n = sum(1 for c in mine if quota_exhausted(c))
        limited_n = sum(1 for c in mine if ((c.get("quota") or {}).get("status") == "limited"))
        active_n = len(mine) - exhausted_n
        rep["free_count"] = active_n
        rep["exhausted_count"] = exhausted_n
        rep["limited_count"] = limited_n
        if not mine:
            rep["quota_status"] = "unknown"
        elif exhausted_n and active_n == 0:
            rep["quota_status"] = "exhausted"
            if rep["status"] == "ok":
                rep["status"] = "exhausted"
            rep["note"] = (rep["note"] or "").rstrip() + " All routes currently quota-exhausted and excluded."
        elif exhausted_n:
            rep["quota_status"] = "partial"
            rep["status"] = "partial"
            rep["note"] = (rep["note"] or "").rstrip() + f" ({exhausted_n} route(s) currently exhausted and excluded.)"
        elif any(((c.get("quota") or {}).get("status") in ("ok", "limited")) for c in mine):
            rep["quota_status"] = "ok"
        else:
            rep["quota_status"] = "unknown"
        if limited_n and rep["quota_status"] == "ok":
            rep["note"] = (rep["note"] or "").rstrip() + f" ({limited_n} route(s) rate-limited right now.)"
    return creds, providers_report, all_candidates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aimiser",
        description=f"{APP_NAME}: find the best currently-free coding models among OpenCode-connected providers.",
    )
    parser.add_argument("--top", type=int, default=8, help="number of models to chart (default: 8)")
    parser.add_argument("--refresh", action="store_true", help="ignore fresh caches and refetch network sources")
    parser.add_argument("--offline", action="store_true", help="use cached data only (no network requests)")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON instead of the chart")
    parser.add_argument("--verbose", action="store_true", help="show providers, other models, scoring, sources, and warnings")
    parser.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    parser.add_argument("--skip-quota-probes", action="store_true",
                        help="do not send live quota/billing probes to Google/Groq, and do not send an OpenCode client test message; OpenRouter/Copilot are still checked passively, and OpenCode local free-limit errors are still honored")
    parser.add_argument("--include-exhausted", action="store_true",
                        help="rank quota-exhausted routes in the chart instead of listing them separately as not recommended")
    args = parser.parse_args(argv)
    if args.top < 1:
        parser.error("--top must be at least 1")

    ctx = {
        "refresh": args.refresh,
        "offline": args.offline,
        "skip_quota_probes": args.skip_quota_probes,
        "include_exhausted": args.include_exhausted,
    }
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"{APP_NAME}: cannot create cache dir {CACHE_DIR}: {exc}", file=sys.stderr)
        return 1

    progress = Progress(
        enabled=not args.json,
        spinner=(not args.json and sys.stderr.isatty()),
        color_enabled=(not args.no_color and os.environ.get("NO_COLOR") is None),
    )
    try:
        with progress.phase("Discovering providers, free tiers and quotas"):
            creds, providers_report, candidates = discover(ctx)
        with progress.phase("Scoring models against Artificial Analysis"):
            lib, candidates = evaluate_candidates(candidates, ctx)
        if args.include_exhausted:
            chart_candidates, exhausted_candidates = candidates, []
        else:
            chart_candidates = [c for c in candidates if not quota_exhausted(c)]
            exhausted_candidates = [c for c in candidates if quota_exhausted(c)]
        groups = build_groups(chart_candidates)
        exhausted_groups = collapse_exhausted_groups(build_groups(exhausted_candidates)) if exhausted_candidates else []
        top_n = min(args.top, len(groups)) if groups else args.top
    except Exception as exc:  # noqa: BLE001
        print(f"{APP_NAME}: fatal error: {exc}", file=sys.stderr)
        return 1

    use_color = sys.stdout.isatty() and not args.no_color and os.environ.get("NO_COLOR") is None

    if args.json:
        payload = {
            "tool": APP_NAME,
            "version": VERSION,
            "generated_at": now_iso(),
            "top_n": args.top,
            "scoring": {
                "method": "weighted composite, renormalized over available benchmarks, coverage penalty at 75% core weight",
                "weights": {
                    "frontiercode-2-0": 0.40,
                    "frontiercode_fallback": 0.40,
                    "terminalbench-4-1": 0.35,
                    "terminalbench-4-0_fallback": 0.35,
                    "scicode": 0.15,
                    "livecodebench": 0.10,
                },
            },
            "providers": providers_report,
            "quota": {
                "probes_skipped": bool(args.skip_quota_probes or args.offline),
                "exhausted_included_in_ranking": bool(args.include_exhausted),
                "exhausted_count": len(exhausted_groups),
                "exhausted_route_count": len(exhausted_candidates),
            },
            "top": [serialize_group(g) for g in groups[:top_n]],
            "models": [serialize_group(g) for g in groups],
            "exhausted": [serialize_group(g) for g in exhausted_groups],
            "warnings": WARNINGS,
            "cache_dir": str(CACHE_DIR),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    report = render_report(providers_report, groups, top_n, use_color, ctx, verbose=args.verbose, exhausted_groups=exhausted_groups)
    sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
