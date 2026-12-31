"""Push-to-talk dictation via local Qwen3-ASR or cloud ASR."""

from __future__ import annotations

import argparse
import base64
import ctypes
import io
import json
import logging
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import types
import uuid
import wave
from collections.abc import Callable
from ctypes import wintypes
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast
from urllib.parse import urlsplit

import keyboard

if TYPE_CHECKING:
    import numpy as np
    import requests
    import sounddevice as sd
    from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "config.json"
LOG_DIR = ROOT / "logs"

_PROCESS_T0 = time.perf_counter()

logger = logging.getLogger("dictate")

MutexHandle = wintypes.HANDLE
_mutex_handle: int | None = None

_ASR_TIMEOUT = (5, 15)
_LOCAL_ASR_TIMEOUT = (1.0, 30.0)
_LOCAL_START_WAIT_SECONDS = 240.0
_ASR_RETRY_BUDGET_SECONDS = 45.0
_MIN_AUDIO_SECONDS = 0.3
_STREAM_STALE_SECONDS = 2.0
_STREAM_MONITOR_INTERVAL_SECONDS = 1.0
_STREAM_RETRY_DELAYS = (5.0, 15.0, 30.0, 60.0)
_STREAM_FAILURE_LOG_INTERVAL_SECONDS = 300.0
_HOTKEY_REPEAT_GAP_SECONDS = 2.0
_RETRIABLE_STATUS = (408, 429, 502, 503, 504)
_RESET_HOTKEY = "ctrl+alt+r"
_QUIT_WATCHDOG_SECONDS = 3.0
_QUIT_KEY_SCAN = 16
_RESET_KEY_SCAN = 19
_scans_lock = threading.Lock()
_scans_resolved = False
_preload_started = False
_preload_done = threading.Event()
_VK_LCONTROL = 0xA2
_VK_RCONTROL = 0xA3
_VK_LMENU = 0xA4
_VK_RMENU = 0xA5
_VK_Q = 0x51
_VK_R = 0x52
_VK_LSHIFT = 0xA0
_VK_RSHIFT = 0xA1


def _resolve_hotkey_scans() -> None:
    """Resolve Q/R scan codes once; slow keymap init stays off module import."""
    global _QUIT_KEY_SCAN, _RESET_KEY_SCAN, _scans_resolved
    with _scans_lock:
        if _scans_resolved:
            return
        q_codes = keyboard.key_to_scan_codes("q")
        r_codes = keyboard.key_to_scan_codes("r")
        if not q_codes or not r_codes:
            raise ValueError("Empty scan code result")
        _QUIT_KEY_SCAN = q_codes[0]
        _RESET_KEY_SCAN = r_codes[0]
        _scans_resolved = True


def _preload_one(module_name: str) -> None:
    """Import a module in a preload worker, logging any failure."""
    try:
        __import__(module_name)
    except Exception:
        logger.exception("Preload of %s failed", module_name)


def _preload_scans() -> None:
    """Resolve hotkey scan codes during preload without aborting startup."""
    try:
        _resolve_hotkey_scans()
    except Exception:
        logger.exception("Hotkey scan preload failed")


def _preload_modules() -> None:
    """Warm heavy third-party imports and keymap off the main startup path."""
    try:
        workers = [
            threading.Thread(target=_preload_one, args=("numpy",), daemon=True),
            threading.Thread(target=_preload_one, args=("requests",), daemon=True),
            threading.Thread(target=_preload_scans, daemon=True),
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
    except Exception:
        logger.exception("Module preload failed")
    finally:
        _preload_done.set()


def _start_preload() -> None:
    """Start the daemon preload thread once."""
    global _preload_started
    if _preload_started:
        return
    _preload_started = True
    try:
        threading.Thread(target=_preload_modules, daemon=True).start()
    except Exception:
        _preload_started = False
        logger.exception("Failed to start preload thread")


INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
ERROR_ALREADY_EXISTS = 183


class AppConfig(TypedDict):
    backend: str
    endpoint: str
    model: str
    api_key_env: str
    local_endpoint: str
    local_model: str
    fallback_to_cloud: bool
    local_autostart: bool
    local_punctuation_restore: bool
    local_punctuation_model: str
    local_wsl_distro: str
    hotkey: str
    quit_hotkey: str
    language: str
    sample_rate: int
    max_seconds: float
    device: int | None


DEFAULT_CONFIG: AppConfig = {
    "backend": "local",
    "endpoint": "https://api.example.com/v1/chat/completions",
    "model": "your-cloud-asr-model",
    "api_key_env": "CLOUD_ASR_API_KEY",
    "local_endpoint": "http://127.0.0.1:18000/v1/audio/transcriptions",
    "local_model": "Qwen3-ASR-1.7B",
    "fallback_to_cloud": True,
    "local_autostart": True,
    "local_punctuation_restore": False,
    "local_punctuation_model": "",
    "local_wsl_distro": "Ubuntu-24.04",
    "hotkey": "f4",
    "quit_hotkey": "ctrl+alt+q",
    "language": "zh",
    "sample_rate": 16000,
    "max_seconds": 60.0,
    "device": None,
}

_STR_KEYS = (
    "backend",
    "endpoint",
    "model",
    "api_key_env",
    "local_endpoint",
    "local_model",
    "local_wsl_distro",
    "hotkey",
    "quit_hotkey",
    "language",
)
_BOOL_KEYS = ("fallback_to_cloud", "local_autostart", "local_punctuation_restore")


def _key_down(vk: int) -> bool:
    """Return True if the given virtual key is currently held down."""
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


def _ctrl_alt_chord_down() -> bool:
    """Return True when Ctrl+left Alt is held (excluding AltGr/right Alt)."""
    ctrl = _key_down(_VK_LCONTROL) or _key_down(_VK_RCONTROL)
    return ctrl and _key_down(_VK_LMENU) and not _key_down(_VK_RMENU)


def validate_config(raw: Any) -> AppConfig:
    """Validate merged config values and reject unknown or mistyped keys."""
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a JSON object")
    unknown = set(raw.keys()) - set(DEFAULT_CONFIG.keys())
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    merged = {**DEFAULT_CONFIG, **raw}
    for k in _STR_KEYS:
        if not isinstance(merged[k], str) or not merged[k].strip():
            raise ValueError(f"Config key '{k}' must be a non-empty string")
    if merged["backend"] not in ("local", "cloud"):
        raise ValueError("Config key 'backend' must be local or cloud")
    if not merged["local_endpoint"].startswith(("http://", "https://")):
        raise ValueError("Config key 'local_endpoint' must be an HTTP URL")
    for k in _BOOL_KEYS:
        if not isinstance(merged[k], bool):
            raise ValueError(f"Config key '{k}' must be a boolean")
    if merged["language"] not in ("zh", "en", "auto"):
        raise ValueError("Config key 'language' must be zh, en or auto")
    if not isinstance(merged["local_punctuation_model"], str):
        raise ValueError("Config key 'local_punctuation_model' must be a string")
    if merged["local_punctuation_restore"] and not merged[
        "local_punctuation_model"
    ].strip():
        raise ValueError(
            "Config key 'local_punctuation_model' is required when "
            "local_punctuation_restore is true"
        )
    if merged["quit_hotkey"].strip().lower() != "ctrl+alt+q":
        raise ValueError("Config key 'quit_hotkey' only supports 'ctrl+alt+q'")
    if merged["hotkey"].strip().lower() in ("q", "r", "ctrl+alt+q", "ctrl+alt+r"):
        raise ValueError("Config key 'hotkey' conflicts with quit/reset hotkeys")
    sr = merged["sample_rate"]
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise ValueError("Config key 'sample_rate' must be a positive integer")
    ms = merged["max_seconds"]
    if (
        isinstance(ms, bool)
        or not isinstance(ms, (int, float))
        or not math.isfinite(ms)
        or ms < 1
    ):
        raise ValueError("Config key 'max_seconds' must be a finite number >= 1")
    dev = merged["device"]
    if dev is not None and (isinstance(dev, bool) or not isinstance(dev, int)):
        raise ValueError("Config key 'device' must be an integer or null")
    return cast(
        AppConfig,
        {
            **merged,
            "max_seconds": float(ms),
        },
    )


def setup_logger(log_dir: Path = LOG_DIR) -> logging.Logger:
    """Configure file rotation logger once at process entry."""
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = RotatingFileHandler(
        log_dir / "dictate.log",
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    if sys.stderr is not None:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


def _excepthook(
    exc_type: type[BaseException], exc: BaseException, tb: types.TracebackType | None
) -> None:
    logger.error("Unhandled error", exc_info=(exc_type, exc, tb))


def _thread_excepthook(args: Any) -> None:
    thread_name = getattr(getattr(args, "thread", None), "name", "?")
    logger.error(
        "Unhandled thread error in %s",
        thread_name,
        exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
    )


def load_config(path: Path | None = None) -> AppConfig:
    """Load config file over defaults and validate."""
    merged: dict[str, Any] = dict(DEFAULT_CONFIG)
    target = CONFIG_PATH if path is None else path
    if target.exists():
        with target.open("r", encoding="utf-8") as f:
            loaded: Any = json.load(f)
        if not isinstance(loaded, dict):
            raise ValueError("Config root must be a JSON object")
        merged.update(loaded)
    return validate_config(merged)


def build_wav_bytes(samples: NDArray[np.int16], sample_rate: int) -> bytes:
    """Encode mono int16 samples into WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def extract_text(payload: Any) -> str:
    """Extract transcription text with strict structure checks."""
    if not isinstance(payload, dict):
        raise ValueError("Response payload must be an object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("No choices in response")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ValueError("Invalid choice item")
    message = choice.get("message")
    if message is None:
        return ""
    if not isinstance(message, dict):
        raise ValueError("Invalid message object")
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts).strip()
    raise ValueError("Unexpected content format in response")


def extract_local_text(payload: Any) -> str:
    """Extract transcription text from an OpenAI-compatible local ASR response."""
    if not isinstance(payload, dict):
        raise ValueError("Local ASR payload must be an object")
    text = payload.get("text")
    if not isinstance(text, str):
        raise ValueError("Local ASR payload missing string 'text'")
    return text.strip()


_TRAILING_CLOSERS = " \t\r\n\"'\u201d\u2019\uff09)】》」』]\uff3d"


_LOCAL_TAG_RE = re.compile(
    r"<(?:comma|period|questionmark|exclamationmark|exclaim|other|noise)>",
    re.IGNORECASE,
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_PUNCTUATOR_RETRY_SECONDS = 60.0
_PUNCTUATOR_LOCK = threading.Lock()
_punctuator_cache: tuple[str, Any] | None = None
_punctuator_fail_cache: tuple[str, float] | None = None


class _PunctuatorCooldown(Exception):
    """Raised when a failed punctuation model path is still in cooldown."""


def _strip_local_tags(text: str) -> str:
    cleaned = _LOCAL_TAG_RE.sub(" ", text)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _get_local_punctuator(model_path: str) -> Any:
    global _punctuator_cache, _punctuator_fail_cache
    path = model_path.strip()
    with _PUNCTUATOR_LOCK:
        if _punctuator_cache is not None and _punctuator_cache[0] == path:
            return _punctuator_cache[1]
        if (
            _punctuator_fail_cache is not None
            and _punctuator_fail_cache[0] == path
            and time.monotonic() - _punctuator_fail_cache[1] < _PUNCTUATOR_RETRY_SECONDS
        ):
            raise _PunctuatorCooldown(path)
        try:
            import sherpa_onnx

            model_cfg = sherpa_onnx.OfflinePunctuationModelConfig(
                ct_transformer=path,
                num_threads=2,
            )
            punct = sherpa_onnx.OfflinePunctuation(
                sherpa_onnx.OfflinePunctuationConfig(model=model_cfg)
            )
        except Exception as exc:
            _punctuator_fail_cache = (path, time.monotonic())
            raise RuntimeError(f"failed to load punctuation model: {exc}") from exc
        _punctuator_cache = (path, punct)
        _punctuator_fail_cache = None
        return punct


def restore_local_punctuation(
    text: str,
    cfg: AppConfig,
    check_cancel: Callable[[], None] | None = None,
) -> str:
    """Restore punctuation via optional local CPU model before normalization."""
    def cancel_now() -> None:
        if check_cancel is not None:
            check_cancel()

    if not cfg["local_punctuation_restore"] or cfg["language"] == "en":
        return text
    cleaned = _strip_local_tags(text)
    if not cleaned:
        return ""
    if not _CJK_RE.search(cleaned):
        return cleaned

    cancel_now()
    try:
        punct = _get_local_punctuator(cfg["local_punctuation_model"])
    except _PunctuatorCooldown:
        return text
    except Exception as exc:  # noqa: BLE001  # fallback to original text
        logger.warning(
            "Local punctuation model load failed: %s",
            _sanitize_snippet(str(exc), ""),
        )
        return text

    cancel_now()
    try:
        with _PUNCTUATOR_LOCK:
            out = punct.add_punctuation(cleaned)
    except Exception as exc:  # noqa: BLE001  # fallback to original text
        logger.warning(
            "Local punctuation restore failed: %s",
            _sanitize_snippet(str(exc), ""),
        )
        return text
    cancel_now()
    return str(out).strip()


def normalize_punctuation(text: str) -> str:
    """Turn inner fullwidth punctuation into commas, keep the final mark."""
    tail_stripped = text.rstrip(_TRAILING_CLOSERS)
    suffix = text[len(tail_stripped) :]
    final_mark = ""
    if tail_stripped.endswith(("。", "\uff01", "\uff1f")):
        final_mark = tail_stripped[-1]
        tail_stripped = tail_stripped[:-1]
    body = (
        tail_stripped.replace("。", "，")
        .replace("\uff01", "，")
        .replace("\uff1f", "，")
    )
    body = re.sub(r"，{2,}", "，", body).rstrip("，")
    return body + final_mark + suffix


def _sanitize_snippet(text: str, secret: str) -> str:
    """Mask secret and strip control/newline chars from error snippets."""
    masked = text.replace(secret, "***") if secret else text
    return "".join(ch for ch in masked if ch.isprintable())[:200]


class _ASRCancelled(Exception):
    """Raised internally when an ASR request is cancelled by the caller."""


def transcribe_local_wav(
    wav_bytes: bytes,
    cfg: AppConfig,
    session: requests.Session,
    cancel_event: threading.Event | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> str:
    """Send WAV bytes to the local OpenAI-compatible ASR endpoint."""

    def check_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise _ASRCancelled
        if cancel_check is not None and cancel_check():
            raise _ASRCancelled

    check_cancelled()
    files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
    data: dict[str, str] = {
        "model": cfg["local_model"],
        "response_format": "json",
    }
    if cfg["language"] in ("zh", "en"):
        data["language"] = cfg["language"]
    t0 = time.perf_counter()
    resp = session.post(
        cfg["local_endpoint"],
        files=files,
        data=data,
        timeout=_LOCAL_ASR_TIMEOUT,
        proxies={"http": "", "https": ""},
    )
    try:
        check_cancelled()
        elapsed = time.perf_counter() - t0
        if resp.status_code != 200:
            snippet = _sanitize_snippet(resp.text, "")
            raise RuntimeError(f"Local HTTP {resp.status_code}: {snippet}")
        raw_text = extract_local_text(resp.json())
        p0 = time.perf_counter()
        restored = restore_local_punctuation(
            raw_text, cfg, check_cancel=check_cancelled
        )
        punct_ms = (time.perf_counter() - p0) * 1000.0
        check_cancelled()
        text = normalize_punctuation(restored)
        logger.info(
            "ASR ok: %.2fs (punct %.0fms), chars=%d (backend=local)",
            elapsed,
            punct_ms,
            len(text),
        )
        return text
    finally:
        resp.close()


def transcribe_wav(
    wav_bytes: bytes,
    cfg: AppConfig,
    session: requests.Session,
    cancel_event: threading.Event | None = None,
    cancel_check: Callable[[], bool] | None = None,
    backend_sink: list[str] | None = None,
) -> str:
    """Transcribe with the configured backend and optional cloud fallback."""
    import requests

    if cfg["backend"] == "local":
        try:
            text = transcribe_local_wav(
                wav_bytes,
                cfg,
                session,
                cancel_event=cancel_event,
                cancel_check=cancel_check,
            )
            if backend_sink is not None:
                backend_sink.append("local")
            return text
        except _ASRCancelled:
            raise
        except (requests.RequestException, RuntimeError, ValueError, OSError) as exc:
            if not cfg["fallback_to_cloud"]:
                raise
            logger.warning("Local ASR failed (%s); falling back to cloud", exc)
            text = transcribe_cloud_wav(
                wav_bytes,
                cfg,
                session,
                cancel_event=cancel_event,
                cancel_check=cancel_check,
            )
            if backend_sink is not None:
                backend_sink.append("cloud_fallback")
            return text
    text = transcribe_cloud_wav(
        wav_bytes,
        cfg,
        session,
        cancel_event=cancel_event,
        cancel_check=cancel_check,
    )
    if backend_sink is not None:
        backend_sink.append("cloud")
    return text


def transcribe_cloud_wav(
    wav_bytes: bytes,
    cfg: AppConfig,
    session: requests.Session,
    cancel_event: threading.Event | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> str:
    """Send WAV bytes to the cloud ASR endpoint with bounded retries."""
    import requests
    from requests.exceptions import ChunkedEncodingError

    key = os.environ.get(cfg["api_key_env"], "").strip()
    if not key:
        raise RuntimeError(f"Env {cfg['api_key_env']} is not set")
    data_url = "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode("ascii")
    body: dict[str, Any] = {
        "model": cfg["model"],
        "messages": [
            {
                "role": "user",
                "content": [{"type": "input_audio", "input_audio": {"data": data_url}}],
            }
        ],
        "asr_options": {"language": cfg["language"]},
        "stream": False,
    }
    req_id = str(uuid.uuid4())
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "X-Model-Request-Id": req_id,
    }

    def check_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise _ASRCancelled
        if cancel_check is not None and cancel_check():
            raise _ASRCancelled

    def wait_before_retry(delay: float) -> None:
        if cancel_event is not None and cancel_check is None:
            if cancel_event.wait(delay):
                raise _ASRCancelled
            return
        if cancel_event is None and cancel_check is None:
            time.sleep(delay)
            return
        deadline = time.monotonic() + delay
        while True:
            check_cancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            step = min(0.1, remaining)
            if cancel_event is not None:
                if cancel_event.wait(step):
                    raise _ASRCancelled
            else:
                time.sleep(step)

    def retry_delay(resp: Any, attempt: int) -> float:
        raw = resp.headers.get("Retry-After", "") if resp.headers else ""
        try:
            return min(max(float(raw), 0.0), 5.0)
        except (TypeError, ValueError):
            return 0.5 * attempt

    max_attempts = 3
    start_all = time.perf_counter()
    for attempt in range(1, max_attempts + 1):
        check_cancelled()
        if attempt > 1 and (
            time.perf_counter() - start_all >= _ASR_RETRY_BUDGET_SECONDS
        ):
            raise RuntimeError("ASR retry time budget exceeded")
        t0 = time.perf_counter()
        try:
            resp = session.post(
                cfg["endpoint"], json=body, headers=headers, timeout=_ASR_TIMEOUT
            )
            try:
                check_cancelled()
                elapsed = time.perf_counter() - t0
                if resp.status_code in _RETRIABLE_STATUS and attempt < max_attempts:
                    delay = retry_delay(resp, attempt)
                    logger.warning(
                        "ASR HTTP %d, retry %d/%d in %.1fs",
                        resp.status_code,
                        attempt,
                        max_attempts - 1,
                        delay,
                    )
                    wait_before_retry(delay)
                    continue
                if resp.status_code != 200:
                    snippet = _sanitize_snippet(resp.text, key)
                    raise RuntimeError(f"HTTP {resp.status_code}: {snippet}")
                text = normalize_punctuation(extract_text(resp.json()))
                logger.info(
                    "ASR ok: %.2fs, chars=%d (attempt %d)", elapsed, len(text), attempt
                )
                return text
            finally:
                resp.close()
        except (
            requests.ConnectionError,
            requests.Timeout,
            ChunkedEncodingError,
        ) as exc:
            if attempt >= max_attempts:
                raise
            logger.warning(
                "ASR network error (%s), retry %d/%d",
                type(exc).__name__,
                attempt,
                max_attempts - 1,
            )
            wait_before_retry(0.5 * attempt)
    raise RuntimeError("ASR request failed after retries")


def _windows_to_wsl_path(path: Path) -> str:
    """Translate a Windows drive path to its WSL /mnt/<drive> path."""
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    if not drive:
        raise ValueError(f"Path has no drive: {path}")
    rest = str(resolved)[len(resolved.drive) :].replace("\\", "/")
    return f"/mnt/{drive}{rest}"


def _local_health_url(local_endpoint: str) -> str:
    """Derive the vLLM health URL from the transcription endpoint."""
    parts = urlsplit(local_endpoint)
    if not parts.scheme or not parts.netloc:
        raise ValueError(f"Invalid local endpoint: {local_endpoint}")
    return f"{parts.scheme}://{parts.netloc}/health"


def _silence_wav(duration: float = 0.2, sample_rate: int = 16000) -> bytes:
    """Build a short silent PCM WAV used to warm the local model."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(duration * sample_rate))
    return buf.getvalue()


_local_service_proc: subprocess.Popen[bytes] | None = None


def _run_local_service_script(cfg: AppConfig) -> bool:
    """Spawn the WSL vLLM server as a background process."""
    global _local_service_proc
    if cfg["local_model"] != DEFAULT_CONFIG["local_model"]:
        logger.warning(
            "Refusing local_asr.sh auto-launch for local_model '%s' (script only "
            "manages default '%s'); start non-default local services externally.",
            cfg["local_model"],
            DEFAULT_CONFIG["local_model"],
        )
        return False
    script = ROOT / "scripts" / "local_asr.sh"
    if not script.exists():
        logger.warning("Local ASR launcher not found: %s", script)
        return False
    try:
        wsl_script = _windows_to_wsl_path(script)
    except ValueError as exc:
        logger.warning("Cannot resolve local ASR launcher path: %s", exc)
        return False
    try:
        parts = urlsplit(cfg["local_endpoint"])
        port = parts.port
        if port is None:
            port = 443 if parts.scheme == "https" else 80
        if not 1 <= port <= 65535:
            raise ValueError("port out of range")
    except ValueError as exc:
        logger.warning("Invalid local endpoint: %s", exc)
        return False
    env_args = [
        f"LOCAL_ASR_PORT={port}",
        f"LOCAL_ASR_MODEL_NAME={cfg['local_model']}",
    ]
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with (LOG_DIR / "local-asr.log").open("ab") as log_file:
            proc = subprocess.Popen(
                [
                    "wsl.exe",
                    "-d",
                    cfg["local_wsl_distro"],
                    "--",
                    "env",
                    *env_args,
                    "bash",
                    wsl_script,
                    "start",
                ],
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    except OSError as exc:
        logger.warning("Failed to launch local ASR service: %s", exc)
        return False
    _local_service_proc = proc
    logger.info("Local ASR launcher started (pid=%d)", proc.pid)
    return True


def _local_asr_ready(cfg: AppConfig) -> bool:
    """Return True when the local ASR health endpoint responds 200."""
    import requests

    try:
        resp = requests.get(
            _local_health_url(cfg["local_endpoint"]),
            timeout=2,
            proxies={"http": "", "https": ""},
        )
        try:
            return resp.status_code == 200
        finally:
            resp.close()
    except requests.RequestException:
        return False


def _warmup_local_asr(cfg: AppConfig) -> bool:
    """Send one silent request so the first dictation is fast."""
    import requests

    session = requests.Session()
    try:
        transcribe_local_wav(_silence_wav(), cfg, session)
        return True
    except (requests.RequestException, RuntimeError, ValueError, OSError) as exc:
        logger.warning("Local ASR warmup failed: %s", exc)
        return False
    finally:
        session.close()


def _ensure_local_service(cfg: AppConfig, wait: bool = False) -> bool:
    """Start the WSL vLLM service and optionally wait for health and warmup."""
    if cfg["backend"] != "local":
        return True
    if _local_asr_ready(cfg):
        logger.info("Local ASR service already ready")
        if wait:
            return _warmup_local_asr(cfg)
        return True
    started = _run_local_service_script(cfg)
    if not started:
        logger.warning("Local ASR launcher failed to start")
        return False
    if not wait:
        return True
    deadline = time.monotonic() + _LOCAL_START_WAIT_SECONDS
    while time.monotonic() < deadline:
        if _local_asr_ready(cfg):
            logger.info("Local ASR service ready")
            return _warmup_local_asr(cfg)
        time.sleep(1.0)
    logger.warning("Local ASR service not ready after %.0fs", _LOCAL_START_WAIT_SECONDS)
    return False


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("_input", _INPUT_UNION)]


def prepare_text_units(text: str) -> list[int]:
    """Flatten text into UTF-16 code units, neutralizing newlines and control chars."""
    cleaned = "".join(
        ch if (ord(ch) >= 0x20 and ch not in "\r\n\t") else " " for ch in text
    ).strip()
    encoded = cleaned.encode("utf-16-le")
    return [
        int.from_bytes(encoded[i : i + 2], "little") for i in range(0, len(encoded), 2)
    ]


_SEND_USER32: Any = None


def _send_input_api() -> Any:
    global _SEND_USER32
    if _SEND_USER32 is None:
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.SendInput.argtypes = [
            wintypes.UINT,
            ctypes.POINTER(_INPUT),
            ctypes.c_int,
        ]
        u32.SendInput.restype = wintypes.UINT
        _SEND_USER32 = u32
    return _SEND_USER32


def type_text(text: str) -> bool:
    """Type text via SendInput Unicode; return False if injection incomplete."""
    units = prepare_text_units(text)
    if not units:
        return True
    n = len(units) * 2
    events = (_INPUT * n)()
    for idx, code_unit in enumerate(units):
        for offset, flags in enumerate(
            (KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)
        ):
            ev = events[idx * 2 + offset]
            ev.type = INPUT_KEYBOARD
            ev._input.ki.wVk = 0
            ev._input.ki.wScan = code_unit
            ev._input.ki.dwFlags = flags
            ev._input.ki.time = 0
            ev._input.ki.dwExtraInfo = 0
    u32 = _send_input_api()
    ptr = ctypes.cast(events, ctypes.POINTER(_INPUT))
    sent = int(u32.SendInput(n, ptr, ctypes.sizeof(_INPUT)))
    if sent != n:
        logger.warning(
            "SendInput injected %d/%d events (winerr=%d)",
            sent,
            n,
            ctypes.get_last_error(),
        )
        return False
    return True


def rounded_rect_points(
    x1: float, y1: float, x2: float, y2: float, r: float
) -> list[float]:
    """Build polygon points approximating a rounded rectangle."""
    return [
        x1 + r,
        y1,
        x2 - r,
        y1,
        x2,
        y1,
        x2,
        y1 + r,
        x2,
        y2 - r,
        x2,
        y2,
        x2 - r,
        y2,
        x1 + r,
        y2,
        x1,
        y2,
        x1,
        y2 - r,
        x1,
        y1 + r,
        x1,
        y1,
    ]


_BAR_COUNT = 11
_TEXT_X_OFFSET = 106
_PILL_RIGHT_PAD = 26
_PILL_MIN_W = 236
_PILL_MAX_W = 640
_PILL_H = 48
_SHADOW_PAD = 18
_FONT_PX = 15
_RENDER_SCALE = 2
_FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
_FONT_CACHE: dict[int, Any] = {}
_BADGE_H = 24
_BADGE_PAD_X = 8
_BADGE_GAP = 10
_BADGE_RIGHT_PAD = 14
_PREVIEW_MAX_PX = 480
_BACKEND_BADGES: dict[str, tuple[str, tuple[int, int, int], tuple[int, int, int]]] = {
    "local": ("本地", (21, 128, 61), (230, 247, 235)),
    "cloud": ("云端", (29, 78, 216), (232, 240, 254)),
    "cloud_fallback": ("回退云端", (194, 65, 12), (255, 241, 224)),
}


def backend_badge(
    backend: str,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int]]:
    """Return (label, fg_rgb, bg_rgb) for a backend state."""
    return _BACKEND_BADGES.get(backend, _BACKEND_BADGES["local"])


def _badge_width(label: str) -> int:
    """Pixel width of the rounded backend badge, excluding gap."""
    if not label:
        return 0
    return estimate_text_px(label) + _BADGE_PAD_X * 2


def estimate_text_px(text: str) -> int:
    """Roughly estimate rendered pixel width for Microsoft YaHei UI 15px."""
    total = 0.0
    for ch in text:
        if ord(ch) >= 0x2E80:
            total += float(_FONT_PX)
        elif ch.isascii() and ch.isalnum():
            total += float(_FONT_PX) * 0.52
        else:
            total += float(_FONT_PX) * 0.42
    return int(total + 0.5)


def fit_preview_text(text: str, max_px: int = 480) -> str:
    """Collapse whitespace and truncate preview text with ellipsis to fit width."""
    clean = " ".join(text.split())
    if estimate_text_px(clean) <= max_px:
        return clean
    out = ""
    for ch in clean:
        if estimate_text_px(out + ch + "...") > max_px:
            break
        out += ch
    return out + "..."


def pill_width_for_text(text: str, badge: str = "") -> int:
    """Compute pill pixel width from text width with fixed waveform area."""
    if badge:
        raw = (
            estimate_text_px(text)
            + _TEXT_X_OFFSET
            + _BADGE_GAP
            + _badge_width(badge)
            + _BADGE_RIGHT_PAD
        )
    else:
        raw = estimate_text_px(text) + _TEXT_X_OFFSET + _PILL_RIGHT_PAD
    return max(_PILL_MIN_W, min(_PILL_MAX_W, int(raw)))


def _load_font(size_px: int) -> Any:
    if size_px not in _FONT_CACHE:
        from PIL import ImageFont

        try:
            _FONT_CACHE[size_px] = ImageFont.truetype(_FONT_PATH, size_px)
        except OSError:
            _FONT_CACHE[size_px] = ImageFont.load_default(size=size_px)
    return _FONT_CACHE[size_px]


def build_pill_base(
    width_px: int,
    text: str,
    fg_rgb: tuple[int, int, int],
    scale: int = _RENDER_SCALE,
    badge: str = "",
    badge_fg: tuple[int, int, int] = (21, 128, 61),
    badge_bg: tuple[int, int, int] = (230, 247, 235),
) -> Any:
    """Render supersampled soft-shadow white pill with anti-aliased text."""
    from PIL import Image, ImageDraw, ImageFilter

    w_hi = int(width_px) + _SHADOW_PAD * 2
    h_hi = _PILL_H + _SHADOW_PAD * 2
    base = Image.new("RGBA", (w_hi * scale, h_hi * scale), (0, 0, 0, 0))
    x1 = _SHADOW_PAD * scale
    y1 = _SHADOW_PAD * scale
    x2 = (int(width_px) + _SHADOW_PAD) * scale
    y2 = (_SHADOW_PAD + _PILL_H) * scale
    radius = (_PILL_H // 2) * scale

    shadow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    dy = 2 * scale
    sd.rounded_rectangle(
        (x1, y1 + dy, x2, y2 + dy), radius=radius, fill=(15, 23, 42, 40)
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=5 * scale))
    base = Image.alpha_composite(base, shadow)

    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle(
        (x1, y1, x2, y2),
        radius=radius,
        fill=(255, 255, 255, 255),
        outline=(226, 228, 234, 255),
        width=scale,
    )
    font = _load_font(_FONT_PX * scale)
    draw.text(
        (x1 + _TEXT_X_OFFSET * scale, (y1 + y2) / 2),
        text,
        font=font,
        fill=(*fg_rgb, 255),
        anchor="lm",
    )
    if badge:
        bw = _badge_width(badge) * scale
        bh = _BADGE_H * scale
        bx2 = x2 - _BADGE_RIGHT_PAD * scale
        bx1 = bx2 - bw
        cy = (y1 + y2) / 2
        by1 = cy - bh / 2
        by2 = cy + bh / 2
        draw.rounded_rectangle(
            (bx1, by1, bx2, by2), radius=bh / 2, fill=(*badge_bg, 255)
        )
        draw.text(
            ((bx1 + bx2) / 2, cy),
            badge,
            font=font,
            fill=(*badge_fg, 255),
            anchor="mm",
        )
    return base


def render_frame_image(
    base_hi: Any,
    heights: list[float],
    bar_rgb: tuple[int, int, int],
    scale: int = _RENDER_SCALE,
) -> Any:
    """Draw live waveform bars onto cached supersampled pill and downsample."""
    from PIL import Image, ImageDraw

    img = base_hi.copy()
    draw = ImageDraw.Draw(img)
    x_start = (_SHADOW_PAD + 26) * scale
    cy = (_SHADOW_PAD + _PILL_H / 2) * scale
    bar_w = 3.0 * scale
    for i, h_val in enumerate(heights):
        cx = x_start + i * 6.5 * scale
        hh = max(3.0, h_val) * scale / 2
        draw.rounded_rectangle(
            (cx - bar_w / 2, cy - hh, cx + bar_w / 2, cy + hh),
            radius=bar_w / 2,
            fill=(*bar_rgb, 255),
        )
    size_1x = (img.width // scale, img.height // scale)
    return img.resize(size_1x, Image.Resampling.LANCZOS)


def to_premultiplied_bgra(img: Any) -> bytes:
    """Convert RGBA image to premultiplied BGRA bytes for UpdateLayeredWindow."""
    import numpy as np

    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    a = arr[:, :, 3:4].astype(np.uint32)
    rgb = arr[:, :, :3].astype(np.uint32)
    pm = ((rgb * a + 127) // 255).astype(np.uint8)
    bgra = np.dstack((pm[:, :, 2], pm[:, :, 1], pm[:, :, 0], arr[:, :, 3]))
    return np.ascontiguousarray(bgra).tobytes()


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class _SIZE(ctypes.Structure):
    _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


def build_dib_info(width_px: int, height_px: int) -> _BITMAPINFO:
    """Build 32-bit top-down BI_RGB BITMAPINFO header."""
    bi = _BITMAPINFO()
    hdr = bi.bmiHeader
    hdr.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
    hdr.biWidth = int(width_px)
    hdr.biHeight = -int(height_px)
    hdr.biPlanes = 1
    hdr.biBitCount = 32
    hdr.biCompression = 0
    return bi


def _setup_win32_layered_api() -> Any:
    """Configure ctypes signatures for UpdateLayeredWindow functions."""
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    g32 = ctypes.WinDLL("gdi32", use_last_error=True)
    pvoid = ctypes.c_void_p
    u32.GetAncestor.argtypes = [pvoid, wintypes.UINT]
    u32.GetAncestor.restype = pvoid
    u32.GetWindowLongW.argtypes = [pvoid, ctypes.c_int]
    u32.GetWindowLongW.restype = wintypes.LONG
    u32.SetWindowLongW.argtypes = [pvoid, ctypes.c_int, wintypes.LONG]
    u32.SetWindowLongW.restype = wintypes.LONG
    u32.ShowWindow.argtypes = [pvoid, ctypes.c_int]
    u32.ShowWindow.restype = wintypes.BOOL
    u32.GetDC.argtypes = [pvoid]
    u32.GetDC.restype = pvoid
    u32.ReleaseDC.argtypes = [pvoid, pvoid]
    u32.UpdateLayeredWindow.argtypes = [
        pvoid,
        pvoid,
        ctypes.POINTER(_POINT),
        ctypes.POINTER(_SIZE),
        pvoid,
        ctypes.POINTER(_POINT),
        wintypes.DWORD,
        ctypes.POINTER(_BLENDFUNCTION),
        wintypes.DWORD,
    ]
    u32.UpdateLayeredWindow.restype = wintypes.BOOL
    g32.CreateCompatibleDC.argtypes = [pvoid]
    g32.CreateCompatibleDC.restype = pvoid
    g32.DeleteDC.argtypes = [pvoid]
    g32.CreateDIBSection.argtypes = [
        pvoid,
        ctypes.POINTER(_BITMAPINFO),
        wintypes.UINT,
        ctypes.POINTER(pvoid),
        pvoid,
        wintypes.DWORD,
    ]
    g32.CreateDIBSection.restype = pvoid
    g32.SelectObject.argtypes = [pvoid, pvoid]
    g32.SelectObject.restype = pvoid
    g32.DeleteObject.argtypes = [pvoid]
    return u32, g32


def is_stale_overlay_action(action: str, seq: int, latest_seq: int) -> bool:
    """Return True for messages from an older recording than latest_seq."""
    return seq >= 0 and seq < latest_seq


class Overlay:
    """Anti-aliased per-pixel-alpha white pill rendered via Pillow + GDI."""

    def __init__(self, level_ref: list[float]) -> None:
        self.q: queue.Queue[tuple[str, str, int, str]] = queue.Queue()
        self.level_ref = level_ref
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.done_event = threading.Event()
        self.failed = False
        self.backend = "local"
        self._backend_by_seq: dict[int, str] = {}

    def start(self) -> None:
        self.thread.start()

    def set_backend(self, backend: str, seq: int | None = None) -> None:
        """Bind a backend label to one recording sequence or the default."""
        if seq is None:
            self.backend = backend
            return
        self._backend_by_seq[seq] = backend
        if len(self._backend_by_seq) > 64:
            for old_seq in sorted(self._backend_by_seq)[:-32]:
                self._backend_by_seq.pop(old_seq, None)

    def _backend_for_seq(self, seq: int) -> str:
        return self._backend_by_seq.get(seq, self.backend)

    def post(self, action: str, text: str = "", seq: int = -1) -> None:
        self.q.put((action, text, seq, self._backend_for_seq(seq)))

    def _run(self) -> None:
        time.sleep(0.01)  # let main return from Thread.start() first
        try:
            self._mainloop()
        except Exception:
            self.failed = True
            logger.exception("Overlay failed")
        finally:
            self.done_event.set()

    def _mainloop(self) -> None:
        import tkinter as tk

        root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.update_idletasks()
        u32, g32 = _setup_win32_layered_api()
        hwnd = u32.GetAncestor(root.winfo_id(), 2) or root.winfo_id()

        WS_EX_LAYERED = 0x00080000
        WS_EX_NOACTIVATE = 0x08000000
        WS_EX_TOOLWINDOW = 0x00000080
        style = u32.GetWindowLongW(hwnd, -20) & 0xFFFFFFFF
        u32.SetWindowLongW(
            hwnd, -20, style | WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        )
        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()
        state: dict[str, Any] = {
            "mode": "hide",
            "seq": -1,
            "latest_seq": 0,
            "closed": False,
        }
        frame_ctx: dict[str, Any] = {
            "width": 272,
            "text": "",
            "fg": (63, 63, 70),
            "badge": backend_badge("local"),
            "key": None,
        }
        base_cache: dict[Any, Any] = {}
        bar_heights = [3.0] * _BAR_COUNT
        timer_id: list[str | None] = [None]
        base_hdc = u32.GetDC(hwnd)
        mem_dc = g32.CreateCompatibleDC(base_hdc)

        def push_frame(img: Any, pos_override: tuple[int, int] | None = None) -> None:
            w_px, h_px = img.size
            buf = to_premultiplied_bgra(img)
            bi = build_dib_info(w_px, h_px)
            bits = ctypes.c_void_p()
            hbmp = g32.CreateDIBSection(
                base_hdc, ctypes.byref(bi), 0, ctypes.byref(bits), None, 0
            )
            if not hbmp:
                logger.warning("CreateDIBSection failed")
                return
            old_obj = g32.SelectObject(mem_dc, hbmp)
            try:
                ctypes.memmove(bits, buf, len(buf))
                u32.ShowWindow(hwnd, 4)
                pos = (
                    pos_override
                    if pos_override is not None
                    else (
                        screen_w // 2 - w_px // 2,
                        screen_h - _SHADOW_PAD - _PILL_H - 64,
                    )
                )
                dst = _POINT(pos[0], pos[1])
                sz = _SIZE(w_px, h_px)
                src = _POINT(0, 0)
                blend = _BLENDFUNCTION(0, 0, 255, 1)
                ok = u32.UpdateLayeredWindow(
                    hwnd,
                    base_hdc,
                    ctypes.byref(dst),
                    ctypes.byref(sz),
                    mem_dc,
                    ctypes.byref(src),
                    0,
                    ctypes.byref(blend),
                    2,
                )
                if not ok:
                    logger.warning(
                        "UpdateLayeredWindow failed (err=%d)", ctypes.get_last_error()
                    )
            finally:
                g32.SelectObject(mem_dc, old_obj)
                g32.DeleteObject(hbmp)

        def cancel_timer() -> None:
            if timer_id[0] is not None:
                tid = timer_id[0]
                timer_id[0] = None
                try:
                    root.after_cancel(tid)
                except tk.TclError:
                    pass

        def hide() -> None:
            cancel_timer()
            state["mode"] = "hide"
            u32.ShowWindow(hwnd, 0)

        def on_timeout() -> None:
            timer_id[0] = None
            hide()

        def show_mode(
            mode: str,
            seq: int,
            text: str,
            fg: tuple[int, int, int],
            backend: str,
            hold_ms: int = 0,
        ) -> None:
            cancel_timer()
            state["mode"] = mode
            state["seq"] = seq
            badge = backend_badge(backend)
            width_px = pill_width_for_text(text, badge[0])
            frame_ctx["width"] = width_px
            frame_ctx["text"] = text
            frame_ctx["fg"] = fg
            frame_ctx["badge"] = badge
            frame_ctx["key"] = (width_px, text, fg, badge)
            if hold_ms > 0:
                timer_id[0] = root.after(hold_ms, on_timeout)

        def fit_preview_for_backend(text: str, backend: str) -> str:
            label = backend_badge(backend)[0]
            extra = _badge_width(label) + _BADGE_GAP if label else 0
            return fit_preview_text(text, max(120, _PREVIEW_MAX_PX - extra))

        def tick() -> None:
            try:
                while True:
                    action, payload, seq, backend = self.q.get_nowait()
                    if action == "quit":
                        state["closed"] = True
                        root.destroy()
                        return
                    if is_stale_overlay_action(action, seq, int(state["latest_seq"])):
                        continue
                    if action in ("recording", "busy") and seq >= 0:
                        state["latest_seq"] = max(int(state["latest_seq"]), seq)
                    if action == "hide":
                        hide()
                    elif action == "recording":
                        show_mode(
                            "recording",
                            seq,
                            "正在聆听...",
                            (63, 63, 70),
                            backend,
                        )
                    elif action == "busy":
                        show_mode(
                            "busy",
                            seq,
                            "正在识别...",
                            (82, 82, 91),
                            backend,
                        )
                    elif action == "preview":
                        show_mode(
                            "preview",
                            seq,
                            fit_preview_for_backend(payload, backend),
                            (24, 24, 27),
                            backend,
                            hold_ms=500,
                        )
                    elif action == "empty":
                        show_mode(
                            "empty",
                            seq,
                            "未听到声音",
                            (113, 113, 122),
                            backend,
                            hold_ms=1500,
                        )
                    elif action == "error":
                        show_mode(
                            "error",
                            seq,
                            fit_preview_for_backend(payload, backend)
                            if payload
                            else "识别失败，请看日志",
                            (180, 120, 30),
                            backend,
                            hold_ms=2500 if payload else 2000,
                        )
            except queue.Empty:
                pass
            except Exception:
                logger.exception("Overlay message error")

            try:
                mode = state["mode"]
                if mode != "hide":
                    key = frame_ctx["key"]
                    base_hi = base_cache.get(key)
                    if base_hi is None:
                        badge = frame_ctx["badge"]
                        base_hi = build_pill_base(
                            frame_ctx["width"],
                            frame_ctx["text"],
                            frame_ctx["fg"],
                            badge=badge[0],
                            badge_fg=badge[1],
                            badge_bg=badge[2],
                        )
                        base_cache[key] = base_hi
                        if len(base_cache) > 8:
                            base_cache.pop(next(iter(base_cache)))
                    lvl = self.level_ref[0]
                    if mode == "recording":
                        bar_rgb = (110, 116, 130)
                    elif mode == "busy":
                        bar_rgb = (140, 145, 158)
                    else:
                        bar_rgb = (185, 188, 196)
                    for i in range(_BAR_COUNT):
                        target = 3.0
                        if mode == "recording":
                            env = 0.5 + 0.5 * abs(
                                math.sin(time.monotonic() * 6 + i * 0.85)
                            )
                            target = 3.0 + min(lvl / 450.0, 1.0) * 22.0 * env
                        elif mode == "busy":
                            phase = time.monotonic() * 5 + i * 0.7
                            target = 3.0 + 6.0 * (0.5 + 0.5 * math.sin(phase))
                        bar_heights[i] += (target - bar_heights[i]) * 0.4
                    frame_img = render_frame_image(base_hi, bar_heights, bar_rgb)
                    push_frame(frame_img)
            except Exception:
                logger.exception("Overlay render error")
            finally:
                if not state["closed"]:
                    root.after(25, tick)

        def report_cb(
            exc: type[BaseException],
            val: BaseException,
            tb: types.TracebackType | None,
        ) -> None:
            logger.error("Tk callback error", exc_info=(exc, val, tb))

        root.report_callback_exception = report_cb
        init_img = render_frame_image(
            build_pill_base(240, "", (63, 63, 70)), [3.0] * _BAR_COUNT, (185, 188, 196)
        )
        push_frame(init_img, pos_override=(-10000, -10000))
        u32.ShowWindow(hwnd, 0)
        root.after(25, tick)
        try:
            root.mainloop()
        finally:
            g32.DeleteDC(mem_dc)
            u32.ReleaseDC(hwnd, base_hdc)


class DictationApp:
    """Hold hotkey to record from a persistent mic stream, release to transcribe."""

    def __init__(self, cfg: AppConfig, paste: bool = True) -> None:
        self.cfg = cfg
        self.paste = paste
        self.level_ref = [0.0]
        self.overlay = Overlay(self.level_ref)
        self.overlay.set_backend(cfg["backend"])
        self._overlay_started = False
        self._overlay_failure_logged = False
        self.session: Any = None
        self.work_q: queue.Queue[tuple[int, list[NDArray[np.int16]], bool]] = (
            queue.Queue()
        )
        self.stop_event = threading.Event()
        self.key_held = False
        self.is_recording = False
        self.buf_lock = threading.Lock()
        self.chunks: list[NDArray[np.int16]] = []
        self.stream: sd.InputStream | None = None
        self._stream_lock = threading.RLock()
        self.last_callback_at = time.monotonic()
        self._last_status_log_at = 0.0
        self._next_stream_retry_at = 0.0
        self._reopen_failures = 0
        self._last_reopen_log_at = 0.0
        self._last_input_device_name: str | None = None
        self._stream_monitor_started = False
        self.truncated = False
        self.start_time = 0.0
        self.seq = 0
        self.reset_seq = 0
        self._quit_lock = threading.Lock()
        self._quit_started = False
        self._quit_timer: threading.Timer | None = None
        self._hooks_installed = False
        self._quit_key_down = False
        self._quit_key_down_at = 0.0
        self._reset_key_down = False
        self._reset_key_down_at = 0.0
        self._hotkey_q: queue.Queue[tuple[str, int, int | None]] = queue.Queue()
        self._hotkey_generation = 0
        self._hotkey_press_id = 0
        self._hotkey_pressed = False
        self._hotkey_pass_through = False
        self._hotkey_last_down_at = 0.0
        self._active_press_id: int | None = None
        self._hotkey_worker_started = False
        self.sample_rate = cfg["sample_rate"]
        self.max_seconds = float(cfg["max_seconds"])

    def _on_global_key_event(self, event: Any) -> bool:
        """Handle Ctrl+Alt+Q/R synchronously; return False to suppress matched key."""
        try:
            scan = int(event.scan_code)
            is_down = bool(event.event_type == keyboard.KEY_DOWN)
            now = time.monotonic()
            if scan == _QUIT_KEY_SCAN:
                if is_down and _ctrl_alt_chord_down():
                    if not self._quit_key_down or now - self._quit_key_down_at > 2.0:
                        self._quit_key_down = True
                        self._quit_key_down_at = now
                        self._request_quit()
                    return False
                if is_down and self._quit_key_down:
                    return False
                if not is_down and self._quit_key_down:
                    self._quit_key_down = False
                    return False
            if scan == _RESET_KEY_SCAN:
                if is_down and _ctrl_alt_chord_down():
                    if not self._reset_key_down or now - self._reset_key_down_at > 2.0:
                        self._reset_key_down = True
                        self._reset_key_down_at = now
                        self._manual_reset()
                    return False
                if is_down and self._reset_key_down:
                    return False
                if not is_down and self._reset_key_down:
                    self._reset_key_down = False
                    return False
            return True
        except Exception:
            logger.exception("Global hotkey handler error")
            return True

    def _reconcile_hotkey_state(self) -> None:
        """Clear stale key-down flags if the physical key is no longer held."""
        if self._quit_key_down and not _key_down(_VK_Q):
            self._quit_key_down = False
        if self._reset_key_down and not _key_down(_VK_R):
            self._reset_key_down = False

    def _get_session(self) -> Any:
        """Create the HTTP session lazily to keep startup imports off the path."""
        if self.session is None:
            import requests

            self.session = requests.Session()
        return self.session

    def _hotkey_has_modifier(self) -> bool:
        """Return True if Ctrl, Alt, or Shift is held with the hotkey."""
        return any(
            _key_down(vk)
            for vk in (
                _VK_LCONTROL,
                _VK_RCONTROL,
                _VK_LMENU,
                _VK_RMENU,
                _VK_LSHIFT,
                _VK_RSHIFT,
            )
        )

    def _on_hotkey_press_event(self) -> bool:
        """Return True to pass modified hotkeys through the keyboard hook."""
        if self._hotkey_pass_through:
            return True
        if self._hotkey_pressed:
            self._on_hotkey_down()
            return False
        if self._hotkey_has_modifier():
            self._hotkey_pass_through = True
            return True
        self._on_hotkey_down()
        return False

    def _on_hotkey_release_event(self) -> bool:
        """Return True to pass modified hotkey releases through the hook."""
        if self._hotkey_pass_through:
            self._hotkey_pass_through = False
            return True
        if not self._hotkey_pressed:
            return True
        self._on_hotkey_up()
        return False

    def _on_hotkey_down(self) -> None:
        """Handle hook key-down without blocking; suppress auto-repeat events."""
        now = time.monotonic()
        if self._hotkey_pressed:
            if now - self._hotkey_last_down_at < _HOTKEY_REPEAT_GAP_SECONDS:
                self._hotkey_last_down_at = now
                return
            self._hotkey_pressed = False
            self._enqueue_hotkey("up", self._hotkey_press_id)
        self._hotkey_pressed = True
        self._hotkey_last_down_at = now
        self._hotkey_press_id += 1
        self._enqueue_hotkey("down", self._hotkey_press_id)

    def _on_hotkey_up(self) -> None:
        """Handle hook key-up without blocking."""
        if not self._hotkey_pressed:
            return
        self._hotkey_pressed = False
        self._enqueue_hotkey("up", self._hotkey_press_id)

    def _enqueue_hotkey(self, action: str, press_id: int | None = None) -> None:
        """Queue a hotkey transition without blocking the keyboard hook."""
        self._hotkey_q.put((action, self._hotkey_generation, press_id))

    def _start_hotkey_worker(self) -> None:
        """Start the thread that executes queued hotkey transitions."""
        if self._hotkey_worker_started:
            return
        self._hotkey_worker_started = True
        threading.Thread(
            target=self._hotkey_worker_loop,
            name="hotkey-worker",
            daemon=True,
        ).start()

    def _hotkey_worker_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                action, generation, press_id = self._hotkey_q.get(timeout=0.25)
            except queue.Empty:
                continue
            if self.stop_event.is_set():
                return
            if generation != self._hotkey_generation:
                continue
            try:
                if action == "down":
                    self._on_key_down(generation, press_id)
                elif action == "up":
                    self._finish_recording(release_key=True, expected_press_id=press_id)
            except Exception:
                logger.exception("Hotkey worker failed for action %s", action)

    def _ensure_local_service_async(self) -> None:
        """Start the WSL vLLM service in the background for local mode."""
        if self.cfg["backend"] != "local" or not self.cfg["local_autostart"]:
            return
        try:
            threading.Thread(
                target=_ensure_local_service,
                args=(self.cfg, True),
                name="local-asr-service",
                daemon=True,
            ).start()
        except Exception:
            logger.exception("Failed to start local ASR service thread")

    def _is_cancelled_seq(self, seq: int) -> bool:
        with self.buf_lock:
            return self.stop_event.is_set() or seq <= self.reset_seq

    def _on_key_down(
        self, expected_generation: int | None = None, press_id: int | None = None
    ) -> None:
        """Show recording feedback first, then ensure the audio stream is ready."""
        with self.buf_lock:
            if (
                expected_generation is not None
                and expected_generation != self._hotkey_generation
            ):
                return
            if self.key_held or self.stop_event.is_set():
                return
            self.key_held = True
            self.seq += 1
            seq = self.seq
            self.chunks = []
            self.truncated = False
            self._active_press_id = press_id
            self.overlay.set_backend(self.cfg["backend"], seq=seq)
            self.overlay.post("recording", seq=seq)
        logger.info("Hotkey down (seq=%d)", seq)
        stream_ok = True
        if self._stream_monitor_started or self.stream is not None:
            try:
                stream_ok = self._ensure_stream_fresh("key-down", force=True)
            except Exception:
                logger.exception("Failed to prepare audio stream")
                stream_ok = False
        with self.buf_lock:
            released = press_id is not None and (
                not self._hotkey_pressed or self._hotkey_press_id != press_id
            )
            if released:
                if self.key_held and self.seq == seq:
                    self.key_held = False
                    self.overlay.post("hide", seq=seq)
                return
            if not stream_ok:
                if self.key_held and self.seq == seq:
                    self.overlay.post(
                        "error",
                        "麦克风音频流不可用，请检查输入设备",
                        seq=seq,
                    )
                return
            if (
                not self.key_held
                or self.stop_event.is_set()
                or self.seq != seq
                or (
                    expected_generation is not None
                    and expected_generation != self._hotkey_generation
                )
            ):
                return
            self.start_time = time.monotonic()
            self.is_recording = True

    def _finish_recording(
        self,
        release_key: bool = True,
        expected_seq: int | None = None,
        expected_press_id: int | None = None,
    ) -> None:
        """Stop collecting once and hand audio buffer to main worker."""
        if self.stop_event.is_set():
            return
        with self.buf_lock:
            if (
                expected_press_id is not None
                and self._active_press_id != expected_press_id
            ):
                return
            if expected_seq is not None and self.seq != expected_seq:
                return
            if release_key:
                self.key_held = False
            if not self.is_recording:
                return
            self.is_recording = False
            chunks = self.chunks
            self.chunks = []
            truncated = self.truncated
            seq = self.seq
            self.level_ref[0] = 0.0
            self.overlay.post("busy", seq=seq)
            self.work_q.put((seq, chunks, truncated))
        if release_key:
            logger.info("Hotkey up (seq=%d)", seq)

    def _manual_reset(self) -> None:
        """Cancel current and queued recordings and clear stuck key state."""
        with self.buf_lock:
            self.reset_seq = max(self.reset_seq, self.seq)
            self._hotkey_generation += 1
            self._active_press_id = None
            self.key_held = False
            self.is_recording = False
            self.chunks = []
            self.truncated = False
            self.level_ref[0] = 0.0
            self.overlay.post("hide")
        logger.info("Manual reset executed")

    def _audio_callback(
        self,
        indata: NDArray[np.int16],
        frames: int,
        time_info: object,
        status: object,
    ) -> None:
        import numpy as np

        expired_seq: int | None = None
        status_log: str | None = None
        try:
            with self.buf_lock:
                now = time.monotonic()
                self.last_callback_at = now
                if not self.is_recording:
                    return
                if status and now - self._last_status_log_at >= 10.0:
                    self._last_status_log_at = now
                    status_log = str(status)
                if now - self.start_time <= self.max_seconds:
                    self.chunks.append(indata.copy())
                else:
                    self.truncated = True
                    expired_seq = self.seq
            if status_log is not None:
                logger.warning("Audio callback status: %s", status_log)
            self.level_ref[0] = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2)))
        except Exception:
            logger.exception("Audio callback error")
        if expired_seq is not None:
            self._finish_recording(release_key=False, expected_seq=expired_seq)

    def _check_auto_stop(self) -> None:
        """Finish recording automatically if max duration was exceeded."""
        with self.buf_lock:
            expired = (
                self.is_recording
                and time.monotonic() - self.start_time > self.max_seconds
            )
            expired_seq = self.seq if expired else None
        if expired_seq is not None:
            logger.warning("Max recording duration reached, auto-stopping")
            self._finish_recording(release_key=False, expected_seq=expired_seq)

    def _process(
        self, seq: int, chunks: list[NDArray[np.int16]], truncated: bool
    ) -> None:
        if self._is_cancelled_seq(seq):
            return
        try:
            import numpy as np
            import requests
        except Exception:
            logger.exception("Missing runtime dependency")
            self.overlay.post("error", seq=seq)
            return
        try:
            if truncated:
                logger.warning("Recording reached max duration limit")
            audio = (
                np.concatenate(chunks, axis=0)
                if chunks
                else np.zeros((0, 1), dtype=np.int16)
            )
            if len(audio) == 0:
                logger.warning("Audio captured: 0.00s")
                if self._is_stream_stale() and (
                    self._stream_monitor_started or self.stream is not None
                ):
                    if self._ensure_stream_fresh("empty-audio", force=True):
                        self.overlay.post(
                            "error",
                            "未采集到音频，已重置麦克风，请重试",
                            seq=seq,
                        )
                    else:
                        logger.warning(
                            "Failed to recover audio stream after empty capture"
                        )
                        self.overlay.post(
                            "error",
                            "未采集到音频，麦克风重开失败，请检查设备",
                            seq=seq,
                        )
                else:
                    self.overlay.post("hide", seq=seq)
                return
            dur = len(audio) / self.sample_rate
            logger.info("Audio captured: %.2fs", dur)
            if dur < _MIN_AUDIO_SECONDS:
                self.overlay.post("hide", seq=seq)
                return
            wav_bytes = build_wav_bytes(audio, self.sample_rate)
            used_backends: list[str] = []
            text = transcribe_wav(
                wav_bytes,
                self.cfg,
                self._get_session(),
                cancel_event=self.stop_event,
                cancel_check=lambda: self._is_cancelled_seq(seq),
                backend_sink=used_backends,
            )
            if self._is_cancelled_seq(seq):
                return
            self.overlay.set_backend(
                used_backends[0] if used_backends else self.cfg["backend"], seq=seq
            )
            if text:
                if self.paste:
                    if self._is_cancelled_seq(seq):
                        return
                    if not type_text(text):
                        self.overlay.post(
                            "error",
                            "输入被拦截\uff08目标窗口可能是管理员权限\uff09",
                            seq=seq,
                        )
                        logger.warning("Text injection incomplete or blocked")
                        return
                if self._is_cancelled_seq(seq):
                    return
                self.overlay.post("preview", text, seq=seq)
                logger.info("Result ready (audio %.1fs, chars %d)", dur, len(text))
            elif not self._is_cancelled_seq(seq):
                self.overlay.post("empty", seq=seq)
        except _ASRCancelled:
            logger.info("ASR request cancelled")
        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            OSError,
            wave.Error,
        ) as exc:
            if not self._is_cancelled_seq(seq):
                self.overlay.post("error", seq=seq)
            logger.error("Transcribe failed: %s", exc)
        except Exception:
            logger.exception("Unexpected error processing recording")
            if not self._is_cancelled_seq(seq):
                self.overlay.post("error", seq=seq)

    def _request_quit(self) -> None:
        with self._quit_lock:
            if self._quit_started:
                return
            self._quit_started = True
        logger.info("Quit hotkey triggered")
        self.stop_event.set()
        try:
            timer = threading.Timer(_QUIT_WATCHDOG_SECONDS, os._exit, args=(0,))
            timer.daemon = True
            with self._quit_lock:
                self._quit_timer = timer
            timer.start()
        except Exception:
            logger.exception("Failed to start quit watchdog")
        try:
            keyboard.unhook_all()
        except Exception:
            logger.exception("Failed to unhook keyboard on quit")
        try:
            self.overlay.post("quit")
        except Exception:
            logger.exception("Failed to request overlay quit")

    def _is_stream_stale(self, now: float | None = None) -> bool:
        """Return True when the input stream stopped delivering callbacks."""
        current = time.monotonic() if now is None else now
        stream = self.stream
        if stream is None:
            return True
        if not getattr(stream, "active", True):
            return True
        return current - self.last_callback_at > _STREAM_STALE_SECONDS

    def _ensure_stream_fresh(self, reason: str, force: bool = False) -> bool:
        """Reopen the input stream when callbacks stall or it goes inactive."""
        if self.stop_event.is_set():
            return False
        with self._stream_lock:
            now = time.monotonic()
            with self.buf_lock:
                recording = self.is_recording
                last_callback = self.last_callback_at
                stream = self.stream
            if recording:
                return True
            stale = (
                stream is None
                or not getattr(stream, "active", True)
                or now - last_callback > _STREAM_STALE_SECONDS
            )
            if not stale:
                return True
            if not force and now < self._next_stream_retry_at:
                return False
            if self._reopen_failures == 0:
                logger.warning(
                    "Audio stream unavailable or stale"
                    " (%.1fs without callbacks, reason=%s); reopening",
                    max(0.0, now - last_callback),
                    reason,
                )
            try:
                self._close_stream()
                self._reopen_stream()
            except Exception as exc:
                self._reopen_failures += 1
                delay = _STREAM_RETRY_DELAYS[
                    min(self._reopen_failures - 1, len(_STREAM_RETRY_DELAYS) - 1)
                ]
                self._next_stream_retry_at = time.monotonic() + delay
                if self._should_log_reopen_failure(now):
                    logger.warning(
                        "Failed to reopen audio stream"
                        " (attempt %d, retry in %.0fs): %s",
                        self._reopen_failures,
                        delay,
                        exc,
                    )
                logger.debug("Audio stream reopen traceback", exc_info=True)
                return False
            self._reopen_failures = 0
            self._next_stream_retry_at = 0.0
            self._last_reopen_log_at = 0.0
            logger.info(
                "Audio stream reopened (%s, device=%s)",
                reason,
                self._last_input_device_name or "unknown",
            )
            return True

    def _should_log_reopen_failure(self, now: float) -> bool:
        """Throttle repeated reopen failure warnings."""
        if self._reopen_failures <= 2:
            self._last_reopen_log_at = now
            return True
        if now - self._last_reopen_log_at >= _STREAM_FAILURE_LOG_INTERVAL_SECONDS:
            self._last_reopen_log_at = now
            return True
        return False

    def _reopen_stream(self) -> None:
        """Refresh audio devices and try available inputs until one opens."""
        import sounddevice as sd

        self._refresh_audio_devices(sd)
        candidates = self._input_device_candidates(sd)
        last_error: Exception | None = None
        for device in candidates:
            try:
                self._open_stream_device(sd, device)
                return
            except Exception as exc:
                last_error = exc
                logger.debug(
                    "Input device %r failed to open: %s", device, exc, exc_info=True
                )
        raise RuntimeError(
            f"All {len(candidates)} input device(s) failed: {last_error}"
        )

    @staticmethod
    def _refresh_audio_devices(sd: Any) -> None:
        """Reinitialize PortAudio so its device list reflects endpoint changes."""
        terminate = getattr(sd, "_terminate", None)
        initialize = getattr(sd, "_initialize", None)
        if not callable(terminate) or not callable(initialize):
            return
        try:
            terminate()
        except Exception:
            logger.exception("Failed to terminate PortAudio for refresh")
        initialize()
        logger.debug("PortAudio device list refreshed")

    def _input_device_candidates(self, sd: Any) -> list[Any]:
        """Order input devices to try: configured, default, last-used, then rest."""
        configured = self.cfg["device"]
        if configured:
            return [configured]
        try:
            devices = sd.query_devices()
            inputs = [
                (index, info)
                for index, info in enumerate(devices)
                if int(info.get("max_input_channels", 0)) > 0
            ]
        except Exception:
            logger.debug("Failed to enumerate input devices", exc_info=True)
            return [None]
        if not inputs:
            return [None]
        candidates: list[Any] = []
        try:
            default = sd.default.device
            default_input = (
                int(default[0]) if isinstance(default, (list, tuple)) else int(default)
            )
            if any(index == default_input for index, _info in inputs):
                candidates.append(default_input)
        except Exception:
            logger.debug("Failed to read default input device", exc_info=True)
        last_name = self._last_input_device_name
        if last_name:
            for index, info in inputs:
                if str(info.get("name", "")) == last_name and index not in candidates:
                    candidates.append(index)
        for index, _info in inputs:
            if index not in candidates:
                candidates.append(index)
        return candidates or [None]

    def _close_stream(self) -> None:
        with self._stream_lock:
            with self.buf_lock:
                self.is_recording = False
                stream = self.stream
                self.stream = None
            if stream is None:
                return
            import sounddevice as sd

            try:
                stream.stop()
            except (sd.PortAudioError, OSError):
                logger.exception("Failed to stop audio stream")
            try:
                stream.close()
            except (sd.PortAudioError, OSError):
                logger.exception("Failed to close audio stream")

    def _open_stream(self) -> None:
        """Open or reopen the persistent audio stream."""
        import sounddevice as sd

        self._open_stream_device(sd, self.cfg["device"])

    def _open_stream_device(self, sd: Any, device: Any) -> None:
        """Open and start an input stream for a specific device."""
        with self._stream_lock:
            t0 = time.perf_counter()
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                device=device,
                blocksize=0,
                callback=self._audio_callback,
            )
            if _preload_started and not _preload_done.wait(timeout=10.0):
                logger.warning("Preload wait timed out; continuing startup")
            self.last_callback_at = time.monotonic()
            try:
                stream.start()
            except Exception:
                try:
                    stream.close()
                except Exception:
                    logger.exception("Failed to close audio stream after start error")
                raise
            self.stream = stream
            self._last_input_device_name = self._input_device_name(sd, stream)
            logger.info(
                "Persistent audio stream ready in %.0f ms",
                (time.perf_counter() - t0) * 1000,
            )
            logger.info("Audio input device: %s", self._last_input_device_name)

    @staticmethod
    def _input_device_name(sd: Any, stream: Any) -> str:
        """Describe the stream input device for diagnostics."""
        index = getattr(stream, "device", None)
        if index is None:
            return "default"
        try:
            info = sd.query_devices(index, "input")
            return str(info.get("name", f"device {index}"))
        except Exception:
            logger.debug("Failed to query input device %s", index, exc_info=True)
            return f"device {index}"

    def _start_stream_monitor(self) -> None:
        """Start the daemon that reopens a stalled input stream."""
        if self._stream_monitor_started:
            return
        self._stream_monitor_started = True
        threading.Thread(
            target=self._stream_monitor_loop,
            name="audio-stream-monitor",
            daemon=True,
        ).start()

    def _stream_monitor_loop(self) -> None:
        while not self.stop_event.wait(_STREAM_MONITOR_INTERVAL_SECONDS):
            try:
                self._ensure_stream_fresh("monitor")
            except Exception:
                logger.exception("Audio stream monitor failed")

    def run(self) -> None:
        hotkey = str(self.cfg["hotkey"])
        quit_hotkey = str(self.cfg["quit_hotkey"])
        try:
            t_run = time.perf_counter()
            self._open_stream()
            t_audio_ready = time.perf_counter()
            self._start_stream_monitor()
            try:
                _resolve_hotkey_scans()
            except Exception:
                logger.exception("Hotkey scan resolution failed; using defaults")
            self.overlay.start()
            self._overlay_started = True
            self._start_hotkey_worker()
            keyboard.on_press_key(
                hotkey, lambda _: self._on_hotkey_press_event(), suppress=True
            )
            self._hooks_installed = True
            keyboard.on_release_key(
                hotkey,
                lambda _: self._on_hotkey_release_event(),
                suppress=True,
            )
            keyboard.hook(self._on_global_key_event, suppress=True)
            self._ensure_local_service_async()
            t_ready = time.perf_counter()
            logger.info(
                "Ready (persistent stream, ASR=%s)."
                " Hold %s dictation, %s quit, %s reset."
                " Startup %.2fs (open %.2fs, hooks %.2fs).",
                self.cfg["backend"],
                hotkey.upper(),
                quit_hotkey.upper(),
                _RESET_HOTKEY.upper(),
                t_ready - _PROCESS_T0,
                t_audio_ready - t_run,
                t_ready - t_audio_ready,
            )
            while not self.stop_event.is_set():
                try:
                    item = self.work_q.get(timeout=0.25)
                except queue.Empty:
                    self._check_auto_stop()
                    self._reconcile_hotkey_state()
                    if (
                        self._overlay_started
                        and self.overlay.failed
                        and not self._overlay_failure_logged
                    ):
                        self._overlay_failure_logged = True
                        logger.error("Overlay failed; running without visual overlay")
                    continue
                if self.stop_event.is_set():
                    break
                seq, chunks, truncated = item
                if self._is_cancelled_seq(seq):
                    continue
                self._process(seq, chunks, truncated)
        finally:
            self.stop_event.set()
            if self._hooks_installed:
                try:
                    keyboard.unhook_all()
                except Exception:
                    logger.exception("Failed to unhook keyboard on exit")
            self._close_stream()
            if self.session is not None:
                try:
                    self.session.close()
                except Exception:
                    logger.exception("Failed to close HTTP session")
            try:
                self.overlay.post("quit")
            except Exception:
                logger.exception("Failed to request overlay quit")
            if self._overlay_started:
                try:
                    self.overlay.thread.join(timeout=2.0)
                except Exception:
                    logger.exception("Failed to join overlay thread")


def self_test(cfg: AppConfig) -> int:
    """Connectivity check with a short synthetic waveform (no microphone used)."""
    import numpy as np
    import requests

    if cfg["backend"] == "local":
        if cfg["local_autostart"]:
            ready = _ensure_local_service(cfg, wait=True)
        else:
            ready = _local_asr_ready(cfg) and _warmup_local_asr(cfg)
        if not ready:
            logger.error("Self-test failed: local ASR service not ready")
            return 1
        cfg = cast(AppConfig, {**cfg, "fallback_to_cloud": False})
    sr = cfg["sample_rate"]
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    tone = (0.02 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16).reshape(-1, 1)
    wav_bytes = build_wav_bytes(tone, sr)
    session = requests.Session()
    try:
        text = transcribe_wav(wav_bytes, cfg, session)
        logger.info(
            "Self-test HTTP 200 OK (backend=%s, chars=%d)", cfg["backend"], len(text)
        )
        return 0
    except (
        requests.RequestException,
        RuntimeError,
        ValueError,
        OSError,
        wave.Error,
    ) as exc:
        logger.error("Self-test failed: %s", exc)
        return 1
    finally:
        session.close()


def acquire_single_instance(
    mutex_name: str = "Local\\VoiceInputDictationMutex",
) -> bool:
    """Ensure only one dictation instance runs using a named mutex."""
    global _mutex_handle
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CreateMutexW.restype = MutexHandle
    kernel32.CloseHandle.argtypes = [MutexHandle]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.CreateMutexW(None, False, mutex_name)
    if not handle:
        logger.error("CreateMutexW failed (winerr=%d)", ctypes.get_last_error())
        _mutex_handle = None
        return False
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        kernel32.CloseHandle(handle)
        _mutex_handle = None
        return False
    _mutex_handle = int(handle)
    return True


def list_devices() -> None:
    import sounddevice as sd

    logger.info("Devices:\n%s", sd.query_devices())
    logger.info("Default input device index: %s", sd.default.device[0])


def main() -> None:
    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook
    setup_logger()
    parser = argparse.ArgumentParser(
        description="Push-to-talk dictation via local Qwen3-ASR or cloud ASR"
    )
    parser.add_argument(
        "--self-test", action="store_true", help="Test API connectivity"
    )
    parser.add_argument(
        "--list-devices", action="store_true", help="List audio devices"
    )
    parser.add_argument(
        "--language", default=None, help="Override language: zh/en/auto"
    )
    parser.add_argument("--hotkey", default=None, help="Override push-to-talk hotkey")
    parser.add_argument("--no-paste", action="store_true", help="Do not type result")
    parser.add_argument(
        "--mutex-name", default=None, help="Override single-instance mutex"
    )
    args = parser.parse_args()

    cfg = load_config()
    if args.language:
        cfg["language"] = cast(Any, args.language)
    if args.hotkey:
        cfg["hotkey"] = cast(Any, args.hotkey)
    cfg = validate_config(cfg)

    if args.list_devices:
        list_devices()
        return
    if args.self_test:
        raise SystemExit(self_test(cfg))
    mutex = args.mutex_name or "Local\\VoiceInputDictationMutex"
    if not acquire_single_instance(mutex):
        logger.info("Another instance is already running; exiting.")
        return
    _start_preload()
    exit_code = 0
    try:
        DictationApp(cfg, paste=not args.no_paste).run()
    except BaseException:
        logger.exception("Fatal error in dictation runner")
        exit_code = 1
    finally:
        try:
            logging.shutdown()
        finally:
            os._exit(exit_code)


if __name__ == "__main__":
    main()
