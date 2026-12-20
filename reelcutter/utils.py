"""Shared helpers: logging, atomic JSON, naming, FFmpeg wrappers, GPU detection, preflight.

Everything here is stage-agnostic and safe to import from any module.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from rich import box
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

#: Console for normal program output (tables, previews, prompts).
console = Console()
#: Console for logs and errors (stderr, so stdout stays pipe-friendly).
err_console = Console(stderr=True)

LOGGER_NAME = "reelcutter"


# --------------------------------------------------------------------------- #
# Errors & logging
# --------------------------------------------------------------------------- #
class StageError(RuntimeError):
    """A failure in a named pipeline stage, with instructions on how to resume.

    Attributes:
        stage: Name of the stage that failed (e.g. ``"download"``, ``"transcribe"``).
        message: Human readable description of what went wrong.
        hint: Optional "how to fix / how to resume" text.
    """

    def __init__(self, stage: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.hint = hint


def get_logger() -> logging.Logger:
    """Return the shared ReelCutter logger."""
    return logging.getLogger(LOGGER_NAME)


def setup_logging(verbose: bool = False) -> logging.Logger:
    """Configure rich logging to stderr. Safe to call more than once."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = RichHandler(
        console=err_console,
        show_time=True,
        show_path=False,
        markup=False,
        rich_tracebacks=True,
        log_time_format="%H:%M:%S",
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    level = logging.DEBUG if verbose else logging.WARNING
    for noisy in (
        "httpx",
        "httpcore",
        "urllib3",
        "faster_whisper",
        "filelock",
        "huggingface_hub",
        "requests",
        "yt_dlp",
        "PIL",
    ):
        logging.getLogger(noisy).setLevel(level)
    return logger


def free_memory() -> None:
    """Ask Python to release unreferenced objects (called after GPU-heavy stages)."""
    gc.collect()


# --------------------------------------------------------------------------- #
# Small formatting helpers
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fmt_time(seconds: float | int | None, decimals: int = 0) -> str:
    """Format a number of seconds as ``MM:SS`` or ``H:MM:SS``.

    Args:
        seconds: Seconds to format. ``None`` or negative values become ``"--:--"``.
        decimals: Decimal places for the seconds part (used for fractional seconds).
    """
    if seconds is None or seconds < 0:
        return "--:--"
    seconds = float(seconds)
    whole = int(seconds)
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if decimals:
        frac = seconds - whole
        sec_str = f"{secs + frac:0{3 + decimals}.{decimals}f}"
    else:
        sec_str = f"{secs:02d}"
    if hours:
        return f"{hours}:{minutes:02d}:{sec_str}"
    return f"{minutes:02d}:{sec_str}"


def fmt_bytes(num: float | int | None) -> str:
    """Format a byte count as a compact human readable string (e.g. ``12.3 MB``)."""
    if not num:
        return "0 B"
    value = float(num)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"


def tail(text: str | None, lines: int = 15) -> str:
    """Return the last ``lines`` lines of a (possibly long) text block."""
    if not text:
        return ""
    parts = [line for line in text.strip().splitlines() if line.strip()]
    return "\n".join(parts[-lines:])


# --------------------------------------------------------------------------- #
# JSON persistence (atomic, resumable)
# --------------------------------------------------------------------------- #
def write_json(path: Path, data: Any) -> None:
    """Write JSON atomically: a crash can never leave a half-written file behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------- #
# Windows-safe names
# --------------------------------------------------------------------------- #
_ILLEGAL_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def sanitize_filename(name: str, max_length: int = 80, fallback: str = "untitled") -> str:
    """Turn arbitrary text into a file-name fragment that is legal on Windows.

    Removes characters that are illegal on Windows (``<>:"/\\|?*`` and control
    characters), collapses whitespace, strips trailing dots/spaces, avoids
    reserved device names (``CON``, ``NUL``, ...) and truncates on a word
    boundary. Non-Latin text (e.g. Arabic) is preserved.

    Args:
        name: Raw text (e.g. a video title or clip title).
        max_length: Maximum length of the returned fragment.
        fallback: Value returned when nothing usable is left.
    """
    cleaned = _ILLEGAL_CHARS.sub(" ", name or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if not cleaned:
        return fallback
    stem = cleaned.split(".")[0].strip().upper()
    if cleaned.upper() in _WINDOWS_RESERVED or stem in _WINDOWS_RESERVED:
        cleaned = f"{cleaned}_"
    if len(cleaned) > max_length:
        cut = cleaned[:max_length].rstrip()
        if " " in cut[max_length // 2:]:
            cut = cut[: cut.rfind(" ")]
        cleaned = cut.strip(" .") or fallback
    return cleaned


# --------------------------------------------------------------------------- #
# Subprocess / FFmpeg helpers
# --------------------------------------------------------------------------- #
def file_signature(path: Path) -> dict[str, Any]:
    """Identity of a file for cache validation: resolved path, size and mtime."""
    stat = Path(path).stat()
    return {
        "path": str(Path(path).resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def ffmpeg_exe() -> str:
    """Return the FFmpeg executable path (from PATH) or ``"ffmpeg"``."""
    return shutil.which("ffmpeg") or "ffmpeg"


def ffprobe_exe() -> str:
    """Return the ffprobe executable path (from PATH) or ``"ffprobe"``."""
    return shutil.which("ffprobe") or "ffprobe"


def run_ffmpeg(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout: float | None = None,
    stage: str = "ffmpeg",
    loglevel: str = "error",
) -> subprocess.CompletedProcess[str]:
    """Run FFmpeg with an argument list (never ``shell=True``).

    Args:
        args: FFmpeg arguments (without the executable and global flags).
        cwd: Working directory for the process. Useful on Windows to avoid the
            ``ass``/``subtitles`` filter path-escaping problem.
        timeout: Optional timeout in seconds.
        stage: Stage name used in error messages.
        loglevel: FFmpeg ``-loglevel`` value.

    Raises:
        StageError: If FFmpeg is missing or exits with a non-zero status. The
            message includes the tail of FFmpeg's stderr.
    """
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-loglevel", loglevel, "-y", *[str(a) for a in args]]
    get_logger().debug("FFmpeg command: %s", subprocess.list2cmdline(cmd))
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise StageError(
            stage,
            "FFmpeg was not found on PATH.",
            hint="Install it with: winget install -e --id Gyan.FFmpeg  (then open a new terminal).",
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise StageError(stage, f"FFmpeg timed out after {timeout} seconds.", hint="Try again, or check the input file.") from exc
    if proc.returncode != 0:
        detail = tail(proc.stderr) or tail(proc.stdout) or "(no output)"
        raise StageError(
            stage,
            f"FFmpeg failed with exit code {proc.returncode}:\n{detail}",
            hint="Re-run with --verbose to see the full FFmpeg command line.",
        )
    return proc


def run_ffprobe(args: Sequence[str], *, stage: str = "probe") -> str:
    """Run ffprobe with an argument list and return its stdout."""
    cmd = [ffprobe_exe(), "-hide_banner", *[str(a) for a in args]]
    get_logger().debug("ffprobe command: %s", subprocess.list2cmdline(cmd))
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except FileNotFoundError as exc:
        raise StageError(
            stage,
            "ffprobe was not found on PATH.",
            hint="Install FFmpeg (it ships ffprobe): winget install -e --id Gyan.FFmpeg",
        ) from exc
    if proc.returncode != 0:
        detail = tail(proc.stderr) or "(no output)"
        raise StageError(stage, f"ffprobe failed with exit code {proc.returncode}:\n{detail}")
    return proc.stdout


def _parse_rate(value: str | None) -> float | None:
    """Parse an ffprobe rational frame rate such as ``"30000/1001"``."""
    if not value or value in ("0/0", "N/A"):
        return None
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            den_f = float(den)
            return round(float(num) / den_f, 3) if den_f else None
        return float(value)
    except (ValueError, ZeroDivisionError):
        return None


def ffprobe_info(path: Path, *, stage: str = "probe") -> dict[str, Any]:
    """Return basic media information for a video/audio file using ffprobe.

    Returns a dict with ``duration``, ``width``, ``height``, ``fps``,
    ``has_video``, ``has_audio``, ``video_codec``, ``audio_codec`` and
    ``size_bytes``. Raises :class:`StageError` if ffprobe fails.
    """
    raw = run_ffprobe(
        ["-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        stage=stage,
    )
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise StageError(stage, f"Could not parse ffprobe output for {path}: {exc}") from exc
    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration_raw = fmt.get("duration")
    try:
        duration = float(duration_raw) if duration_raw not in (None, "N/A") else None
    except (TypeError, ValueError):
        duration = None
    try:
        size_bytes = int(fmt.get("size") or 0)
    except (TypeError, ValueError):
        size_bytes = 0
    return {
        "duration": duration,
        "width": int(video.get("width")) if video and video.get("width") else None,
        "height": int(video.get("height")) if video and video.get("height") else None,
        "fps": _parse_rate(video.get("avg_frame_rate") or video.get("r_frame_rate")) if video else None,
        "has_video": video is not None,
        "has_audio": audio is not None,
        "video_codec": video.get("codec_name") if video else None,
        "audio_codec": audio.get("codec_name") if audio else None,
        "size_bytes": size_bytes,
    }


# --------------------------------------------------------------------------- #
# CUDA / GPU helpers
# --------------------------------------------------------------------------- #
def cuda_dll_dirs() -> list[Path]:
    """Return folders that hold CUDA 12 cuBLAS / cuDNN 9 DLLs, if present.

    Sources, in order:

    * pip wheels: ``pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`` puts the
      DLLs under ``site-packages/nvidia/<lib>/bin`` (not on PATH by default).
    * a local CUDA toolkit (``CUDA_PATH``) or cuDNN (``CUDNN_PATH``) that ships
      cuDNN 9 in its ``bin`` folder.

    On Windows, CTranslate2 (faster-whisper) needs these DLLs to find a GPU.
    """
    try:
        import site

        roots = list(site.getsitepackages())
        user_site = site.getusersitepackages()
        if user_site:
            roots.append(user_site)
    except Exception:  # pragma: no cover - extremely unusual environments
        roots = []
    dirs: list[Path] = []
    for root in roots:
        base = Path(root) / "nvidia"
        for sub in ("cublas", "cudnn"):
            candidate = base / sub / "bin"
            if candidate.is_dir() and candidate not in dirs:
                dirs.append(candidate)
    for env_name in ("CUDNN_PATH", "CUDA_PATH"):
        toolkit = os.environ.get(env_name)
        if not toolkit:
            continue
        for candidate in (Path(toolkit) / "bin", Path(toolkit)):
            if not candidate.is_dir() or candidate in dirs:
                continue
            if any(candidate.glob("cudnn_ops64_9.dll")):
                dirs.append(candidate)
    return dirs


_DLL_HANDLES: list[Any] = []


def prepare_cuda_dlls() -> list[Path]:
    """Make CUDA 12 DLL folders visible to the current process.

    Adds each folder with ``os.add_dll_directory`` (handles are kept alive for
    the lifetime of the process) and prepends it to ``PATH``. Call this
    *before* importing ``ctranslate2`` / ``faster_whisper``.

    Returns:
        The list of DLL folders that were registered.
    """
    dirs = cuda_dll_dirs()
    for folder in dirs:
        try:
            if hasattr(os, "add_dll_directory"):
                _DLL_HANDLES.append(os.add_dll_directory(str(folder)))
        except OSError:
            pass
        current = os.environ.get("PATH", "")
        if str(folder) not in current.split(os.pathsep):
            os.environ["PATH"] = str(folder) + os.pathsep + current
    return dirs


def find_dll(name: str, extra_dirs: Sequence[Path] | None = None) -> Path | None:
    """Search for a DLL in ``extra_dirs`` and on PATH."""
    for folder in list(extra_dirs or []) + cuda_dll_dirs():
        candidate = Path(folder) / name
        if candidate.is_file():
            return candidate
    found = shutil.which(name)
    return Path(found) if found else None


def gpu_probe() -> dict[str, Any]:
    """Collect CUDA diagnostics without loading any model.

    Returns a dict with ``nvidia_smi`` (first line or None),
    ``ctranslate2_devices`` (int or None), ``compute_types`` (list),
    ``dll_dirs``, ``missing_dlls`` and ``error``.
    """
    info: dict[str, Any] = {
        "nvidia_smi": None,
        "ctranslate2_devices": None,
        "compute_types": [],
        "dll_dirs": [],
        "missing_dlls": [],
        "error": None,
    }
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            proc = subprocess.run(
                [smi, "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info["nvidia_smi"] = proc.stdout.strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            pass

    dirs = prepare_cuda_dlls()
    info["dll_dirs"] = [str(d) for d in dirs]
    for dll in ("cublas64_12.dll", "cublasLt64_12.dll", "cudnn_ops64_9.dll"):
        if find_dll(dll) is None:
            info["missing_dlls"].append(dll)

    try:
        import ctranslate2

        info["ctranslate2_devices"] = int(ctranslate2.get_cuda_device_count())
        try:
            info["compute_types"] = sorted(ctranslate2.get_supported_compute_types("cuda"))
        except Exception as exc:  # noqa: BLE001 - report any backend error as text
            info["error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - ctranslate2 may be missing or broken
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


# --------------------------------------------------------------------------- #
# Preflight checks
# --------------------------------------------------------------------------- #
@dataclass
class CheckResult:
    """Result of a single preflight check."""

    name: str
    status: str  # "ok" | "warn" | "fail"
    detail: str
    fix: str = ""


def check_ffmpeg() -> CheckResult:
    """Check that ``ffmpeg`` and ``ffprobe`` are on PATH."""
    fix = "Install FFmpeg with:  winget install -e --id Gyan.FFmpeg   then open a NEW terminal."
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg:
        return CheckResult("FFmpeg", "fail", "ffmpeg was not found on PATH.", fix)
    if not ffprobe:
        return CheckResult("FFmpeg", "fail", f"ffprobe was not found on PATH (ffmpeg is at {ffmpeg}).", fix)
    version = "unknown"
    try:
        proc = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, timeout=15)
        first = (proc.stdout or "").strip().splitlines()
        if first:
            version = first[0].split(" Copyright")[0].replace("ffmpeg version ", "").strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return CheckResult("FFmpeg", "ok", f"{version} ({ffmpeg})")


def model_installed(wanted: str, available: Sequence[str]) -> bool:
    """Return True if ``wanted`` matches an installed Ollama model name.

    Ollama lists models with tags (e.g. ``gemma4:e2b-it-q4_K_M``); a bare name
    such as ``gemma4`` is treated as ``gemma4:latest``.
    """
    wanted_norm = wanted if ":" in wanted else f"{wanted}:latest"
    for name in available:
        name_norm = name if ":" in name else f"{name}:latest"
        if name_norm == wanted_norm:
            return True
    return False


#: Backwards-compatible private alias (used by older tests/callers).
_model_installed = model_installed


def _ollama_session() -> Any:
    import requests

    session = requests.Session()
    session.trust_env = False
    return session


def check_ollama(url: str, model: str) -> CheckResult:
    """Check that Ollama is reachable and ``model`` is pulled."""
    import requests

    base = (url or "http://localhost:11434").rstrip("/")
    try:
        response = _ollama_session().get(f"{base}/api/tags", timeout=3)
    except requests.RequestException as exc:
        return CheckResult(
            "Ollama",
            "fail",
            f"Cannot reach Ollama at {base} ({type(exc).__name__}).",
            "Start Ollama (run `ollama serve`, or open the Ollama app) and check scoring.ollama_url in config.yaml.",
        )
    if response.status_code != 200:
        return CheckResult(
            "Ollama",
            "fail",
            f"Ollama at {base} answered HTTP {response.status_code}.",
            "Restart Ollama (`ollama serve`) and check scoring.ollama_url in config.yaml.",
        )
    try:
        models = [str(m.get("name", "")) for m in response.json().get("models", [])]
    except ValueError:
        return CheckResult("Ollama", "fail", f"Ollama at {base} returned invalid JSON.", "Update Ollama (>= 0.1.30).")
    if not model_installed(model, models):
        listing = ", ".join(models) if models else "(none)"
        return CheckResult(
            "Ollama model",
            "fail",
            f"Model '{model}' is not installed at {base}. Installed: {listing}.",
            f"Pull it with:  ollama pull {model}   (or pass --llm-model with an installed model).",
        )
    return CheckResult("Ollama", "ok", f"{base}, model '{model}' available ({len(models)} model(s) installed)")


def check_cuda() -> CheckResult:
    """Check CUDA availability for faster-whisper (CTranslate2)."""
    info = gpu_probe()
    gpu_line = info["nvidia_smi"] or ""
    devices = info["ctranslate2_devices"]
    if devices is None or devices < 1:
        reason = f" ({info['error']})" if info["error"] else ""
        return CheckResult(
            "CUDA (faster-whisper)",
            "warn",
            f"No usable CUDA device for CTranslate2{reason}. Transcription will run on CPU (int8).",
            "Install/repair the NVIDIA driver. For GPU wheels: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12",
        )
    details = [f"{devices} CUDA device(s)" + (f": {gpu_line}" if gpu_line else "")]
    if "int8_float16" in info["compute_types"]:
        details.append("int8_float16 supported")
    if info["missing_dlls"]:
        missing = ", ".join(info["missing_dlls"])
        return CheckResult(
            "CUDA (faster-whisper)",
            "warn",
            "; ".join(details) + f". Missing CUDA 12 DLLs: {missing}. GPU transcription will fall back to CPU (int8).",
            "Run: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12  (or install CUDA 12 + cuDNN 9), then reopen the terminal.",
        )
    details.append("cuBLAS 12 + cuDNN 9 found")
    return CheckResult("CUDA (faster-whisper)", "ok", "; ".join(details))


def check_nvenc() -> CheckResult:
    """Check that FFmpeg can encode H.264 with NVIDIA NVENC (``h264_nvenc``).

    Informational only (warning, never a failure): the render stage falls back
    to ``libx264`` when NVENC is unavailable.
    """
    exe = shutil.which("ffmpeg")
    if not exe:
        return CheckResult(
            "NVENC (h264_nvenc)",
            "warn",
            "FFmpeg is missing, so NVENC cannot be checked. Rendering will use libx264.",
            "Install FFmpeg first (see the FFmpeg row).",
        )
    cmd = [
        exe, "-hide_banner", "-nostdin", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=black:s=256x144:d=0.2",
        "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "23", "-b:v", "0",
        "-pix_fmt", "yuv420p", "-f", "null", "-",
    ]
    fix = "Update the NVIDIA driver and test `ffmpeg -hide_banner -encoders | findstr nvenc`, or set render.encoder: libx264 in config.yaml."
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return CheckResult(
            "NVENC (h264_nvenc)",
            "warn",
            f"NVENC test failed ({type(exc).__name__}). Rendering will fall back to libx264.",
            fix,
        )
    if proc.returncode != 0:
        detail = tail(proc.stderr) or "(no output)"
        return CheckResult(
            "NVENC (h264_nvenc)",
            "warn",
            f"h264_nvenc is not usable ({detail.splitlines()[-1][:160]}). Rendering will fall back to libx264.",
            fix,
        )
    return CheckResult("NVENC (h264_nvenc)", "ok", "h264_nvenc works (hardware H.264 encoder available)")


def run_preflight(
    cfg: Any,
    *,
    need_ffmpeg: bool = True,
    need_ollama: bool = True,
    need_cuda: bool = True,
    need_nvenc: bool = False,
    llm_model: str | None = None,
    print_table: bool = True,
) -> bool:
    """Run startup checks and print a summary table with fix hints.

    Args:
        cfg: Loaded :class:`reelcutter.config.Config`.
        need_ffmpeg: Require FFmpeg/ffprobe (hard failure if missing).
        need_ollama: Require Ollama and the scoring model (hard failure if missing).
        need_cuda: Show the CUDA check (warning only: CPU fallback exists).
        need_nvenc: Show the NVENC check (warning only: libx264 fallback exists).
        llm_model: Override the model name to check (default: ``scoring.llm_model``).
        print_table: Print the rich table (disable in tests).

    Returns:
        ``True`` if no check failed. Warnings (e.g. no CUDA) do not fail.
    """
    results: list[CheckResult] = []
    if need_ffmpeg:
        results.append(check_ffmpeg())
    if need_ollama:
        model = llm_model or str(cfg.get("scoring.llm_model", "gemma4:e2b-it-q4_K_M"))
        results.append(check_ollama(str(cfg.get("scoring.ollama_url", "http://localhost:11434")), model))
    if need_cuda:
        results.append(check_cuda())
    if need_nvenc:
        results.append(check_nvenc())

    if print_table:
        table = Table(title="ReelCutter preflight", box=box.SIMPLE_HEAVY, show_lines=False, expand=False)
        table.add_column("Check", style="bold", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("Details", overflow="fold")
        styles = {"ok": "green", "warn": "yellow", "fail": "red"}
        labels = {"ok": "OK", "warn": "WARN", "fail": "FAIL"}
        for res in results:
            detail = res.detail
            if res.fix:
                detail = f"{detail}\n[italic]Fix: {res.fix}[/italic]"
            table.add_row(res.name, f"[{styles[res.status]}]{labels[res.status]}[/]", detail)
        console.print(table)
    return all(res.status != "fail" for res in results)


def tail_text(text: str | None, lines: int = 15) -> str:
    """Alias kept for readability in other modules."""
    return tail(text, lines)
