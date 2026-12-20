"""ReelCutter command line interface.

Examples::

    python main.py run "https://www.youtube.com/watch?v=..." 
    python main.py run "D:\\videos\\lecture.mp4" --no-review --max-clips 5
    python main.py preflight
    python main.py download "<url_or_file>" [--force]
    python main.py transcribe <video_id_or_url_or_file> [--force] [--language ar]
    python main.py score <video_id_or_url_or_file> [--force] [--no-review] [--llm-model qwen3.5:latest]
    python main.py cut <video_id_or_url_or_file> [--force]
    python main.py reframe <video_id_or_url_or_file> [--force] [--reframe-mode auto|face_crop|center_crop|blur_bg]
    python main.py render <video_id_or_url_or_file> [--force] [--encoder auto|nvenc|libx264]
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, NoReturn, Optional

# Make stdout/stderr UTF-8 safe for non-Latin transcripts (e.g. Arabic) on
# Windows consoles and redirected output.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError, OSError):
        pass

import logging  # noqa: E402

import typer  # noqa: E402
from rich import box  # noqa: E402
from rich.markup import escape  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.table import Table  # noqa: E402

from reelcutter import __version__  # noqa: E402
from reelcutter import cut as cut_stage  # noqa: E402
from reelcutter import download as download_stage  # noqa: E402
from reelcutter import reframe as reframe_stage  # noqa: E402
from reelcutter import render as render_stage  # noqa: E402
from reelcutter import review as review_stage  # noqa: E402
from reelcutter import score as score_stage  # noqa: E402
from reelcutter import transcribe as transcribe_stage  # noqa: E402
from reelcutter.config import Config, load_config  # noqa: E402
from reelcutter.utils import (  # noqa: E402
    StageError,
    console,
    err_console,
    fmt_bytes,
    fmt_time,
    run_preflight,
    setup_logging,
)

REFRAME_MODES = ("auto", "face_crop", "center_crop", "blur_bg")

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
    help="ReelCutter: turn long YouTube videos (or local files) into captioned vertical reels, locally and for free.",
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _fail(exc: StageError, resume: str | None = None) -> NoReturn:
    """Print a stage error panel and exit with status 1."""
    body = f"[bold red]Stage '{escape(exc.stage)}' failed[/]\n\n{escape(exc.message)}"
    if exc.hint:
        body += f"\n\n[bold]How to fix it[/]\n{escape(exc.hint)}"
    if resume:
        body += f"\n\n[bold]How to resume[/]\n{escape(resume)}"
    err_console.print(Panel(body, border_style="red", title="ReelCutter", title_align="left"))
    raise typer.Exit(1)


@contextmanager
def _guard(verbose: bool, logger: logging.Logger) -> Iterator[None]:
    """Convert stage errors, Ctrl+C and unexpected exceptions into clean exits."""
    try:
        yield
    except StageError as exc:
        _fail(exc)
    except KeyboardInterrupt:
        err_console.print(
            "[yellow]Interrupted.[/] Finished stages are cached on disk - re-run the same command to resume."
        )
        raise typer.Exit(130)
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 - last-resort message instead of a traceback
        if verbose:
            logger.exception("Unexpected error")
        _fail(
            StageError(
                "unexpected",
                f"{type(exc).__name__}: {exc}",
                hint="Re-run with --verbose for the full traceback. Finished stages are cached, so a re-run resumes where it stopped.",
            )
        )


def _validate_reframe_mode(value: str | None) -> str | None:
    """Validate the --reframe-mode option (returns None when not given)."""
    if value is None:
        return None
    mode = value.strip().lower()
    if mode not in REFRAME_MODES:
        raise StageError(
            "config",
            f"Invalid --reframe-mode '{value}'. Valid values: {', '.join(REFRAME_MODES)}.",
            hint="Pick one of: auto, face_crop, center_crop, blur_bg.",
        )
    return mode


def _print_download_summary(dl: download_stage.DownloadResult) -> None:
    """Print a compact summary of the download stage."""
    info = dl.info
    lines = [
        f"[bold]{escape(str(info.get('title') or dl.video_id))}[/]  [dim](id: {escape(dl.video_id)})[/]",
        f"Video:   {info.get('width') or '?'}x{info.get('height') or '?'}, {fmt_time(info.get('duration'))}, {fmt_bytes(info.get('size_bytes'))}",
        f"File:    {dl.video_path}",
        f"Cache:   {dl.work_dir}" + ("  [dim](cached)[/]" if dl.cached else ""),
    ]
    if dl.heatmap:
        lines.append(f"Heatmap: {len(dl.heatmap)} points -> heatmap.json")
    else:
        lines.append("Heatmap: none available (heatmap.json = null), heatmap signal will be skipped")
    console.print(Panel("\n".join(lines), title="Download", title_align="left", border_style="cyan", box=box.ROUNDED))


def _fmt_weight_map(value: Any) -> str:
    """Format a ``{name: weight}`` mapping as ``name 0.50, ...``."""
    if not isinstance(value, dict) or not value:
        return "?"
    parts = []
    for name, weight in value.items():
        try:
            parts.append(f"{name} {float(weight):.2f}")
        except (TypeError, ValueError):
            parts.append(f"{name} ?")
    return ", ".join(parts)


def _print_score_summary(result: score_stage.ScoreResult) -> None:
    """Print a compact summary of the scoring stage."""
    data = result.data
    stats = data.get("stats") or {}
    settings = data.get("settings") or {}
    segments = settings.get("segments") or {}
    failed = stats.get("llm_failed") or []
    lines = [
        f"[bold]{escape(str(data.get('title') or data.get('video_id')))}[/]  [dim](id: {escape(str(data.get('video_id')))})[/]",
        f"Model:      {escape(str(settings.get('llm_model')))}  [dim](temperature {settings.get('llm_temperature')})[/]",
        (
            f"Candidates: {stats.get('candidate_count', 0)} built "
            f"({stats.get('word_count', '?')} words -> {stats.get('sentence_count', '?')} sentences, "
            f"windows {segments.get('min_len', '?')}-{segments.get('max_len', '?')} s) -> "
            f"{stats.get('llm_candidates', 0)} sent to LLM"
        ),
        (
            f"LLM:        {stats.get('llm_scored', 0)} scored "
            f"({stats.get('llm_reused', 0)} reused, {stats.get('llm_requests', 0)} request(s), {len(failed)} failed)"
        ),
        (
            f"Signals:    heatmap {'yes' if stats.get('heatmap_available') else 'no'}, "
            f"audio {'yes' if stats.get('audio_available') else 'no'}  "
            f"[dim](weights: {escape(_fmt_weight_map(settings.get('weights')))})[/]"
        ),
        (
            f"Selection:  {stats.get('above_min_score', 0)} above {settings.get('min_score')} -> "
            f"[bold]{stats.get('selected_count', 0)} selected[/] "
            f"[dim](max {settings.get('max_clips')}, min gap {settings.get('min_gap_seconds')} s)[/]"
        ),
        f"Output:     {result.path}" + ("  [dim](cached)[/]" if result.cached else ""),
    ]
    console.print(Panel("\n".join(lines), title="Score", title_align="left", border_style="cyan", box=box.ROUNDED))


def _print_review_summary(result: review_stage.ReviewResult) -> None:
    """Print a compact summary of the review stage."""
    stats = result.data.get("stats") or {}
    if result.data.get("source") == "auto":
        state = "review skipped, all approved automatically"
    else:
        state = f"{stats.get('dropped', 0)} dropped, {stats.get('trimmed', 0)} trimmed"
    console.print(
        f"[bold]Approved:[/] {stats.get('approved', 0)} of {stats.get('selected', 0)} selected clip(s)  "
        f"[dim]({state})[/] -> {result.path}"
    )


def _score_and_review(
    dl: download_stage.DownloadResult,
    cfg: Config,
    *,
    force: bool,
    logger: logging.Logger,
    resume_run: str,
    numbered: bool = False,
    input_fn: Any = None,
) -> review_stage.ReviewResult:
    """Run stage 3 (candidate windows) + stage 4 (score & select) and stage 5 (review)."""
    console.rule("[bold]Stage 3/9 - Candidate windows[/]" if numbered else "[bold]Score[/]")

    def _on_phase(phase: str) -> None:
        if numbered and phase == "scoring":
            console.rule("[bold]Stage 4/9 - Score & select[/]")

    try:
        scored = score_stage.score(dl.work_dir, cfg, force=force, logger=logger, on_phase=_on_phase)
    except StageError as exc:
        _fail(exc, resume=resume_run)
    _print_score_summary(scored)

    console.rule("[bold]Stage 5/9 - Review[/]" if numbered else "[bold]Review[/]")
    review_enabled = bool(cfg.get("review.enabled", True))
    try:
        result = review_stage.review(
            dl.work_dir,
            scored.data,
            enabled=review_enabled,
            input_fn=input_fn,
            logger=logger,
        )
    except StageError as exc:
        _fail(exc, resume=resume_run)
    _print_review_summary(result)
    return result


def _print_cut_summary(result: cut_stage.CutResult) -> None:
    """Print a compact summary of the cut stage."""
    data = result.data
    settings = data.get("settings") or {}
    stats = data.get("stats") or {}
    lines = [
        f"[bold]{escape(str(data.get('title') or data.get('video_id')))}[/]  [dim](id: {escape(str(data.get('video_id')))})[/]",
        (
            f"Clips:    {stats.get('approved', 0)} approved -> {stats.get('cut', 0)} cut, "
            f"{stats.get('reused', 0)} reused  [dim](padding {settings.get('pad_start')} s / {settings.get('pad_end')} s, "
            f"x264 {escape(str(settings.get('preset')))} crf {settings.get('crf')})[/]"
        ),
    ]
    for clip in data.get("clips") or []:
        lines.append(
            f"  {clip.get('index')}. {fmt_time(clip.get('cut_start'), 1)}-{fmt_time(clip.get('cut_end'), 1)} "
            f"({float(clip.get('cut_duration') or 0):.1f} s, {fmt_bytes(clip.get('size_bytes'))})  "
            f"[dim]{escape(str(clip.get('path')))}[/]"
        )
    if stats.get("removed_stale"):
        lines.append(f"Removed:  {stats.get('removed_stale')} stale cut file(s) from an older run")
    lines.append(f"Output:   {result.path}" + ("  [dim](cached)[/]" if result.cached else ""))
    console.print(Panel("\n".join(lines), title="Cut", title_align="left", border_style="cyan", box=box.ROUNDED))


def _print_reframe_summary(result: reframe_stage.ReframeResult) -> None:
    """Print a compact summary of the reframe stage."""
    data = result.data
    settings = data.get("settings") or {}
    stats = data.get("stats") or {}
    mode = str(settings.get("mode") or "?")
    detector = str(stats.get("detector") or "none")
    if detector == "yunet":
        detector_desc = "YuNet face detector"
    elif mode in ("center_crop", "blur_bg"):
        detector_desc = "not used"
    else:
        detector_desc = "unavailable (auto mode fell back to blur_bg)"
    counts = f"{stats.get('clips', 0)} clip(s) -> {stats.get('reframed', 0)} new, {stats.get('reused', 0)} reused"
    if stats.get("removed_stale"):
        counts += f", {stats.get('removed_stale')} stale file(s) removed"
    lines = [
        f"[bold]{escape(str(data.get('title') or data.get('video_id')))}[/]  [dim](id: {escape(str(data.get('video_id')))})[/]",
        (
            f"Settings: {escape(mode)}  [dim]({settings.get('width')}x{settings.get('height')}, detect every "
            f"{settings.get('face_detect_every')} frame(s), alpha {settings.get('smoothing_alpha')}, "
            f"grace {settings.get('no_face_grace_seconds')} s, x264 {escape(str(settings.get('preset')))} crf {settings.get('crf')})[/]"
        ),
        f"Detector: {escape(detector_desc)}",
        f"Clips:    {counts}",
    ]
    for clip in data.get("clips") or []:
        dur = clip.get("duration")
        dur_text = f"{float(dur):.1f} s" if isinstance(dur, (int, float)) else "? s"
        width, height = clip.get("width"), clip.get("height")
        dims = f"{width}x{height}" if width and height else "?"
        src = f"{clip.get('source_width')}x{clip.get('source_height')}"
        usage = ""
        info = clip.get("reframe") or {}
        frames = int(info.get("frames") or 0)
        if frames > 0:
            crop_pct = 100.0 * int(info.get("crop_frames") or 0) / frames
            blur_frames = int(info.get("blur_frames") or 0)
            usage = f", crop {crop_pct:.0f}%"
            if blur_frames > 0:
                blur_pct = 100.0 * blur_frames / frames
                segments = [
                    s for s in info.get("segments") or [] if isinstance(s, dict) and s.get("kind") == "blur"
                ]
                spans = ", ".join(f"{fmt_time(s.get('start'), 1)}-{fmt_time(s.get('end'), 1)}" for s in segments[:4])
                if len(segments) > 4:
                    spans += ", ..."
                usage += f", blur_bg {blur_pct:.0f}%" + (f" [{spans}]" if spans else "")
        lines.append(
            f"  {clip.get('index')}. [cyan]{escape(str(clip.get('path')))}[/]  "
            f"[dim]({src} -> {dims}, {dur_text}, {fmt_bytes(clip.get('size_bytes'))}{usage})[/]"
        )
    lines.append(f"Manifest: {result.path}" + ("  [dim](cached)[/]" if result.cached else ""))
    console.print(Panel("\n".join(lines), title="Reframe", title_align="left", border_style="cyan", box=box.ROUNDED))


def _print_render_summary(result: render_stage.RenderResult) -> None:
    """Print a compact summary of the render stage."""
    data = result.data
    settings = data.get("settings") or {}
    stats = data.get("stats") or {}
    encoder = result.encoder
    if encoder == render_stage.NVENC_CODEC:
        encoder_desc = f"h264_nvenc (preset {settings.get('nvenc_preset')}, cq {settings.get('nvenc_cq')})"
    elif encoder == render_stage.X264_CODEC:
        encoder_desc = f"libx264 (preset {settings.get('x264_preset')}, crf {settings.get('x264_crf')})"
    elif encoder == "mixed":
        encoder_desc = "mixed (h264_nvenc with libx264 fallback)"
    else:
        encoder_desc = str(encoder)
    counts = f"{stats.get('clips', 0)} rendered -> {stats.get('rendered', 0)} new, {stats.get('reused', 0)} reused"
    if stats.get("removed_stale"):
        counts += f", {stats.get('removed_stale')} stale file(s) removed"
    lines = [
        f"[bold]{escape(str(data.get('title') or data.get('video_id')))}[/]  [dim](id: {escape(str(data.get('video_id')))})[/]",
        f"Encoder:  {escape(encoder_desc)}  [dim](audio AAC {escape(str(settings.get('audio_bitrate')))}, yuv420p, +faststart)[/]",
        f"Clips:    {counts}",
    ]
    for clip in data.get("clips") or []:
        dur = clip.get("duration")
        dur_text = f"{float(dur):.1f} s" if isinstance(dur, (int, float)) else "? s"
        width, height = clip.get("width"), clip.get("height")
        dims = f"{width}x{height}" if width and height else "?"
        lines.append(
            f"  {clip.get('index')}. [cyan]{escape(str(clip.get('output')))}[/]  [dim]({dims}, {dur_text}, {fmt_bytes(clip.get('size_bytes'))})[/]"
        )
    lines.append(f"Manifest: {result.path}" + ("  [dim](cached)[/]" if result.cached else ""))
    console.print(Panel("\n".join(lines), title="Render", title_align="left", border_style="cyan", box=box.ROUNDED))


def _cut_reframe_render(
    dl: download_stage.DownloadResult,
    cfg: Config,
    *,
    force: bool,
    logger: logging.Logger,
    resume_run: str,
    numbered: bool = False,
) -> render_stage.RenderResult:
    """Run stage 6 (cut), stage 7 (reframe) and stages 8-9 (captions and render), printing their summaries."""
    console.rule("[bold]Stage 6/9 - Cut[/]" if numbered else "[bold]Cut[/]")
    try:
        cut_result = cut_stage.cut(dl.work_dir, cfg, force=force, logger=logger)
    except StageError as exc:
        _fail(exc, resume=resume_run)
    _print_cut_summary(cut_result)

    console.rule("[bold]Stage 7/9 - Reframe[/]" if numbered else "[bold]Reframe[/]")
    try:
        reframe_result = reframe_stage.reframe(dl.work_dir, cfg, force=force, logger=logger)
    except StageError as exc:
        _fail(exc, resume=resume_run)
    _print_reframe_summary(reframe_result)

    console.rule("[bold]Stages 8-9/9 - Captions and render[/]" if numbered else "[bold]Render[/]")
    try:
        render_result = render_stage.render(dl.work_dir, cfg, force=force, logger=logger)
    except StageError as exc:
        _fail(exc, resume=resume_run)
    _print_render_summary(render_result)
    return render_result


# --------------------------------------------------------------------------- #
# App callback (global options)
# --------------------------------------------------------------------------- #
@app.callback()
def cli(
    ctx: typer.Context,
    config: Optional[Path] = typer.Option(
        None, "--config", "-c", metavar="PATH", help="Extra config.yaml file layered over the one next to main.py."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """ReelCutter - local, free, YouTube -> vertical captioned reels."""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    logger = setup_logging(verbose)
    try:
        cfg = load_config(config)
    except StageError as exc:
        _fail(exc)
    ctx.obj["config"] = cfg
    ctx.obj["logger"] = logger
    logger.debug("Config sources: %s", " < ".join(cfg.sources))


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
@app.command("preflight")
def preflight_cmd(
    ctx: typer.Context,
    llm_model: Optional[str] = typer.Option(None, "--llm-model", help="Check this Ollama model instead of scoring.llm_model."),
    whisper_model: Optional[str] = typer.Option(None, "--whisper-model", help="Informational: show which Whisper model would be used."),
) -> None:
    """Check FFmpeg, Ollama (+ model) and CUDA availability, with fix hints."""
    cfg: Config = ctx.obj["config"]
    if llm_model:
        cfg.set("scoring.llm_model", llm_model)
    if whisper_model:
        cfg.set("transcribe.model", whisper_model)
    console.print(
        f"[dim]Whisper model: {escape(str(cfg.get('transcribe.model')))} | "
        f"LLM model: {escape(str(cfg.get('scoring.llm_model')))} | "
        f"work dir: {cfg.work_dir}[/]"
    )
    ok = run_preflight(cfg, need_ffmpeg=True, need_ollama=True, need_nvenc=True)
    if not ok:
        err_console.print("[red]Preflight failed.[/] Fix the FAIL rows above, then run `python main.py preflight` again.")
        raise typer.Exit(1)
    console.print("[green]Preflight passed.[/]")


@app.command("download")
def download_cmd(
    ctx: typer.Context,
    source: str = typer.Argument(..., metavar="URL_OR_FILE", help="YouTube URL or local video file path."),
    force: bool = typer.Option(False, "--force", help="Re-download even if the video is already cached."),
) -> None:
    """Download a video (<=1080p mp4 + audio), its info JSON and heatmap, or register a local file."""
    cfg: Config = ctx.obj["config"]
    logger: logging.Logger = ctx.obj["logger"]
    with _guard(ctx.obj["verbose"], logger):
        if not run_preflight(cfg, need_ffmpeg=True, need_ollama=False, need_cuda=False):
            err_console.print("[red]Preflight failed.[/] Fix the FAIL rows above and try again.")
            raise typer.Exit(1)
        dl = download_stage.download(source, cfg, force=force, logger=logger)
        _print_download_summary(dl)


@app.command("transcribe")
def transcribe_cmd(
    ctx: typer.Context,
    target: str = typer.Argument(..., metavar="VIDEO", help="Video id, URL, or local file path."),
    force: bool = typer.Option(False, "--force", help="Ignore a cached transcript and transcribe again."),
    whisper_model: Optional[str] = typer.Option(None, "--whisper-model", help="faster-whisper model (tiny, base, small, medium, distil-large-v3...)."),
    language: Optional[str] = typer.Option(None, "--language", help="Force transcript language (e.g. en, ar). Default: auto-detect."),
) -> None:
    """Transcribe a cached video with faster-whisper (word timestamps -> transcript.json)."""
    cfg: Config = ctx.obj["config"]
    logger: logging.Logger = ctx.obj["logger"]
    cfg.apply_overrides({"transcribe.model": whisper_model, "transcribe.language": language})
    with _guard(ctx.obj["verbose"], logger):
        if not run_preflight(cfg, need_ffmpeg=True, need_ollama=False):
            err_console.print("[red]Preflight failed.[/] Fix the FAIL rows above and try again.")
            raise typer.Exit(1)
        try:
            dl = download_stage.resolve_target(target, cfg, logger=logger)
        except StageError as exc:
            _fail(exc, resume='python main.py download "<url_or_file>"')
        console.print(
            f"[bold]Source:[/] {escape(str(dl.info.get('title') or dl.video_id))} "
            f"[dim]({dl.work_dir})[/]"
        )
        try:
            result = transcribe_stage.transcribe(dl.work_dir, cfg, force=force, language=language, logger=logger)
        except StageError as exc:
            _fail(exc, resume=f'python main.py transcribe "{target}"')
        transcribe_stage.render_transcript_preview(result.data, result.path)
        if result.cached:
            console.print("[dim]Transcript was loaded from cache (use --force to redo it).[/]")


@app.command("run")
def run_cmd(
    ctx: typer.Context,
    source: str = typer.Argument(..., metavar="URL_OR_FILE", help="YouTube URL or local video file path."),
    max_clips: Optional[int] = typer.Option(None, "--max-clips", min=1, help="Maximum number of clips to keep (default: scoring.max_clips)."),
    llm_model: Optional[str] = typer.Option(None, "--llm-model", help="Ollama model used for scoring (default: scoring.llm_model)."),
    whisper_model: Optional[str] = typer.Option(None, "--whisper-model", help="faster-whisper model name (default: transcribe.model)."),
    language: Optional[str] = typer.Option(None, "--language", help="Force transcript language, e.g. en, ar (default: auto-detect)."),
    reframe_mode: Optional[str] = typer.Option(None, "--reframe-mode", help="auto | face_crop | center_crop | blur_bg (default: reframe.mode)."),
    no_review: bool = typer.Option(False, "--no-review", help="Skip the interactive review step."),
    encoder: Optional[str] = typer.Option(None, "--encoder", help="auto | nvenc | libx264."),
    hook_overlay: bool = typer.Option(False, "--hook-overlay", help="Show the clip title during the opening seconds."),
    no_captions: bool = typer.Option(False, "--no-captions", help="Render clips without burned-in captions."),
    force: bool = typer.Option(False, "--force", help="Ignore cached results and re-run every stage."),
) -> None:
    """Run the full pipeline: download -> transcribe -> score -> review -> cut -> reframe -> captions -> render."""
    cfg: Config = ctx.obj["config"]
    logger: logging.Logger = ctx.obj["logger"]
    with _guard(ctx.obj["verbose"], logger):
        cfg.apply_overrides(
            {
                "scoring.max_clips": max_clips,
                "scoring.llm_model": llm_model,
                "transcribe.model": whisper_model,
                "transcribe.language": language,
                "reframe.mode": _validate_reframe_mode(reframe_mode),
                "review.enabled": False if no_review else None,
                "render.hook_overlay": True if hook_overlay else None,
                "render.encoder": encoder,
                "captions.enabled": False if no_captions else None,
            }
        )
        resume_run = f'python main.py run "{source}"' + (" --force" if force else "")
        if not run_preflight(cfg, need_ffmpeg=True, need_ollama=True, need_nvenc=True):
            err_console.print("[red]Preflight failed.[/] Fix the FAIL rows above and try again.")
            raise typer.Exit(1)

        # ---- Stage 1: download -------------------------------------------
        console.rule("[bold]Stage 1/9 - Download[/]")
        try:
            dl = download_stage.download(source, cfg, force=force, logger=logger)
        except StageError as exc:
            _fail(exc, resume=resume_run)
        _print_download_summary(dl)

        # ---- Stage 2: transcribe -----------------------------------------
        console.rule("[bold]Stage 2/9 - Transcribe[/]")
        try:
            tr = transcribe_stage.transcribe(dl.work_dir, cfg, force=force, logger=logger)
        except StageError as exc:
            _fail(exc, resume=resume_run)
        transcribe_stage.render_transcript_preview(tr.data, tr.path)

        # ---- Stage 3: score + Stage 4: review -----------------------------
        rev = _score_and_review(
            dl,
            cfg,
            force=force,
            logger=logger,
            resume_run=resume_run,
            numbered=True,
        )

        # ---- Stage 6: cut + Stage 7: reframe + Stages 8-9: captions and render --------
        rend = _cut_reframe_render(
            dl,
            cfg,
            force=force,
            logger=logger,
            resume_run=resume_run,
            numbered=True,
        )

        console.print()
        console.print(
            Panel(
                "[bold green]Download, transcription, scoring, review, cut, reframe and render finished.[/]\n"
                f"{len(rev.clips)} clip(s) approved, {len(rend.outputs)} vertical 9:16 clip(s) rendered -> [cyan]{rend.output_dir}[/]\n"
                f"Cache folder: [cyan]{dl.work_dir}[/]\n"
                f"Transcript:   [cyan]{tr.path}[/]",
                title="ReelCutter",
                title_align="left",
                border_style="green",
            )
        )


@app.command("score")
def score_cmd(
    ctx: typer.Context,
    target: str = typer.Argument(..., metavar="VIDEO", help="Video id, URL, or local file path."),
    force: bool = typer.Option(False, "--force", help="Ignore cached candidates, audio energy and LLM answers."),
    llm_model: Optional[str] = typer.Option(None, "--llm-model", help="Ollama model used for scoring."),
    max_clips: Optional[int] = typer.Option(None, "--max-clips", min=1, help="Maximum number of clips to keep."),
    no_review: bool = typer.Option(False, "--no-review", help="Skip the interactive review step and approve all selected clips."),
) -> None:
    """Build candidate windows, score them (LLM + heatmap + audio), select and review the best clips."""
    cfg: Config = ctx.obj["config"]
    logger: logging.Logger = ctx.obj["logger"]
    cfg.apply_overrides(
        {
            "scoring.llm_model": llm_model,
            "scoring.max_clips": max_clips,
            "review.enabled": False if no_review else None,
        }
    )
    with _guard(ctx.obj["verbose"], logger):
        if not run_preflight(cfg, need_ffmpeg=True, need_ollama=True, need_cuda=False):
            err_console.print("[red]Preflight failed.[/] Fix the FAIL rows above and try again.")
            raise typer.Exit(1)
        try:
            dl = download_stage.resolve_target(target, cfg, logger=logger)
        except StageError as exc:
            _fail(exc, resume=f'python main.py transcribe "{target}"')
        console.print(
            f"[bold]Source:[/] {escape(str(dl.info.get('title') or dl.video_id))} "
            f"[dim]({dl.work_dir})[/]"
        )
        _score_and_review(
            dl,
            cfg,
            force=force,
            logger=logger,
            resume_run=f'python main.py score "{target}"',
        )


@app.command("cut")
def cut_cmd(
    ctx: typer.Context,
    target: str = typer.Argument(..., metavar="VIDEO", help="Video id, URL, or local file path."),
    force: bool = typer.Option(False, "--force", help="Re-cut every approved clip, ignoring cached cuts."),
) -> None:
    """Cut the approved clips from the source with frame-accurate FFmpeg re-encoding."""
    cfg: Config = ctx.obj["config"]
    logger: logging.Logger = ctx.obj["logger"]
    with _guard(ctx.obj["verbose"], logger):
        if not run_preflight(cfg, need_ffmpeg=True, need_ollama=False, need_cuda=False):
            err_console.print("[red]Preflight failed.[/] Fix the FAIL rows above and try again.")
            raise typer.Exit(1)
        try:
            dl = download_stage.resolve_target(target, cfg, logger=logger)
        except StageError as exc:
            _fail(exc)
        console.print(
            f"[bold]Source:[/] {escape(str(dl.info.get('title') or dl.video_id))} "
            f"[dim]({dl.work_dir})[/]"
        )
        console.rule("[bold]Cut[/]")
        try:
            result = cut_stage.cut(dl.work_dir, cfg, force=force, logger=logger)
        except StageError as exc:
            _fail(exc, resume=f'python main.py cut "{target}"' + (" --force" if force else ""))
        _print_cut_summary(result)


@app.command("reframe")
def reframe_cmd(
    ctx: typer.Context,
    target: str = typer.Argument(..., metavar="VIDEO", help="Video id, URL, or local file path."),
    force: bool = typer.Option(False, "--force", help="Reframe every clip, ignoring cached reframed clips."),
    reframe_mode: Optional[str] = typer.Option(None, "--reframe-mode", help="auto | face_crop | center_crop | blur_bg (default: reframe.mode)."),
) -> None:
    """Reframe the cut clips to vertical 9:16 (face tracking, blur_bg fallback) -> reframed/clip_NNN.mp4."""
    cfg: Config = ctx.obj["config"]
    logger: logging.Logger = ctx.obj["logger"]
    with _guard(ctx.obj["verbose"], logger):
        cfg.apply_overrides({"reframe.mode": _validate_reframe_mode(reframe_mode)})
        if not run_preflight(cfg, need_ffmpeg=True, need_ollama=False, need_cuda=False):
            err_console.print("[red]Preflight failed.[/] Fix the FAIL rows above and try again.")
            raise typer.Exit(1)
        try:
            dl = download_stage.resolve_target(target, cfg, logger=logger)
        except StageError as exc:
            _fail(exc)
        console.print(
            f"[bold]Source:[/] {escape(str(dl.info.get('title') or dl.video_id))} "
            f"[dim]({dl.work_dir})[/]"
        )
        console.rule("[bold]Reframe[/]")
        try:
            result = reframe_stage.reframe(dl.work_dir, cfg, force=force, logger=logger)
        except StageError as exc:
            _fail(exc, resume=f'python main.py reframe "{target}"' + (" --force" if force else ""))
        _print_reframe_summary(result)


@app.command("render")
def render_cmd(
    ctx: typer.Context,
    target: str = typer.Argument(..., metavar="VIDEO", help="Video id, URL, or local file path."),
    force: bool = typer.Option(False, "--force", help="Re-render every clip, ignoring cached renders."),
    encoder: Optional[str] = typer.Option(None, "--encoder", help="auto | nvenc | libx264 (default: render.encoder)."),
    hook_overlay: bool = typer.Option(False, "--hook-overlay", help="Show the clip title during the opening seconds."),
    no_captions: bool = typer.Option(False, "--no-captions", help="Disable burned-in captions."),
) -> None:
    """Encode the reframed 9:16 clips into output/<video_title>/<index>_<clip_title>.mp4."""
    cfg: Config = ctx.obj["config"]
    logger: logging.Logger = ctx.obj["logger"]
    cfg.apply_overrides(
        {
            "render.encoder": encoder,
            "render.hook_overlay": True if hook_overlay else None,
            "captions.enabled": False if no_captions else None,
        }
    )
    with _guard(ctx.obj["verbose"], logger):
        if not run_preflight(cfg, need_ffmpeg=True, need_ollama=False, need_cuda=False, need_nvenc=True):
            err_console.print("[red]Preflight failed.[/] Fix the FAIL rows above and try again.")
            raise typer.Exit(1)
        try:
            dl = download_stage.resolve_target(target, cfg, logger=logger)
        except StageError as exc:
            _fail(exc)
        console.print(
            f"[bold]Source:[/] {escape(str(dl.info.get('title') or dl.video_id))} "
            f"[dim]({dl.work_dir})[/]"
        )
        console.rule("[bold]Render[/]")
        try:
            result = render_stage.render(dl.work_dir, cfg, force=force, logger=logger)
        except StageError as exc:
            _fail(exc, resume=f'python main.py render "{target}"' + (" --force" if force else ""))
        _print_render_summary(result)


def main() -> None:
    """Entry point (``python main.py ...``)."""
    app()


if __name__ == "__main__":
    main()
