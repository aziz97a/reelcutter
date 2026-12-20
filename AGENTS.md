# AGENTS.md — ReelCutter

This file contains the original project brief. Follow it for every change.

---

# Project: ReelCutter, a local, free tool that turns long YouTube videos into captioned vertical reels

## Goal
Build a Python CLI tool that takes a YouTube URL (or a local video file) and automatically produces several short vertical (9:16) clips with burned-in captions, picking the best moments of the long video. Everything must run locally and for free: no paid APIs, no cloud services, no API keys.

## My machine
- Windows 10/11, 64-bit, VS Code
- Intel i5-9300H (4 cores), 16 GB RAM, NVIDIA GTX 1650 with only 4 GB VRAM, plus Intel UHD 630
- SSD for the project, extra HDD for storage
- Python 3.11

## Local models already installed in Ollama
- `qwen3.5:latest` (6.6 GB)
- `gemma4:e2b-it-q4_K_M` (7.2 GB)
Both are larger than my 4 GB VRAM, so Ollama will partly offload to CPU. Design for that:
- The model name must be configurable (config file and CLI flag), default `gemma4:e2b-it-q4_K_M` for speed, with `qwen3.5:latest` selectable for higher quality.
- If a model has a "thinking" mode, disable it for scoring (for example `think: false` in the Ollama API, or strip any ` thinking...</think>` blocks from the output). Parse the model's answer defensively.
- Use Ollama's JSON output mode (`format: "json"`) with a strict schema, `temperature` 0-0.2, and retry up to 2 times on invalid JSON.
- Use the Ollama HTTP API (`http://localhost:11434`) via `requests` or the `ollama` Python package.
- Set `keep_alive: 0` after scoring so the model is unloaded from memory before the video steps.

## Hard constraints
- Pipeline stages run strictly sequentially, never in parallel on the GPU. Whisper must finish and free VRAM before the LLM starts.
- All intermediate results are cached on disk per video (in `work/<video_id>/`): downloaded video, transcript JSON, scores JSON, and so on. Re-running skips finished stages unless `--force` is given. A crash must be resumable.
- GPU fallbacks: if CUDA/faster-whisper GPU fails, fall back to CPU `int8` automatically with a clear warning. If `h264_nvenc` fails, fall back to `libx264`.
- Must work on Windows: use `pathlib`, never hardcode `/` separators, handle spaces in paths, and handle the known FFmpeg subtitle filter path-escaping problem on Windows (for example run FFmpeg with the working directory set to the ASS file's folder and a relative filename, or escape the drive colon properly).
- Run FFmpeg through `subprocess` with argument lists (no `shell=True`), and show useful errors if it fails.
- Everything configurable in one `config.yaml` with sensible defaults, overridable by CLI flags.

## Tech stack (all free)
yt-dlp, FFmpeg (system install, check it is on PATH at startup), faster-whisper, Ollama, OpenCV, MediaPipe (or OpenCV's built-in face detector if MediaPipe is a problem on Windows), librosa or numpy for audio energy, PyYAML, rich (progress bars and pretty logs), typer or argparse for the CLI.

## Project structure
reelcutter/
  config.yaml
  requirements.txt
  README.md
  main.py                  # CLI entry
  reelcutter/
    __init__.py
    config.py              # load/merge config + CLI overrides
    download.py            # yt-dlp wrapper: video + metadata + heatmap
    transcribe.py          # faster-whisper -> transcript.json (word timestamps)
    segments.py            # sentences -> candidate windows
    score.py               # heatmap + LLM + audio -> final ranked clips
    llm.py                 # Ollama client with JSON retry logic
    audio_energy.py        # per-second loudness/energy curve
    cut.py                 # FFmpeg trimming
    reframe.py             # 16:9 -> 9:16 with face tracking
    captions.py            # words -> styled .ass subtitles
    render.py              # final encode (nvenc with libx264 fallback)
    review.py              # interactive terminal approval step
    utils.py
  work/                    # cache per video (gitignored)
  output/                  # final reels

## Stage details

### 1. Download (download.py)
- Use yt-dlp's Python API. Save the best video up to 1080p (mp4 with audio merged) plus the info JSON.
- Extract `info["heatmap"]` if present (list of {start_time, end_time, value}); store as `heatmap.json`. If absent, store null and continue.
- Also accept a local file path instead of a URL (skip download).

### 2. Transcribe (transcribe.py)
- faster-whisper, default model `small` (configurable: `distil-large-v3`, `medium`), `device="cuda"`, `compute_type="int8_float16"`, `word_timestamps=True`, `vad_filter=True`.
- Language auto-detect, with a `--language` override. The tool must work for English and Arabic videos at least.
- Output `transcript.json`: segments with start, end, text, and a list of words with start, end, word.
- Extract audio first with FFmpeg (16 kHz mono wav) for speed.
- Free GPU memory after finishing (delete the model, `gc.collect()`).

### 3. Candidate windows (segments.py)
- Merge words into sentences (use punctuation and pauses greater than 0.7 s as boundaries).
- Build overlapping candidate windows of 30-90 s (configurable `min_len`, `max_len`, stride about 10 s) that always start at a sentence start and end at a sentence end.
- Each candidate stores start, end, text.

### 4. Scoring and selection (score.py, llm.py, audio_energy.py)
Compute three signals per candidate, each normalised to 0-1:
- LLM score: send the window text to the local model. Ask for JSON with integer 1-10 scores for `hook` (strength of the first sentence), `standalone` (makes sense without the rest of the video), `emotion_or_value` (funny, surprising, insightful, or useful), `ending` (feels complete, not cut off), plus a short `title` (max 8 words) and a one-line `reason`. Combine into one LLM score with configurable weights. To save time, first pre-filter the candidates cheaply (for example drop windows with very low speech density, or keep only the top N by heatmap + audio) so the LLM only scores about 40-80 candidates, not hundreds. Make `max_llm_candidates` configurable.
- Heatmap score: mean heatmap value inside the window. Skip it if there is no heatmap.
- Audio energy score: normalised RMS or energy variance inside the window (laughter, raised voice). Optional.
- Final score = weighted sum, with configurable weights (default 0.5 LLM, 0.3 heatmap, 0.2 audio). If a signal is missing, drop it and renormalise the weights.
- Selection: sort by score, then greedily pick windows, rejecting any that overlap an already chosen one or are closer than `min_gap_seconds` (default 60). Stop at `max_clips` (default 8). Drop anything below `min_score`. Fewer clips is fine if the video is weak.
- Save `ranked_clips.json` with start, end, scores, title, reason.

### 5. Review (review.py)
- Print a rich table of the selected clips (index, time range, duration, score, title, reason).
- Ask which to keep (for example "enter numbers to drop, or press Enter to keep all"). Add a `--no-review` flag to skip this.
- Allow optional manual trim offsets per clip.

### 6. Cut (cut.py)
- Cut each approved clip from the source with FFmpeg, re-encoding for frame-accurate cuts. Add small padding (about 0.2 s) at start and end.

### 7. Reframe to 9:16 (reframe.py)
- Target 1080x1920.
- Detect the main face every few frames (for example every 5th) with MediaPipe, choose the largest or most central face, and smooth the crop center over time (EMA or Kalman) so the crop moves gently and never jitters.
- Crop a 9:16 window around the face from the original frame, then scale to 1080x1920.
- Fallback when no face is found for a long stretch (slides, screen recordings, B-roll): put the full 16:9 frame in the centre with a blurred, enlarged copy of the same frame as the background.
- Make the mode configurable: `face_crop`, `center_crop`, `blur_bg`, `auto`.
- Process by piping frames from OpenCV into an FFmpeg stdin process, or by computing a crop path and applying it with FFmpeg. Choose whichever is simpler and more robust on Windows. Keep the original audio.

### 8. Captions (captions.py)
- Build an `.ass` subtitle file from the Whisper word timestamps for each clip (times shifted to the clip start).
- Style: large bold font, white text with black outline, positioned in the lower-middle area (safe from app UI), 2-4 words per line. Highlight the currently spoken word in a different colour (karaoke style using ASS `\k` tags or per-word events).
- Font and colours configurable. Make sure Arabic text renders correctly (right-to-left, a font that supports Arabic such as Noto Sans Arabic or Segoe UI) and document the required font.
- Burn the subtitles in with FFmpeg's `ass` or `subtitles` filter.

### 9. Render (render.py)
- Final encode: `h264_nvenc` (preset p5, cq about 23), AAC 128k audio, `yuv420p`, `+faststart`. Fall back to `libx264 -preset veryfast -crf 21`.
- Optional hook title text overlay at the start (first 2-3 s), off by default and enabled with a flag.
- Name files like `output/<video_title>/<index>_<clip_title>.mp4`, sanitising characters illegal on Windows.

## CLI
- `python main.py run "<url_or_file>"` runs the full pipeline.
- Flags: `--max-clips`, `--llm-model`, `--whisper-model`, `--language`, `--reframe-mode`, `--no-review`, `--no-captions`, `--force`, `--config`.
- Separate sub-commands for each stage (`download`, `transcribe`, `score`, `cut`, `render`) so I can run and debug stages on their own.
- At the start, run a preflight check: FFmpeg on PATH, Ollama reachable and the chosen model present, CUDA available. Print a clear fix message for each failure.

## Quality requirements
- Type hints, docstrings, and logging (rich) with a `--verbose` flag.
- Clear error messages. Never crash without telling me which stage failed and how to resume.
- A README with Windows setup steps: Python venv, FFmpeg install, CUDA/cuDNN notes for faster-whisper, Ollama check, example commands.
- A small `tests/` folder with unit tests for the pure-logic parts (sentence building, window generation, overlap removal, ASS time formatting).
- Do not add any feature that sends data to external services.

## Build order (stop and show me the result after each milestone)
1. Project skeleton, config, preflight check, download (with heatmap), transcribe. Show the transcript for a short test video.
2. Candidate windows, scoring (LLM + heatmap + audio), selection, and the review table. Show the ranked list.
3. Cut clips and render horizontal clips.
4. Face-tracking 9:16 reframing with fallbacks.
5. Captions with word highlighting.
6. Final render, polish, README, tests.

---

## Working notes (added by the agent)

- Project root: `C:\Users\Win10\Projects\reelcutter` (Windows, PowerShell 5.1, Python 3.11 venv at `.venv`, FFmpeg via winget `Gyan.FFmpeg`).
- Milestone progress is tracked in the Memory MCP knowledge graph under `PROJECT_ReelCutter` and `DECISION_ReelCutter_*`.
- Do not hardcode `/`; use `pathlib`. Never use `shell=True`. Keep stages sequential.
- CUDA for faster-whisper: `nvidia-cublas-cu12` pip wheel (cuBLAS 12) + cuDNN 9 DLLs from the local CUDA 11.8 toolkit (`CUDA_PATH\bin`, detected automatically; `nvidia-cudnn-cu12` pip wheel stalled and was skipped). Registered via `os.add_dll_directory` in `reelcutter/utils.py`.
- Milestone 1 completed 2026-12-20: `preflight`, `download`, `transcribe`, `run` (stops at transcribe) work; 69 pytest tests pass. Verified with YouTube English (`8S0FDjFBj8o`), YouTube Arabic (`BQvzmMwtzuc`, auto-detected `ar`, p=0.98) and a local TTS video.
- Milestone 2 completed 2026-12-20: `segments.py`, `audio_energy.py`, `llm.py`, `score.py`, `review.py` implemented and wired into `main.py` (`run` stops after review; new `score` command with `--force`, `--llm-model`, `--max-clips`, `--no-review`); 254 pytest tests pass.
- Milestone 2 verified: YouTube English `8S0FDjFBj8o` (27 windows, 2 selected, 255 s with `gemma4:e2b-it-q4_K_M`, ~9 s/candidate), Arabic `BQvzmMwtzuc` (6 windows, 1 selected, 36 s, Arabic LLM title), cache re-run 3 s / 0 LLM requests, interactive review drop+trim via piped stdin, `--force`, short local video clear StageError, missing model clear preflight FAIL. `qwen3.5:latest` works with `think: false` + JSON schema but takes ~2 min per candidate here.
- Milestone 3 completed 2026-12-20: `cut.py` (frame-accurate, padded x264 crf 16 cuts -> `work/<id>/clips/clip_NNN.mp4` + `cuts.json`) and `render.py` (horizontal final encode to `output/<sanitised video title>/<index>_<sanitised clip title>.mp4`; `render.encoder` auto/nvenc/libx264, auto tries `h264_nvenc -preset p5 -rc vbr -cq 23 -b:v 0` and falls back to `libx264 -preset veryfast -crf 21`; AAC 128k, yuv420p, +faststart; `renders.json` cache, stale output cleanup limited to `.mp4` inside `output_dir`) implemented and wired into `main.py` (`cut` and `render` commands, `render --encoder`, `run` now continues through horizontal render and stops before reframe/captions; Stage 5/9 Cut, Stage 6/9 Render). New `cut` config section (preset/crf/audio_bitrate); NVENC preflight check (`check_nvenc`, warning only) shown by `preflight`, `run`, `render`; `file_signature` helper in `utils.py`. 365 pytest tests pass.
- Milestone 3 verified: EN `8S0FDjFBj8o` cut 9 s -> 18.0 MB / 56.47 s clip, render NVENC 4 s -> 1920x1080 h264 yuv420p + AAC 128k 15.25 MB, `--encoder libx264` 12 s -> 10.7 MB, `--force` re-render 6 s; AR `BQvzmMwtzuc` output folder/file with Arabic title works (34.2 s, 6.4 MB); cached `cut` 0.9 s / `render` 1.9 s (0 new, 1 reused); `run --no-review` on the AR URL ran through Stage 6/9 with cached results (6.9 s total); `cut`/`render` on `local_test_c05f61ca` fail cleanly with StageError hints. Hook title overlay and `--no-captions` still stored only (later milestones).
- Milestone 4 implemented. The reframe command uses OpenCV YuNet, writes reframed clips and reframes.json, and runs between cut and render. Verified sampled English and Arabic frames, paired face detections and blur fallback. Full FFmpeg export and NVENC verification still pending in this environment.
- Phase A added transcript source/settings validation, per-video output folders and scoped stale cleanup. Existing title-only outputs are preserved. Next milestones are captions (5) and final integration/polish (6).
