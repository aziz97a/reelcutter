# ReelCutter

Turn long YouTube videos (or local video files) into short, captioned, vertical (9:16) reels that highlight the best moments. Everything runs locally and for free: no paid APIs, no cloud services, no API keys.

> The CLI exports vertical 1080x1920 reels with highlighted captions. Add `--hook-overlay` for an opening title.

## Local Studio

After the Windows setup below, double-click **Start Studio.cmd** or run
`python studio.py` from the activated environment. The browser opens
[ReelCutter Studio](http://127.0.0.1:8765). Keep the terminal open while
jobs run. Ctrl+C in that terminal stops the server. Use `--no-browser`
to skip opening a tab or `--config other.yaml` to use another configuration.
The server binds only to 127.0.0.1. Change `studio.port` if needed.

1. **New batch** accepts multiple local videos (up to 32 GiB each) and
   YouTube links, one per line. Links run first. The worker auto-approves
   the ranked selection, then cuts, reframes and exports each video in order.
2. **Clip editor** lists approved clips from Studio and the CLI. Choose a
   clip, seek and set start/end in source seconds. Edited cuts use the exact
   range without padding. Choose Fixed crop and move the position slider to
   adjust the crop along its available axis. Auto tracking remains available.
   Click a word to seek and correct it, or clear it to remove it. Word timing
   stays fixed. Queue the edit before switching clips to preserve your changes.
3. **Style** offers the configured classic style, Neon, Minimal and Punch.
   Use `captions.preset: custom`, `neon`, `minimal` or `punch` for CLI renders.
   Presets override selected font, colour and grouping settings. Arabic uses
   the configured Arabic font. The sample approximates the look. Preview the
   exported MP4 for exact subtitles, tracking and title placement. Source
   playback depends on browser codec support.
   Enable **Opening title** in either tab to adjust **Opening title size**
   from 24 to 160 on the 1080×1920 canvas. **Use default** restores
   `render.hook_font_size` or the caption preset size when that setting is null.
   With **Captions** enabled, **Caption size** adjusts spoken words independently
   from 24 to 160. **Use preset size** clears this override.
   Click **Edit reel** beside any completed file or inside its preview to
   restore that version's times, corrected words and style. **Render new version**
   saves a separate MP4. Edits use the original video and transcript, so keep
   the source and project cache available.
4. **Render queue** shows estimated overall progress, errors and elapsed time.
   Each stage gets a share of the bar. Bytes or fragments, transcript timestamps,
   scored candidates, frames and completed clips update that share. The bar can
   pause during a long encode or jump when a cached stage finishes.
   Cancel waiting jobs,
   retry failed or interrupted jobs, and preview or save completed MP4s.
   Pending jobs resume when Studio starts. Run only one Studio instance and
   avoid simultaneous CLI pipelines on the same GPU.

If **No matches** appears, none of the scored moments met the minimum.
**Render up to 3 best without cutoff** waives that minimum for this job only,
keeping the configured spacing and clip limit. **Retry** keeps the normal
cutoff. An empty selection leaves existing approvals intact.

Studio keeps uploaded copies, separate video caches, edited transcripts and
queue state in `work/studio`. Each submission gets its own export folder under
`output/studio`. Original CLI approvals and exports remain unchanged. Allow
space for the source copies, intermediates and exports.

**Fast mode** caps scoring at 16 candidates and checks faces every 10 frames
or less often if configured. The ultrafast intermediate encoder favours speed
over file size. Fewer candidates may miss good moments and wider sampling can
miss quick movement. Final encoding keeps the selected quality and NVENC
fallback. The default keeps the normal scoring budget and tracking frequency.

## Pipeline

```
download -> transcribe -> candidate windows -> score (LLM + heatmap + audio)
         -> review -> cut -> reframe 9:16 -> captions -> render
```

Stages run strictly one after another. Whisper finishes and frees the GPU before Ollama is called. Every stage caches its result in `work/<video_id>/`, so a re-run (or a run after a crash) skips finished stages unless `--force` is given.

## What works today

| Command | What it does |
| --- | --- |
| `preflight` | Checks FFmpeg, Ollama (and the configured model), CUDA for faster-whisper and whether `h264_nvenc` works, with a fix hint for every problem. |
| `download` | yt-dlp download of the best video up to 1080p + best audio, merged into `source.mp4`; saves trimmed `info.json` and `heatmap.json` (YouTube most-replayed points, or `null`). Local file paths are accepted and registered instead of downloaded. |
| `transcribe` | Extracts 16 kHz mono audio with FFmpeg and runs faster-whisper with word timestamps + VAD, on CUDA when available (automatic CPU `int8` fallback), writing `transcript.json`. Language is auto-detected (`--language` to force). |
| `score` | Builds sentences and overlapping 30-90 s candidate windows (`candidates.json`), measures speech energy per half-second (`audio_energy.json`), asks the local Ollama model to score the most promising windows (`llm_scores.json`, cached per transcript text + model), combines LLM + heatmap + audio into one score, selects non-overlapping clips (`ranked_clips.json`) and runs the review table (`approved_clips.json`). Accepts a video id, URL or local file; `--no-review` approves everything automatically. |
| `cut` | Cuts each approved clip from `source.mp4` with FFmpeg re-encoding (frame-accurate), padded by `render.pad_start` / `render.pad_end` (0.2 s, clamped to the video bounds). Clips go to `work/<video_id>/clips/clip_001.mp4` and are recorded in `cuts.json`. Re-runs reuse clips whose source, range and settings did not change. Accepts a video id, URL or local file. |
| `reframe` | Converts cuts to vertical clips using OpenCV YuNet. Auto mode switches to blurred background after the face detection grace period. |
| `render` | Encodes the reframed clips into `output/<video_title> [<video_id>]/<index>_<clip_title>.mp4` (Windows-safe names): `h264_nvenc` (preset p5, cq 23) with automatic fallback to `libx264` (veryfast, crf 21), AAC 128k, `yuv420p`, `+faststart`. `--encoder auto\|nvenc\|libx264` overrides the config; `--force` re-encodes everything. Recorded in `renders.json`; re-runs skip unchanged clips and delete stale outputs. |
| `run` | Runs download -> transcribe -> score -> review -> cut -> reframe -> captions -> render. |

## Requirements

- Windows 10/11 64-bit, Python 3.11 64-bit
- FFmpeg on `PATH` (`winget install Gyan.FFmpeg`, then open a new terminal)
- Ollama at `http://localhost:11434` with a model (`ollama pull gemma4:e2b-it-q4_K_M`, or `qwen3.5:latest`)
- Optional NVIDIA GPU: whisper runs on CUDA with cuBLAS 12 + cuDNN 9. Without a GPU (or if CUDA fails) ReelCutter falls back to CPU `int8` automatically. The final encode uses `h264_nvenc` when it works and falls back to `libx264` otherwise.
- Disk: ~1.3 GB for the CUDA wheels, ~460 MB for the default Whisper `small` model (downloaded on first transcription); the cut clips take roughly 15-25 MB per minute of 1080p footage.

## Setup (PowerShell)

```powershell
cd C:\Users\Win10\Projects\reelcutter
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py preflight
```

`preflight` should end with `Preflight passed.` A `WARN` on CUDA or NVENC is not fatal: transcription then runs on the CPU and rendering falls back to `libx264`.

### CUDA / cuDNN notes for faster-whisper

faster-whisper runs on CTranslate2, which on Windows needs these DLLs next to the Python process:

- `cublas64_12.dll`, `cublasLt64_12.dll` (CUDA 12 cuBLAS)
- `cudnn_ops64_9.dll`, `cudnn_cnn64_9.dll`, ... (cuDNN 9)

How ReelCutter finds them:

1. **pip wheels (default)**: `requirements.txt` installs `nvidia-cublas-cu12` and `nvidia-cudnn-cu12`; their `bin` folders under `site-packages\nvidia\` are registered automatically at startup.
2. **Local CUDA toolkit / cuDNN**: if `CUDA_PATH` (or `CUDNN_PATH`) points to an installation that contains cuDNN 9 (`cudnn_ops64_9.dll`), that `bin` folder is used too. cuDNN 9 from the CUDA 11.8 toolkit works fine with CUDA 12 cuBLAS, so in that case `nvidia-cudnn-cu12` can be skipped.
3. **CPU fallback**: if CUDA cannot be initialised, the model is loaded on the CPU with `int8` and a warning is logged. You can force this with `transcribe.device: cpu` in `config.yaml`.

VRAM: the default model `small` fits the 4 GB GTX 1650 comfortably with `int8_float16`. For `medium` or `distil-large-v3` on 4 GB, expect tighter margins (they still work because the model is unloaded before anything else uses the GPU).

## Usage

```powershell
# environment check
python main.py preflight

# full pipeline (download -> transcribe -> score -> review -> cut -> reframe -> captions -> vertical render)
python main.py run "https://www.youtube.com/watch?v=8S0FDjFBj8o"
python main.py run "https://www.youtube.com/watch?v=8S0FDjFBj8o" --no-review   # approve all selected clips

# single stages
python main.py download "https://www.youtube.com/watch?v=8S0FDjFBj8o"
python main.py download "https://www.youtube.com/watch?v=8S0FDjFBj8o" --force
python main.py transcribe 8S0FDjFBj8o
python main.py transcribe 8S0FDjFBj8o --language ar --whisper-model small --force
python main.py score 8S0FDjFBj8o                      # cached video id
python main.py score 8S0FDjFBj8o --no-review          # approve all selected clips automatically
python main.py score 8S0FDjFBj8o --force              # redo candidates, audio energy and LLM answers
python main.py score 8S0FDjFBj8o --llm-model qwen3.5:latest --max-clips 4
python main.py cut 8S0FDjFBj8o                        # cut the approved clips -> work/<id>/clips/
python main.py cut 8S0FDjFBj8o --force                # re-cut every clip
python main.py reframe 8S0FDjFBj8o --reframe-mode auto
python main.py render 8S0FDjFBj8o                     # encode -> output/<video title> [<video_id>]/<index>_<clip title>.mp4
python main.py render 8S0FDjFBj8o --encoder libx264   # force CPU encoding for this run
python main.py render 8S0FDjFBj8o --force             # re-encode every clip

# Render existing reframed clips with an opening title or without subtitles
python main.py render 8S0FDjFBj8o --hook-overlay
python main.py render 8S0FDjFBj8o --no-captions

# local file instead of a URL
python main.py run "D:\videos\talk.mp4"
```

### Reviewing the ranked clips

`score` and `run` print a table of the selected clips: number, start/end, duration, final score (0-1), the individual signals (LLM, heatmap, audio; `--` when a signal is missing) and the title, followed by the model's one-line reason for each clip. Then two prompts appear:

1. **Clips to drop** — numbers or ranges, e.g. `2` or `2, 4-5`. Press Enter to keep all.
2. **Trim offsets** (only if at least one clip is kept) — `clip:start_offset,end_offset` in seconds, separated by spaces or `;`. Positive values trim, negative values extend, and the result is clamped to the video. A missing offset means 0; a single number is the start offset.

```text
Numbers of clips to DROP (e.g. 2 or 2, 4-5; Enter = keep all): 2
Trim offsets (Enter = none): 1:1.5,-2 3:,
```

- `2:1.5,-2` — clip 2 starts 1.5 s later and ends 2 s earlier
- `3:,-1.5` — only the end is trimmed by 1.5 s
- `4:-2,` — only the start is extended 2 s earlier
- `5:2` — start offset only

Trims must leave at least 1 s; invalid numbers, unknown clip numbers and too-short trims are rejected and the prompt is shown again. The approved result is written to `work/<video_id>/approved_clips.json`; the ranked list is never overwritten, so you can re-run `score` to review again without paying for the LLM answers a second time.

### Vertical reframing and cache changes

Run `reframe` after `cut` and before `render`. Modes are `auto`, `face_crop`, `center_crop` and `blur_bg`. Face detection uses a local YuNet ONNX model downloaded into `work/models` on first use. The default samples every fifth frame and allows 1.5 seconds without a face in auto mode.

Transcripts created before source and settings fingerprints were added are regenerated once on the next transcription. Changing the input file, language or model invalidates the transcript. Old title-only output folders are preserved. New folders append the video ID (last 40 characters for long IDs).

### Cutting and rendering

- **Cut** (`cut`): each approved clip is cut from `source.mp4` at `start - render.pad_start` to `end + render.pad_end` (clamped to `0..duration`), re-encoded with `libx264 -preset veryfast -crf 16` and AAC 192k (`cut` section in `config.yaml`). The slightly higher quality than the final render limits generation loss. Cuts are frame-accurate and recorded in `cuts.json`; a re-run reuses `clips/clip_NNN.mp4` when the source file, approved range and cut settings are unchanged, and removes stale `clip_*.mp4` files from older runs.
- **Render** (`render`): encodes every reframed clip to `output/<sanitised video title> [<video_id>]/<index>_<clip title>.mp4` (illegal Windows characters are replaced, long titles truncated, Arabic titles kept). Video is H.264 `yuv420p`, audio AAC 128k, `-movflags +faststart`.
- **Encoders**: `render.encoder: auto` (default) tries `h264_nvenc -preset p5 -rc vbr -cq 23 -b:v 0` and, if NVENC fails for a clip, logs a warning and switches to `libx264 -preset veryfast -crf 21` for that clip and the remaining ones. `nvenc` uses NVENC only (a failure stops the stage with a hint), `libx264` uses the CPU only. The `--encoder` flag of `render` overrides the config for one run; `renders.json` records which encoder produced each file.
- **Caching**: `renders.json` stores the plan for each output (input fingerprint, output path, settings, encoder). A re-run skips a clip only when the reframed file, output name and render settings all still match and the output file is intact. Outputs that are no longer planned (clip dropped, renamed, or settings/title changed) are deleted, but only `.mp4` files inside the current video folder are ever touched. Both `cut` and `render` write their manifest after every clip, so an interrupted run resumes where it stopped.
- **Timings** on the test machine (GTX 1650, i5-9300H): a 56 s 1080p clip takes ~9 s to cut, ~4 s to render with NVENC and ~12 s with libx264; a cached re-run takes about 1-2 s per stage. `preflight`, `run` and `render` show the NVENC check; a `WARN` there only means the final encode will use `libx264`.

### Captions and opening titles

Both `run` and `render` generate subtitles automatically. Use FFmpeg with libass
(check with `ffmpeg -hide_banner -filters | Select-String ' ass '`). Install
Arial and Segoe UI, or set `captions.arabic_font` to an installed Arabic font
such as Noto Sans Arabic. Keep the transcript in logical reading order.
Libass handles right-to-left layout and shaping.

Each clip uses the padded start in `cuts.json`. Keep the cuts and
`transcript.json` alongside the reframed clips. The default is three words
per group, with bold white text, a black outline and amber highlighting.
Colours use quoted ASS `&HAABBGGRR` values (00 alpha is opaque).
Margins and sizes use a 1080x1920 canvas. Change the style in `config.yaml`
and rerun `render`. The render plan hashes each generated script, so edits
only invalidate exports whose overlay changes.

Use `--no-captions` to skip speech captions. The independent `--hook-overlay`
flag shows the clip title at the top for `render.hook_seconds` (default 2.5).
Rendering again replaces the same output files. Set a different
`paths.output_dir` in a separate config to keep multiple versions.

### Scoring model and speed

- Default `gemma4:e2b-it-q4_K_M` on the test machine (GTX 1650 4 GB, i5-9300H): about **6-10 s per candidate** — roughly 1 minute for a 2-minute video (6 windows) and 4 minutes for a 6-minute video (27 windows). The model is unloaded (`keep_alive: 0`) right after scoring so the GPU/RAM is free for the next stage.
- `qwen3.5:latest` answers in the same JSON schema (thinking disabled) with noticeably better titles and reasons, but takes about **2 minutes per candidate** here, so it is best for short videos or a small `max_llm_candidates`.
- Every answer is cached in `llm_scores.json` keyed by prompt version + model + transcript text, so re-running `score` with different weights, `min_score`, `max_clips` or `--no-review` makes **zero** LLM requests. Only `--force`, a different `--llm-model`, or changed transcript text triggers new requests.
- If the model returns malformed JSON it is retried up to `scoring.llm_max_retries` times; a candidate that still fails is skipped (listed in `ranked_clips.json` under `stats.llm_failed`). If every candidate fails validation you get a clear error with a hint instead of a crash.

Global options: `--config other.yaml` layers an extra config file over the project `config.yaml`; `--verbose` / `-v` enables debug logging (full FFmpeg / yt-dlp output).

`run` accepts `--max-clips`, `--llm-model`, `--whisper-model`, `--language`, `--reframe-mode`, `--no-review`, `--no-captions`, `--hook-overlay`, `--encoder` and `--force`.

### If YouTube asks to sign in

When yt-dlp fails with "Sign in to confirm you're not a bot", let it read cookies from a browser you are logged into:

```yaml
download:
  cookies_from_browser: chrome   # or edge, firefox, or "chrome:Default"
  # cookies_file: C:\path\to\cookies.txt
```

## Configuration

`config.yaml` (next to `main.py`) holds every setting with sensible defaults. Precedence, lowest to highest:

1. built-in `DEFAULTS` in `reelcutter/config.py`
2. `config.yaml` in the project root
3. extra file passed with `--config`
4. CLI flags (only the flags you actually pass)

Relative paths in the config are resolved against the project root.

| Section | Keys |
| --- | --- |
| `paths` | `work_dir` (default `work`), `output_dir` (default `output`) |
| `download` | `format` (null = best <=1080p + best audio), `max_height`, `cookies_from_browser`, `cookies_file` |
| `transcribe` | `model` (`small`), `language` (null = auto), `device` (`cuda`), `compute_type` (`int8_float16`), `cpu_compute_type` (`int8`), `beam_size`, `vad_filter`, `cpu_threads` (0 = auto), `download_root` |
| `segments` | `min_len` (30), `max_len` (90), `target_len` (60), `stride` (10), `pause_threshold` (0.7) |
| `scoring` | `llm_model`, `ollama_url`, `llm_timeout` (180), `llm_max_retries` (2), `llm_num_ctx` (4096), `llm_max_tokens` (220), `llm_temperature` (0.1), `max_llm_candidates` (60), `min_speech_density` (0.35), `max_title_words` (8), `max_clips` (8), `min_score` (0.45), `min_gap_seconds` (60), `weights` (llm 0.5 / heatmap 0.3 / audio 0.2), `llm_weights` (hook 0.35 / standalone 0.25 / emotion_or_value 0.25 / ending 0.15) |
| `review` | `enabled` |
| `cut` | `preset` (`veryfast`), `crf` (16), `audio_bitrate` (192k) — quality of the intermediate cut clips |
| `reframe` | `mode` (`auto`), `face_detect_every`, `smoothing_alpha`, `no_face_grace_seconds`, `width` (1080), `height` (1920) |
| `captions` | `enabled`, `font`, `arabic_font`, `font_size`, `words_per_line`, `max_line_chars`, `primary_color`, `highlight_color`, `outline_color`, `outline`, `shadow`, `margin_v`, `margin_h`, `uppercase` |
| `render` | `encoder` (`auto` / `nvenc` / `libx264`), `nvenc_preset` (`p5`), `nvenc_cq` (23), `x264_preset` (`veryfast`), `x264_crf` (21), `audio_bitrate` (`128k`), `hook_overlay`, `hook_seconds`, `pad_start` (0.2), `pad_end` (0.2) |

## Cache layout

```
work/<video_id>/
  source.mp4       downloaded video (<= 1080p, video + AAC audio in mp4)
  source.json      source type (url / local), URL or original path, title, saved_at
  info.json        trimmed yt-dlp metadata (title, duration, resolution, codecs, chapters, ...)
  heatmap.json     [{start_time, end_time, value}, ...] or null if YouTube has none
  audio_16k.wav    16 kHz mono audio used by Whisper
  transcript.json  language, duration, model/device used, segments with words
  candidates.json  settings + sentence-derived 30-90 s candidate windows (start, end, text, speech_density)
  audio_energy.json  0.5 s RMS curve + normalised loudness score per candidate (null when audio was unavailable)
  llm_scores.json  cached LLM answers per candidate (cache key, prompt version, model, sub-scores, title, reason)
  ranked_clips.json  scored + selected clips with signals, weights, title, reason and run stats
  approved_clips.json  clips after the review step (dropped/trimmed/renumbered), the input for cutting
  clips/clip_001.mp4, ...  frame-accurate cut clips (input for reframing; clip_NNN matches the approved index)
  cuts.json        padded cut ranges, settings, probed clip info and cache stats for the cut stage
  reframed/clip_001.mp4  vertical clip with audio
  reframes.json    source fingerprints, crop/blur statistics and settings
  captions/clip_001.ass  generated UTF-8 subtitles and optional title
  renders.json     render plan per clip (input fingerprint, output path, settings, encoder), stats, stale removals

work/<video_id>/clips/ and the manifests are reproducible: deleting cuts.json, clips/ or renders.json
re-runs just that stage.

output/<sanitised video title> [<video_id>]/<index>_<sanitised clip title>.mp4   vertical clips
```

- `video_id` is the 11-character YouTube id for URLs, and `<sanitised_stem>_<sha1(absolute_path)[:8]>` for local files (for example `local_test_c05f61ca`).
- Re-running a stage reuses its cached file; `--force` redoes that stage. JSON files are written atomically (temp file + rename), so an interrupted run never leaves a half-written cache file. FFmpeg clip outputs are written to a `.part.mp4` temp file first and renamed when complete.
- Removing a folder under `work/` is always safe: it is only a cache. Deleting `output/` is safe too; `render` re-creates it from the reframed clips.

### transcript.json

```json
{
  "video_id": "8S0FDjFBj8o",
  "language": "en",
  "language_probability": 0.9971,
  "duration": 355.544,
  "model": "small",
  "device": "cuda",
  "compute_type": "int8_float16",
  "word_timestamps": true,
  "vad_filter": true,
  "created_at": "2026-12-20T02:41:47+00:00",
  "segments": [
    {
      "id": 3, "start": 24.32, "end": 29.16,
      "text": "Which is what I, as a speaker at today's conference, have for you all.",
      "words": [
        {"start": 24.32, "end": 25.06, "word": "Which", "probability": 0.9644}
      ]
    }
  ]
}
```

### ranked_clips.json

```json
{
  "video_id": "8S0FDjFBj8o",
  "title": "How to sound smart in your TEDx Talk | Will Stephen | TEDxNewYork",
  "created_at": "2026-12-20T06:02:27+00:00",
  "video_duration": 355.544,
  "settings": {"llm_model": "gemma4:e2b-it-q4_K_M", "max_clips": 8, "min_score": 0.45, "min_gap_seconds": 60.0, "weights": {"llm": 0.5, "heatmap": 0.3, "audio": 0.2}, "...": "..."},
  "stats": {"word_count": 823, "sentence_count": 111, "candidate_count": 27, "llm_candidates": 27, "llm_scored": 27, "llm_reused": 0, "llm_requests": 27, "llm_failed": [], "above_min_score": 9, "selected_count": 2, "heatmap_available": true, "audio_available": true},
  "clips": [
    {
      "index": 1, "candidate_id": "c019", "start": 228.96, "end": 289.02, "duration": 60.06,
      "score": 0.6088, "signals": {"llm": 0.81, "heatmap": 0.1386, "audio": 0.7951},
      "weights_used": {"llm": 0.5, "heatmap": 0.3, "audio": 0.2},
      "llm_scores": {"hook": 8, "standalone": 8, "emotion_or_value": 9, "ending": 7},
      "title": "TED Talk with Nonsense Words", "reason": "The clip effectively showcases ...",
      "text": "...", "speech_density": 0.86, "sentence_start": 60, "sentence_end": 72
    }
  ]
}
```

How the score is built:

- **LLM score**: weighted average of the four 1-10 sub-scores (`llm_weights`), scaled to 0-1.
- **Heatmap score**: mean YouTube most-replayed value inside the window (time-weighted); the signal is skipped when the video has no heatmap.
- **Audio score**: 0.7 x normalised loudness + 0.3 x normalised loudness variation (laughter, raised voices) inside the window; `null`/skipped when no audio could be analysed.
- Final score = weighted sum (`weights`); missing signals are dropped and the remaining weights renormalised (recorded in `weights_used`).
- Selection sorts by score, skips clips below `min_score`, then greedily keeps clips that neither overlap nor sit closer than `min_gap_seconds` to an already selected clip, up to `max_clips`.

### approved_clips.json

Same clip objects as `ranked_clips.json`, after the review step:

- `source` is `"review"` when the table was shown, `"auto"` when review was disabled or skipped.
- Clips are renumbered `index` 1..N in ranked order; `rank_index` keeps the original rank.
- Dropped clips are removed and listed in `dropped` (original rank numbers).
- Trimmed clips get `original_start`, `original_end` and `trim: {start_offset, end_offset}`; `start`/`end`/`duration` hold the trimmed values.
- `stats` records `{selected, approved, dropped, trimmed}`.

### cuts.json

```json
{
  "video_id": "8S0FDjFBj8o",
  "title": "How to sound smart in your TEDx Talk | Will Stephen | TEDxNewYork",
  "source": {"path": "...\\work\\8S0FDjFBj8o\\source.mp4", "size_bytes": 58689494, "mtime_ns": 1797734334218180400},
  "video_duration": 355.544,
  "settings": {"pad_start": 0.2, "pad_end": 0.2, "preset": "veryfast", "crf": 16, "audio_bitrate": "192k"},
  "stats": {"approved": 1, "cut": 1, "reused": 0, "removed_stale": 0},
  "clips": [
    {
      "index": 1, "candidate_id": "c019", "rank_index": 1, "title": "TED Talk with Nonsense Words",
      "start": 230.96, "end": 287.02, "duration": 56.06,
      "cut_start": 230.76, "cut_end": 287.22, "cut_duration": 56.46,
      "path": "clips/clip_001.mp4", "size_bytes": 18867583,
      "probed_duration": 56.473, "width": 1920, "height": 1080,
      "video_codec": "h264", "audio_codec": "aac", "cut_at": "2026-12-20T03:15:55+00:00"
    }
  ]
}
```

### renders.json

```json
{
  "video_id": "8S0FDjFBj8o",
  "title": "How to sound smart in your TEDx Talk | Will Stephen | TEDxNewYork",
  "output_dir": "...\\output\\How to sound smart in your TEDx Talk Will Stephen TEDxNewYork [8S0FDjFBj8o]",
  "settings": {"encoder": "auto", "nvenc_preset": "p5", "nvenc_cq": 23, "x264_preset": "veryfast", "x264_crf": 21, "audio_bitrate": "128k"},
  "stats": {"clips": 1, "planned": 1, "rendered": 1, "reused": 0, "removed_stale": 0, "encoder": "h264_nvenc"},
  "clips": [
    {
      "index": 1, "candidate_id": "c019", "title": "TED Talk with Nonsense Words",
      "output": "...\\output\\...\\1_TED Talk with Nonsense Words.mp4",
      "encoder": "h264_nvenc", "size_bytes": 15252179,
      "duration": 56.473, "width": 1920, "height": 1080,
      "video_codec": "h264", "audio_codec": "aac", "audio_bitrate": "128k",
      "rendered_at": "2026-12-20T03:16:04+00:00",
      "plan": {"candidate_id": "c019", "title": "TED Talk with Nonsense Words", "input": {"path": "...", "size_bytes": 18867583, "mtime_ns": 1797736554983111600}, "output": "...", "settings": {"...": "..."}}
    }
  ],
  "removed_stale": []
}
```

`stats.encoder` is `h264_nvenc`, `libx264` or `mixed` (when the automatic fallback kicked in mid-batch). `plan` is what the cache compares on the next run.

## Tests

```powershell
python -m pytest -q
```

Tests cover the pure-logic parts: config merging/precedence, filename and id sanitising, heatmap normalisation, atomic JSON, FFmpeg argument building, time formatting (milestone 1); sentence building, window generation, loudness scoring, LLM output parsing/validation/cache keys, signal weighting, pre-filtering, overlap/gap selection, cache handling and the scoring stage with a fake Ollama client (milestone 2); drop/trim parsing, trim clamping, ranked table rendering and the interactive review flow with scripted input (milestone 2); NVENC preflight check and file fingerprints (milestone 3); padding/clamping, cut settings, FFmpeg cut arguments, cut-manifest validation, cache reuse/invalidation, stale-clip cleanup, failure cleanup and partial-failure resume for the cut stage (milestone 3); render settings/encoder validation, output naming (illegal characters, Arabic, reserved names, truncation), NVENC/libx264 argument building, `auto` fallback (from the first clip or mid-batch), encoder-only errors, render cache reuse/invalidation, stale-output cleanup with path protection, failure cleanup and resume for the render stage (milestone 3). Coverage also includes reframing, ASS timing, Arabic text, caption cache invalidation and title-only renders. They do not download anything, do not call Ollama, do not run FFmpeg and do not need a GPU.

## Project structure

```
reelcutter/
  main.py                 CLI entry (typer)
  config.yaml             all settings
  requirements.txt
  AGENTS.md               project brief + working notes
  reelcutter/
    __init__.py
    config.py             defaults, deep merge, load_config, CLI overrides   (done)
    utils.py              logging, paths, atomic JSON, FFmpeg/FFprobe, preflight checks  (done)
    download.py           yt-dlp wrapper: media + info + heatmap, local files  (done)
    transcribe.py         faster-whisper -> transcript.json (word timestamps)  (done)
    segments.py           sentences -> candidate windows                      (done)
    audio_energy.py       0.5 s loudness/energy curve + window scores         (done)
    llm.py                Ollama client with JSON schema, parsing, retries     (done)
    score.py              heatmap + LLM + audio -> ranked clips               (done)
    review.py             interactive approval table and trims               (done)
    cut.py                frame-accurate padded FFmpeg cuts -> clips/ + cuts.json  (done)
    reframe.py            16:9 -> 9:16 with face tracking and fallbacks       (done)
    captions.py           words -> styled .ass subtitles with highlighting    (done)
    render.py             final encode: h264_nvenc with libx264 fallback      (done)
  work/                   per-video cache (gitignored)
  output/                 final reels (gitignored)
  tests/                  pytest unit tests
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `FFmpeg not found` | `winget install Gyan.FFmpeg`, open a new terminal, re-run `python main.py preflight`. |
| `Ollama not reachable` | Start Ollama (`ollama serve` or the tray app) and re-run preflight. |
| `CUDA (faster-whisper) WARN` | Install the CUDA wheels (`pip install -r requirements.txt`), or ignore it: transcription falls back to CPU. |
| yt-dlp: "Sign in to confirm you're not a bot" | Set `download.cookies_from_browser` in `config.yaml` (see above). |
| yt-dlp download stalls at 100% for a while | FFmpeg is still merging video + audio into `source.mp4`; wait. |
| First `transcribe` seems stuck at "Loading faster-whisper" | The Whisper model is being downloaded from Hugging Face on first use (~460 MB for `small`). |
| Arabic text looks wrong in the terminal | Terminal font/encoding issue only; `work/<id>/transcript.json` is UTF-8. Use Windows Terminal for display. |
| `No candidate windows of 30-90 s could be built` | The video is shorter than `segments.min_len` (30 s) or has almost no speech. Use a longer video or lower `segments.min_len` in `config.yaml`. |
| `No transcript found` when running `score` | Run `python main.py transcribe <video>` (or `run <url_or_file>`) first. |
| Scoring feels slow | The local model partly runs on the CPU. Keep the default `gemma4:e2b-it-q4_K_M`, lower `scoring.max_llm_candidates`, or reuse cached answers by not passing `--force`. |
| `LLM did not answer within ... s` | Increase `scoring.llm_timeout` (especially for `qwen3.5:latest`, which can need ~2 minutes per clip), or switch to `--llm-model gemma4:e2b-it-q4_K_M`. |
| `model '...' is not installed` | `ollama pull <model>` or pass an installed model with `--llm-model`. `ollama list` shows what is installed. |
| `No approved clips found` when running `cut` | Finish scoring and review first (`python main.py score <video>` or `run`), which writes `approved_clips.json`. |
| `No reframed clips found` when running `render` | Run `python main.py reframe <video>` first. |
| `NVENC (h264_nvenc) WARN` in preflight | Driver/GPU does not expose NVENC to FFmpeg. Rendering automatically uses `libx264`; set `render.encoder: libx264` to skip the NVENC attempt. |
| `h264_nvenc failed` with `render.encoder: nvenc` | Use `--encoder auto` (or `render.encoder: auto`) so a failure falls back to `libx264`. |
| Cut clip deleted or `cuts.json` removed | Re-run `python main.py cut <video>` (cached clips are reused; missing ones are re-cut). |
| Output file is missing after `render` | Run `python main.py render <video>` again; missing or modified outputs are re-encoded automatically. |

## Roadmap

| # | Milestone | Status |
| --- | --- | --- |
| 1 | Skeleton, config, preflight, download + heatmap, transcribe | Done |
| 2 | Candidate windows, scoring (LLM + heatmap + audio), selection, review table | Done |
| 3 | Cut approved clips and render horizontal clips (NVENC + libx264 fallback) | Done |
| 4 | Face-tracking 9:16 reframing with fallbacks | Done |
| 5 | Captions with word highlighting | Done |
| 6 | Final render, polish, README, tests | Done |
