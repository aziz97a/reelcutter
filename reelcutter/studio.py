"""Local studio projects and a single persistent pipeline worker."""

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit
from uuid import uuid4

from . import cut, download, reframe, render, review, score, transcribe
from .captions import PRESETS, caption_style
from .config import Config
from .progress import reporting
from .utils import read_json, run_preflight, write_json


# Approximate shares of work. A stage can finish early on a cache hit.
STAGES = {"Preflight": (1, 3), "Importing": (3, 18), "Transcribing": (18, 38),
          "Scoring": (38, 60), "Cutting": (60, 66), "Reframing": (66, 91),
          "Rendering": (91, 100)}
EDIT_STAGES = {"Preflight": (1, 5), "Cutting": (5, 18),
               "Reframing": (18, 82), "Rendering": (82, 100)}


def percent(stage: str, fraction: float, editing: bool) -> int:
    """Reserve 100% for successful output and manifest completion."""
    start, end = (EDIT_STAGES if editing else STAGES)[stage]
    return min(end - 1, start + int((end - start) * fraction))


class NoMatches(Exception):
    """Scoring completed, but the current cutoff excluded every clip."""


def approve_selection(work: Path, data: dict) -> None:
    """Stop before review and cutting when scoring selected nothing."""
    if data["clips"]:
        review.review(work, data, enabled=False)
        return
    stats = data["stats"]
    best = stats.get("best_score")
    minimum = data["settings"]["min_score"]
    if best is not None and best < minimum and data["settings"]["max_clips"] > 0:
        raise NoMatches(
            f"None of {stats['scored_count']} candidates reached {minimum:.4f}. "
            f"Best score {best:.4f}. You can waive the cutoff for this job only."
        )
    raise ValueError("No clips selected. Check scoring.max_clips and scoring.min_score in config.yaml.")


def video_url(value: str) -> bool:
    """Restrict remote inputs to YouTube video hosts."""
    parsed = urlsplit(value)
    return parsed.scheme in ("http", "https") and parsed.hostname in {
        "youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "music.youtube.com"
    }


def options(cfg: Config, job: dict) -> Config:
    """Apply per-job overrides, preserving the CLI defaults."""
    result = Config(cfg.to_dict(), cfg.project_root)
    preset = job.get("preset", "custom")
    mode = job.get("mode", "auto")
    position = float(job.get("position", 0.5))
    size = job.get("title_size")
    if size is not None and (type(size) is not int or not 24 <= size <= 160):
        raise ValueError("Opening title size must be an integer from 24 to 160.")
    if preset not in PRESETS or mode not in reframe.MODES or not 0 <= position <= 1:
        raise ValueError("Invalid preset, framing mode or crop position.")
    result.apply_overrides({
        "captions.preset": preset, "captions.enabled": job.get("captions", True),
        "render.hook_overlay": job.get("hook", False),
        "render.hook_font_size": size,
        "reframe.mode": mode, "reframe.crop_position": position,
    })
    caption_size = job.get("caption_size")
    if caption_size is not None:
        if type(caption_size) is not int or not 24 <= caption_size <= 160:
            raise ValueError("Caption size must be an integer from 24 to 160.")
        if result.get("render.hook_font_size") is None:
            result.set("render.hook_font_size", caption_style(result)["font_size"])
        result.set("captions.size_override", caption_size)
    if job.get("fast"):
        result.set("scoring.max_llm_candidates", min(16, cfg.get("scoring.max_llm_candidates")))
        result.set("reframe.face_detect_every", max(10, cfg.get("reframe.face_detect_every")))
        result.set("reframe.preset", "ultrafast")
    if job.get("top_three"):
        result.set("scoring.min_score", 0.0)
        result.set("scoring.max_clips", min(3, cfg.get("scoring.max_clips")))
    return result


def library(cfg: Config) -> dict[str, Path]:
    """Discover CLI and studio selections without accepting client paths."""
    found = {}
    for prefix, root in (("cli", cfg.work_dir), ("studio", cfg.work_dir / "studio" / "videos")):
        for path in root.glob("*/approved_clips.json"):
            found[f"{prefix}:{path.parent.name}"] = path.parent
    return found


def preserve_selections(cfg: Config, folder: Path) -> None:
    """Save legacy batch boundaries before another run replaces its manifests."""
    if not all((folder / name).is_file() for name in ("cuts.json", "renders.json")):
        return
    try:
        rendered = read_json(folder / "renders.json")
        job_id = Path(rendered["output_dir"]).parent.name
        if len(job_id) != 32 or not all(c in "0123456789abcdef" for c in job_id):
            return
        path = cfg.work_dir / "studio" / "selections" / (job_id + ".json")
        if path.exists():
            return
        clips = read_json(folder / "cuts.json")["clips"]
        if [c.get("candidate_id") for c in clips] == [c.get("candidate_id") for c in rendered["clips"]]:
            write_json(path, {"project": "studio:" + folder.name, "clips": clips})
    except (KeyError, ValueError, OSError):
        return


def revision(cfg: Config, item: dict, index: int) -> dict:
    """Recover source-based edits from a finished job, never its burned-in pixels."""
    if item["state"] != "Done" or not 0 <= index < len(item["outputs"]):
        raise ValueError("Choose a completed reel.")
    data = item["data"]
    if "project" in data:
        return dict(data)
    snapshot = cfg.work_dir / "studio" / "selections" / (item["id"] + ".json")
    if snapshot.exists():
        selection = read_json(snapshot)
        folder = library(cfg)[selection["project"]]
        clip = selection["clips"][index]
    else:
        # Pre-editor jobs have no snapshot. Verify the output against its manifest.
        output = Path(item["outputs"][index])
        for manifest in (cfg.work_dir / "studio" / "videos").glob("*/renders.json"):
            entries = read_json(manifest)["clips"]
            if index < len(entries) and Path(entries[index]["output"]) == output:
                folder = manifest.parent
                clip = read_json(folder / "cuts.json")["clips"][index]
                if clip.get("candidate_id") == entries[index].get("candidate_id"):
                    break
        else:
            raise ValueError("Original selection unavailable. Choose a source in Clip editor.")
    return {**data, "project": "studio:" + folder.name, "clip": index,
            "start": clip["cut_start"], "end": clip["cut_end"], "title": clip["title"]}


def words(data: dict) -> list[dict]:
    """Flatten the transcript in stable source order for word-level corrections."""
    return [w for segment in data["segments"] for w in segment["words"]]


def edit_project(src: Path, dest: Path, job: dict) -> None:
    """Create a one-clip edit without changing the original transcript or cuts."""
    dl = download.load_download(src)
    approved = cut.load_approved(src)
    clip = dict(approved["clips"][int(job["clip"])])
    a, b = float(job["start"]), float(job["end"])
    if not 0 <= a <= b - 1 or not b <= float(dl.info["duration"]):
        raise ValueError("Keep at least one second within the video.")
    transcript = read_json(src / "transcript.json")
    tokens = words(transcript)
    for index, value in job.get("changes", {}).items():
        if not 0 <= int(index) < len(tokens) or not isinstance(value, str) or len(value) > 250:
            raise ValueError("Invalid caption correction.")
        tokens[int(index)]["word"] = value.strip()
    clip.update(index=1, title=job["title"].strip() or clip["title"], start=a, end=b, duration=b-a)
    write_json(dest / "source.json", {"type": "local", "local_path": str(dl.video_path.resolve())})
    write_json(dest / "info.json", dl.info)
    write_json(dest / "approved_clips.json", {**approved, "clips": [clip]})
    write_json(dest / "transcript.json", transcript)


def execute(cfg: Config, job: dict, progress: Callable[[str], None]) -> list[str]:
    """Run one complete job. All stages, including hardware probes, are serial."""
    root = cfg.work_dir / "studio"
    settings = options(cfg, job)
    settings.set("paths.output_dir", str(cfg.output_dir / "studio" / job["id"]))
    editing = "project" in job
    progress("Preflight")
    if not run_preflight(settings, need_ollama=not editing, need_cuda=not editing, need_nvenc=True):
        raise ValueError("Preflight failed. Check FFmpeg, FFprobe and Ollama in the server terminal.")
    if editing:
        # The same selection can reuse cuts and reframes across caption revisions.
        key = hashlib.sha256(json.dumps([job["project"], job["clip"]]).encode()).hexdigest()
        work = root / "edits" / key
        edit_project(library(cfg)[job["project"]], work, job)
        settings.set("render.pad_start", 0)
        settings.set("render.pad_end", 0)
    else:
        settings.set("paths.work_dir", str(root / "videos"))
        if not settings.get("reframe.model_path") and reframe.default_model_path(cfg).is_file():
            settings.set("reframe.model_path", str(reframe.default_model_path(cfg)))
        progress("Importing")
        source = job["source"]
        if not video_url(source):
            path = root / "uploads" / source
            if path.name != source or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Upload the video again or use a YouTube link.")
            source = str(path)
        cached = None
        if job.get("top_three") and video_url(source):
            for metadata in settings.work_dir.glob("*/source.json"):
                if read_json(metadata).get("url") == source:
                    cached = download.load_download(metadata.parent)
                    break
        work = (cached or download.download(source, settings)).work_dir
        preserve_selections(cfg, work)
        progress("Transcribing")
        transcribe.transcribe(work, settings)
        progress("Scoring")
        ranked = score.score(work, settings)
        approve_selection(work, ranked.data)
    progress("Cutting")
    cuts = cut.cut(work, settings)
    if not editing:
        write_json(root / "selections" / (job["id"] + ".json"),
                   {"project": "studio:" + work.name, "clips": cuts.data["clips"]})
    progress("Reframing")
    reframe.reframe(work, settings)
    progress("Rendering")
    return [str(p) for p in render.render(work, settings).outputs]


class Jobs:
    """Persist pending jobs. Interrupted jobs require an explicit retry."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.path = cfg.work_dir / "studio" / "jobs.json"
        self.lock = threading.Condition()
        self.items = read_json(self.path) if self.path.exists() else []
        for item in self.items:
            if item["state"] == "Running":
                item.update(state="Interrupted")
            elif (item["state"] == "Failed" and "project" not in item["data"]
                  and "approved_clips.json contains 0 clips" in item["detail"]):
                item.update(state="No matches", detail="No clips selected. You can waive the cutoff for this job only.")

    def save(self) -> None:
        write_json(self.path, self.items)
        self.lock.notify_all()

    def add(self, data: dict) -> str:
        options(self.cfg, data)
        ident = uuid4().hex
        with self.lock:
            self.items.append(dict(id=ident, data=data, state="Queued", detail="", outputs=[]))
            self.save()
        return ident

    def change(self, ident: str, action: str) -> None:
        with self.lock:
            item = next(i for i in self.items if i["id"] == ident)
            if action == "cancel" and item["state"] == "Queued":
                item.update(state="Cancelled")
            elif action == "top_three" and item["state"] == "No matches":
                item["data"]["top_three"] = True
                item.update(state="Queued", detail="", percent=0)
            elif action == "retry" and item["state"] in ("Failed", "Interrupted", "Cancelled", "No matches"):
                item.update(state="Queued", detail="", percent=0)
            else:
                raise ValueError("Job status changed. Refresh the queue.")
            self.save()

    def run(self) -> None:
        while True:
            with self.lock:
                self.lock.wait_for(lambda: any(i["state"] == "Queued" for i in self.items))
                item = next(i for i in self.items if i["state"] == "Queued")
                item.update(state="Running", detail="Starting", percent=0)
                self.save()
            editing = "project" in item["data"]

            def progress(stage: str) -> None:
                with self.lock:
                    item.update(detail=stage, percent=percent(stage, 0, editing))
                    self.save()

            def advance(fraction: float) -> None:
                # Keep frequent frame/byte notifications in memory. Separate
                # download streams and GPU retries must never rewind the bar.
                with self.lock:
                    item["percent"] = max(item["percent"], percent(item["detail"], fraction, editing))

            started = time.monotonic()
            try:
                with reporting(advance):
                    paths = execute(self.cfg, {**item["data"], "id": item["id"]}, progress)
                result = dict(state="Done", outputs=paths, percent=100, detail=f"{time.monotonic()-started:.1f}s")
            except NoMatches as exc:
                result = dict(state="No matches", detail=str(exc))
            except Exception as exc:
                result = dict(state="Failed", detail=f"{exc} {getattr(exc, 'hint', '') or ''}".strip())
            with self.lock:
                item.update(result)
                self.save()
