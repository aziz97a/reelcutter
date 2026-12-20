"""Studio integration boundaries without downloads, GPU or browser."""
from pathlib import Path

import pytest

from reelcutter import studio
from reelcutter.progress import clip_progress, report, reporting
from reelcutter.captions import build_ass
from reelcutter.config import load_config
from reelcutter.reframe import crop_geometry, fixed_crop
from reelcutter.utils import read_json, write_json
from studio import byte_range


@pytest.fixture
def cfg(tmp_path):
    return load_config(project_root=tmp_path)


@pytest.mark.parametrize("value,start,end", [
    ("", 0, 99), ("bytes=2-9", 2, 9), ("bytes=30-", 30, 99),
    ("bytes=-20", 80, 99), ("bytes=0-120", 0, 99),
])
def test_video_ranges(value, start, end):
    assert byte_range(value, 100) == (start, end)


@pytest.mark.parametrize("value", ["bytes=100-", "bytes=-0", "bytes=-", "bytes=5-4", "bytes=1-2,4-5"])
def test_bad_ranges(value):
    with pytest.raises(ValueError):
        byte_range(value, 100)


def test_only_youtube():
    assert studio.video_url("https://youtu.be/test")
    assert not studio.video_url("http://youtube.com.example.org/video")
    assert not studio.video_url("file:///a.mp4")


def test_fast_mode(cfg):
    original = cfg.to_dict()
    settings = studio.options(cfg, {"fast": True})
    assert settings.get("scoring.max_llm_candidates") == 16
    assert settings.get("reframe.face_detect_every") == 10
    assert settings.get("reframe.preset") == "ultrafast"
    assert cfg.to_dict() == original


@pytest.mark.parametrize("editing", [True, False])
def test_progress_reserves_completion(editing):
    stages = studio.EDIT_STAGES if editing else studio.STAGES
    values = [studio.percent(stage, fraction, editing)
              for stage in stages for fraction in (0, .5, 1)]
    assert values == sorted(values)
    assert values[0] == 1 and values[-1] == 99


def test_frame_progress_is_scoped_to_each_clip():
    fractions = []
    with reporting(fractions.append):
        with clip_progress(0, 2):
            report(5, 10)
        with clip_progress(1, 2):
            report(5, 10)
    report(1, 1)
    assert fractions == [.25, .5, .75, 1]


def test_opening_title_size_independent_of_captions(cfg):
    settings = studio.options(cfg, {"hook": True, "title_size": 112, "preset": "minimal"})
    segment = {"words": [{"word": "Hello", "start": 0, "end": 1}]}
    text = build_ass([segment], 0, 3, settings, "Title")
    assert r"{\an8\fs112}Title" in text
    assert "Style: Latin,Calibri,62," in text
    assert text.count(r"\fs112") == 1
    assert cfg.get("render.hook_font_size") is None


@pytest.mark.parametrize("size", [23, 161, True, 42.5, "72"])
def test_invalid_title_size(cfg, size):
    with pytest.raises(ValueError, match="title size"):
        studio.options(cfg, {"title_size":size})


@pytest.mark.parametrize("preset,default", [("minimal", 62), ("punch", 86), ("custom", 72)])
def test_caption_resize_keeps_title_size(cfg, preset, default):
    settings = studio.options(cfg, {"caption_size": 104, "preset": preset})
    script = build_ass([], 0, 4, settings, "Title")
    assert ",104," in script
    assert rf"{{\an8\fs{default}}}Title" in script
    assert cfg.get("captions.size_override") is None


def test_revision_preserves_job_and_reopens_second_edit(cfg):
    data = dict(project="cli:source", clip=2, changes={"4": "fixed"}, title="New",
                start=2, end=9, caption_size=88, title_size=45, position=.25)
    item = dict(state="Done", data=data, outputs=["first.mp4"])
    revised = studio.revision(cfg, item, 0)
    revised["caption_size"] = 52
    assert item["data"]["caption_size"] == 88
    newer = studio.revision(cfg, dict(item, data=revised), 0)
    assert newer == {**data, "caption_size": 52}
    with pytest.raises(ValueError):
        studio.revision(cfg, item, -1)


def test_old_batch_keeps_original_cut(cfg):
    folder = cfg.work_dir / "studio" / "videos" / "id"
    ident = "a" * 32
    output = cfg.output_dir / "studio" / ident / "title"
    write_json(folder/"approved_clips.json", {"clips":[]})
    write_json(folder/"renders.json", dict(output_dir=str(output), clips=[dict(candidate_id="c")]))
    write_json(folder/"cuts.json", {"clips":[dict(candidate_id="c", cut_start=3, cut_end=15, title="First")]})
    studio.preserve_selections(cfg, folder)
    write_json(folder/"cuts.json", {"clips":[]})
    item = dict(id=ident, state="Done", data={"preset":"neon"}, outputs=["first.mp4"])
    saved = studio.revision(cfg, item, 0)
    assert saved == dict(project="studio:id", clip=0, start=3, end=15, title="First", preset="neon")


@pytest.mark.parametrize("preset,marker", [
    ("custom", "00D7FF"), ("neon", "B0FF63"), ("minimal", "FFE28A"), ("punch", r"{\u1}"),
])
def test_preset(cfg, preset, marker):
    settings = studio.options(cfg, {"preset": preset})
    text = build_ass([{"words": [{"word": "Hello", "start": 1, "end": 2}]}], 0, 3, settings)
    assert marker in text


@pytest.mark.parametrize("w,h", [(1920,1080),(500,1600)])
def test_fixed_crop(w, h):
    geometry = crop_geometry(w, h, 1080, 1920)
    _, x, y = fixed_crop(geometry, 1).state_at(0)
    assert x + geometry.crop_w/2 == w
    assert y + geometry.crop_h/2 == h


def test_persistence_and_retry(cfg):
    jobs = studio.Jobs(cfg)
    ident = jobs.add({"source":"https://youtu.be/test"})
    jobs.change(ident, "cancel")
    jobs = studio.Jobs(cfg)
    assert jobs.items[0]["state"] == "Cancelled"
    jobs.change(ident, "retry")
    assert jobs.items[0]["state"] == "Queued"
    with jobs.lock:
        jobs.items[0]["state"] = "Running"
        jobs.save()
    assert studio.Jobs(cfg).items[0]["state"] == "Interrupted"


def test_no_matches_keeps_previous_approval(tmp_path):
    path = tmp_path / "approved_clips.json"
    write_json(path, {"clips": [{"title": "Original"}]})
    data = {"clips": [], "settings": {"min_score": .45, "max_clips": 8},
            "stats": {"best_score": .3691, "scored_count": 39}}
    with pytest.raises(studio.NoMatches, match="39 candidates.*0.4500.*0.3691"):
        studio.approve_selection(tmp_path, data)
    assert read_json(path)["clips"][0]["title"] == "Original"
    data["settings"]["max_clips"] = 0
    with pytest.raises(ValueError, match="max_clips"):
        studio.approve_selection(tmp_path, data)


def test_legacy_empty_job_requires_explicit_opt_in(cfg):
    jobs = studio.Jobs(cfg)
    ident = jobs.add({"source": "https://youtu.be/test"})
    with jobs.lock:
        jobs.items[0].update(state="Failed", detail="approved_clips.json contains 0 clips")
        jobs.save()
    jobs = studio.Jobs(cfg)
    assert jobs.items[0]["state"] == "No matches"
    assert studio.options(cfg, jobs.items[0]["data"]).get("scoring.min_score") == .45
    jobs.change(ident, "top_three")
    item = studio.Jobs(cfg).items[0]
    assert item["state"] == "Queued"
    settings = studio.options(cfg, item["data"])
    assert settings.get("scoring.max_clips") == 3
    assert settings.get("scoring.min_score") == 0
    assert settings.get("scoring.min_gap_seconds") == cfg.get("scoring.min_gap_seconds")
    assert cfg.get("scoring.min_score") == .45
    with pytest.raises(ValueError):
        jobs.change(ident, "top_three")


def test_isolated_edit(cfg):
    src = cfg.work_dir / "sample"
    dest = cfg.work_dir / "studio" / "edits" / "test"
    write_json(src/"info.json", {"id":"sample", "duration":30})
    (src/"source.mp4").write_bytes(b"video")
    write_json(src/"approved_clips.json", {"clips":[{"start":1, "end":22, "title":"First"}]})
    transcript = {"segments":[{"words":[{"start":4,"end":5,"word":"Hi"}]}]}
    write_json(src/"transcript.json", transcript)
    assert studio.library(cfg)["cli:sample"] == src
    job = dict(clip=0, start=3, end=10, title="Edit", changes={"0":"Hello"})
    studio.edit_project(src, dest, job)
    assert read_json(src/"transcript.json") == transcript
    assert studio.words(read_json(dest/"transcript.json"))[0]["word"] == "Hello"
    assert read_json(dest/"approved_clips.json")["clips"][0]["duration"] == 7
    with pytest.raises(ValueError):
        studio.edit_project(src, dest, {**job,"end":35})
