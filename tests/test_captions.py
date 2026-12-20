"""Caption timing, layout and validation without FFmpeg."""

from pathlib import Path

import pytest

from reelcutter.captions import ass_time, build_ass, prepare_overlays
from reelcutter.config import Config, DEFAULTS
from reelcutter.utils import StageError


@pytest.mark.parametrize("seconds,expected", [
    (-1, "0:00:00.00"), (0.129, "0:00:00.13"), (59.999, "0:01:00.00"),
    (3599.999, "1:00:00.00"), (36000, "10:00:00.00"),
])
def test_ass_time(seconds, expected):
    assert ass_time(seconds) == expected


def script(*words, **options):
    cfg = Config(DEFAULTS, Path.cwd())
    cfg.apply_overrides(options)
    segments = [{"words": [dict(start=a, end=b, word=t) for a, b, t in words]}]
    return build_ass(segments, 10, 13, cfg)


def test_clamp_pause_and_highlighting():
    text = script((8, 9, "outside"), (9, 10.5, "A"), (10.6, 11, "B"), (12, 15, "C"))
    assert "outside" not in text
    assert text.count("Dialogue:") == 4
    assert r"}A{\r} B" in text and r"A {\1c" in text
    assert "0:00:00.50,0:00:00.60,Latin,,0,0,0,,A B" in text
    assert "0:00:02.00,0:00:03.00" in text


def test_arabic_and_literal_tags():
    text = script((10, 11, "مرحبا"), (11, 12, r"بكم{\pos(1,2)}"))
    assert "Style: Arabic,Segoe UI" in text
    assert text.count(",Arabic,,") == 2
    assert r"\pos" not in text
    assert text.index("مرحبا") < text.index("بكم")


def test_length_and_uppercase():
    text = script((10, 11, "one"), (11, 12, "two"),
                  **{"captions.max_line_chars": 5, "captions.uppercase": True})
    assert text.count("ONE") == text.count("TWO") == 1


@pytest.mark.parametrize("key,value", [("highlight_color", "red"), ("words_per_line", 5),
                                       ("font", "a,b"), ("margin_v", -1)])
def test_invalid_style(key, value):
    with pytest.raises(ValueError):
        script(**{"captions." + key: value})


def test_missing_transcript_and_independent_hook(tmp_path):
    cfg = Config(DEFAULTS, tmp_path)
    clips = [{"index": 1, "title": "Short", "duration": 1.2}]
    with pytest.raises(StageError, match="transcript"):
        prepare_overlays(tmp_path, clips, cfg, False)
    cfg.set("captions.enabled", False)
    assert prepare_overlays(tmp_path, clips, cfg, False) == {}
    cfg.set("render.hook_overlay", True)
    path, _ = prepare_overlays(tmp_path, clips, cfg, False)[1]
    assert "0:00:01.20" in path.read_text(encoding="utf-8")
