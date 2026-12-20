"""Stage 8: generate UTF-8 libass scripts on the padded clip timeline."""

import hashlib
import math
import re
from pathlib import Path
from typing import Any, Iterator

from .config import Config
from .utils import StageError, file_signature, read_json

Word = tuple[int, int, str]

PRESETS = {
    "custom": {},
    "neon": {"font": "Arial Black", "highlight_color": "&H00B0FF63", "outline": 6},
    "minimal": {"font": "Calibri", "font_size": 62, "words_per_line": 4,
                "highlight_color": "&H00FFE28A", "outline": 3},
    "punch": {"font": "Impact", "font_size": 86, "words_per_line": 2,
              "highlight_color": "&H00845CFF", "uppercase": True},
}


def caption_style(cfg: Config) -> dict[str, Any]:
    """Resolve a named preset without changing the user's configuration."""
    style = cfg.section("captions")
    preset = style.get("preset", "custom")
    if preset not in PRESETS:
        raise ValueError(f"Unknown captions.preset: {preset}")
    resolved = {**style, **PRESETS[preset]}
    if style.get("size_override") is not None:
        resolved["font_size"] = style["size_override"]
    return resolved


def ass_time(seconds: float) -> str:
    """Round once before splitting to carry centiseconds across minutes."""
    minutes, ticks = divmod(max(0, round(seconds * 100)), 6000)
    return f"{minutes // 60}:{minutes % 60:02}:{ticks // 100:02}.{ticks % 100:02}"


def _plain(text: str) -> str:
    """Keep transcript and model text out of ASS override syntax."""
    return " ".join(text.split()).translate(str.maketrans("\\{}", "＼｛｝"))


def _lines(words: list[Word], count: int, limit: int) -> Iterator[list[Word]]:
    line: list[Word] = []
    for word in words:
        if line and (len(line) >= count or word[0] - line[-1][1] > 70
                     or sum(len(w[2]) + 1 for w in line) + len(word[2]) > limit):
            yield line
            line = []
        line.append(word)
    if line:
        yield line


def build_ass(segments: list[dict], start: float, end: float, cfg: Config,
              title: str = "") -> str:
    """Build a fixed design canvas, scaled by libass to the actual video."""
    c = caption_style(cfg)
    for key in ("primary_color", "highlight_color", "outline_color"):
        if not re.fullmatch(r"&H[0-9A-Fa-f]{8}", str(c[key])):
            raise ValueError(f"captions.{key} must use &HAABBGGRR")
    for key in ("font", "arabic_font"):
        if not re.fullmatch(r"[^,\r\n]+", c[key]):
            raise ValueError(f"Invalid captions.{key}")
    for key, low, high in (("words_per_line", 2, 4), ("max_line_chars", 1, 200),
                           ("font_size", 1, 300), ("margin_h", 0, 530),
                           ("margin_v", 0, 1800), ("outline", 0, 50), ("shadow", 0, 50)):
        if type(c[key]) is not int or not low <= c[key] <= high:
            raise ValueError(f"captions.{key} must be an integer in {low}..{high}")
    if not (0 <= start < end and math.isfinite(end)):
        raise ValueError("Invalid padded cut range")
    words = []
    duration = round((end - start) * 100)
    for segment in segments:
        for word in segment["words"]:
            a = max(0, round((word["start"] - start) * 100))
            b = min(duration, round((word["end"] - start) * 100))
            text = _plain(word["word"])
            if a < b and text:
                words.append((a, b, text.upper() if c["uppercase"] else text))
    rows = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920",
        "ScaledBorderAndShadow: yes", "WrapStyle: 0", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
    ]
    for name, font in (("Latin", c["font"]), ("Arabic", c["arabic_font"])):
        # libass encoding -1 resolves bidi across colour override boundaries.
        encoding = -1 if name == "Arabic" else 1
        rows.append(
            f"Style: {name},{font},{c['font_size']},{c['primary_color']},{c['highlight_color']},"
            f"{c['outline_color']},&H80000000,-1,0,0,0,100,100,0,0,1,{c['outline']},"
            f"{c['shadow']},2,{c['margin_h']},{c['margin_h']},{c['margin_v']},{encoding}"
        )
    rows.extend(["", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"])

    def event(a: int, b: int, text: str, margin: int = 0) -> None:
        style = "Arabic" if re.search(r"[\u0600-\u06ff]", text) else "Latin"
        rows.append(f"Dialogue: 0,{ass_time(a/100)},{ass_time(b/100)},{style},,0,0,{margin},,{text}")

    color = c["highlight_color"]
    mark = rf"{{\1c&H{color[4:]}&\1a&H{color[2:4]}&}}"
    if c.get("preset") == "punch":
        mark += r"{\u1}"
    words.sort(key=lambda w: w[0])
    for i in range(len(words) - 1):
        a, b, text = words[i]
        words[i] = (a, min(b, words[i + 1][0]), text)
    for line in _lines(words, c["words_per_line"], c["max_line_chars"]):
        plain = " ".join(w[2] for w in line)
        for i, (a, b, _) in enumerate(line):
            if i and line[i - 1][1] < a:
                event(line[i - 1][1], a, plain)
            if b > a:
                event(a, b, " ".join(mark + w[2] + r"{\r}" if i == j else w[2]
                                     for j, w in enumerate(line)))
    if title:
        seconds = float(cfg.get("render.hook_seconds"))
        if not math.isfinite(seconds) or seconds < 0.01:
            raise ValueError("render.hook_seconds must be at least 0.01")
        size = cfg.get("render.hook_font_size")
        if size is not None and (type(size) is not int or not 24 <= size <= 160):
            raise ValueError("render.hook_font_size must be an integer from 24 to 160")
        tag = r"{\an8}" if size is None else rf"{{\an8\fs{size}}}"
        event(0, min(duration, round(seconds * 100)), tag + _plain(title), margin=100)
    return "\n".join(rows) + "\n"


def prepare_overlays(work: Path, clips: list[dict], cfg: Config, force: bool) -> dict[int, tuple[Path, str]]:
    """Match existing reframe manifests to their cuts and fingerprint actual dialogue."""
    enabled = cfg.get("captions.enabled")
    hook = cfg.get("render.hook_overlay")
    if not enabled and not hook:
        return {}
    result = {}
    try:
        segments = read_json(work / "transcript.json")["segments"] if enabled else []
        cuts = {}
        if enabled and any("cut_start" not in clip for clip in clips):
            cuts = {int(c["index"]): c for c in read_json(work / "cuts.json")["clips"]}
        for pos, clip in enumerate(clips, 1):
            index = int(clip.get("index") or pos)
            if enabled:
                cut = clip if "cut_start" in clip else cuts[index]
                if cut is not clip and (cut.get("candidate_id") != clip.get("candidate_id") or
                        clip.get("source") != file_signature(work / cut["path"])):
                    raise ValueError(f"Cut and reframe disagree for clip {index}")
                start, end = cut["cut_start"], cut["cut_end"]
            else:
                start, end = 0, clip["duration"]
            script = build_ass(segments, start, end, cfg, clip.get("title") if hook else "")
            if "Dialogue:" not in script:
                continue
            data = script.encode("utf-8")
            path = work / "captions" / f"clip_{index:03d}.ass"
            path.parent.mkdir(exist_ok=True)
            if force or not path.exists() or path.read_bytes() != data:
                temp = path.with_suffix(".ass.tmp")
                temp.write_bytes(data)
                temp.replace(path)
            result[index] = (path, hashlib.sha256(data).hexdigest())
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise StageError("captions", f"Cannot prepare subtitles: {exc}",
                         hint="Check caption settings, transcript.json and cuts.json. Reframe after changing cuts, or use --no-captions.") from exc
    return result
