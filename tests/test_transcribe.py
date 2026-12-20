"""Regression checks for transcription cache and GPU fallback."""
import sys
from types import SimpleNamespace

from reelcutter import transcribe as stage
from reelcutter.config import Config


def test_cache_and_fallback(tmp_path, monkeypatch):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"initial")
    cfg = Config({"transcribe": {"device": "cuda"}}, tmp_path)
    attempts = []
    monkeypatch.setattr(stage, "load_download", lambda _: SimpleNamespace(video_path=source))
    monkeypatch.setattr(stage, "extract_audio", lambda src, wav, force: wav)
    monkeypatch.setattr(stage, "prepare_cuda_dlls", lambda: [])
    monkeypatch.setattr(stage, "free_memory", lambda: None)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=object))

    def fake(model_cls, model, device, compute, *args, **kwargs):
        attempts.append((device, compute))
        if device == "cuda":
            raise RuntimeError("no VRAM")
        return dict(device=device, compute_type=compute, language="en",
                    language_probability=1.0, duration=2, segments=[])

    monkeypatch.setattr(stage, "_transcribe_with_model", fake)
    assert not stage.transcribe(tmp_path, cfg).cached
    assert stage.transcribe(tmp_path, cfg).cached
    assert attempts == [("cuda", "int8_float16"), ("cpu", "int8")]
    cfg.set("transcribe.model", "medium")
    assert not stage.transcribe(tmp_path, cfg).cached
    assert not stage.transcribe(tmp_path, cfg, language="ar").cached
    source.write_bytes(b"replacement")
    assert not stage.transcribe(tmp_path, cfg, language="ar").cached
    assert not stage.transcribe(tmp_path, cfg, language="ar", force=True).cached
