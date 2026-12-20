"""Unit tests for reelcutter.llm (parsing, validation, client, retries)."""

from __future__ import annotations

import json
from typing import Any

import pytest
import requests

from reelcutter.llm import (
    LLM_SUBSCORES,
    PROMPT_VERSION,
    SCORE_SCHEMA,
    SYSTEM_PROMPT,
    LLMError,
    LLMFormatError,
    OllamaClient,
    build_score_messages,
    clean_reason,
    clean_title,
    combine_llm_scores,
    parse_json_object,
    score_cache_key,
    score_clip_with_retries,
    strip_thinking,
    text_hash,
    truncate_words,
    validate_score_payload,
)

THINK_OPEN = "<" + "think" + ">"
THINK_CLOSE = "<" + "/" + "think" + ">"

VALID_ANSWER = json.dumps(
    {"hook": 8, "standalone": 7, "emotion_or_value": 9, "ending": 6, "title": "Great moment", "reason": "Strong hook."}
)
DEFAULT_WEIGHTS = {"hook": 0.35, "standalone": 0.25, "emotion_or_value": 0.25, "ending": 0.15}


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, *, json_error: bool = False, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        if self._json_error:
            raise ValueError("not json")
        return self._payload


class FakeSession:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str, Any, Any]] = []
        self.trust_env = True

    def _next(self, method: str, url: str, body: Any, timeout: Any) -> FakeResponse:
        self.calls.append((method, url, body, timeout))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def get(self, url: str, timeout: Any = None) -> FakeResponse:
        return self._next("GET", url, None, timeout)

    def post(self, url: str, json: Any = None, timeout: Any = None) -> FakeResponse:
        return self._next("POST", url, json, timeout)


class FakeChatClient:
    """Minimal stand-in for OllamaClient used by score_clip_with_retries tests."""

    def __init__(self, answers: list[Any]) -> None:
        self.answers = list(answers)
        self.calls: list[dict[str, Any]] = []

    def chat_json(self, model: str, messages: Any, **kwargs: Any) -> str:
        self.calls.append({"model": model, "messages": messages, **kwargs})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class TestTextHelpers:
    def test_truncate_words(self) -> None:
        assert truncate_words("one two three four", 2) == "one two"
        assert truncate_words("one two", 5) == "one two"
        assert truncate_words("  one   two  ", 0) == "one two"
        assert truncate_words("", 3) == ""

    def test_clean_title(self) -> None:
        assert clean_title('  "A great hook!"  ') == "A great hook!"
        assert clean_title("one two three four five", 3) == "one two three"
        assert clean_title("Title...", 8) == "Title"
        assert clean_title(None) == ""
        assert clean_title("«مرحبا بالعالم»", 8) == "مرحبا بالعالم"

    def test_clean_reason(self) -> None:
        assert clean_reason('  "Strong   hook.\n  Useful."  ') == "Strong hook. Useful."
        assert clean_reason(None) == ""
        long = clean_reason("x" * 400)
        assert len(long) == 301 and long.endswith("…")


class TestThinkingAndParsing:
    def test_strip_thinking_removes_blocks(self) -> None:
        text = f"{THINK_OPEN}let me think...{THINK_CLOSE}\n{{\"a\": 1}}"
        assert strip_thinking(text) == '{"a": 1}'

    def test_strip_thinking_handles_dangling_tags_and_case(self) -> None:
        assert strip_thinking(f"answer {THINK_OPEN} unfinished reasoning") == "answer"
        assert strip_thinking(f"{THINK_OPEN}hidden{THINK_CLOSE}") == ""
        assert strip_thinking(f"<THINK>upper</THINK>visible") == "visible"

    def test_strip_thinking_leaves_plain_text(self) -> None:
        assert strip_thinking('{"hook": 5}') == '{"hook": 5}'
        assert strip_thinking("") == ""

    def test_parse_plain_fenced_and_noisy_json(self) -> None:
        assert parse_json_object('{"hook": 5}') == {"hook": 5}
        assert parse_json_object('```json\n{"hook": 5}\n```') == {"hook": 5}
        assert parse_json_object('Here you go:\n{"hook": 5}\nDone.') == {"hook": 5}
        assert parse_json_object(f"{THINK_OPEN}hmm{THINK_CLOSE}\n{{\"hook\": 5}}") == {"hook": 5}

    @pytest.mark.parametrize("answer", ["no json here", "[1, 2, 3]", "", '{"broken": ', "```\nnull\n```"])
    def test_parse_invalid_raises_format_error(self, answer: str) -> None:
        with pytest.raises(LLMFormatError):
            parse_json_object(answer)


class TestValidateScorePayload:
    def test_valid_payload(self) -> None:
        payload = validate_score_payload(json.loads(VALID_ANSWER))
        assert payload["scores"] == {"hook": 8, "standalone": 7, "emotion_or_value": 9, "ending": 6}
        assert payload["title"] == "Great moment"
        assert payload["reason"] == "Strong hook."

    def test_clamps_rounds_and_coerces(self) -> None:
        payload = validate_score_payload({"hook": 12, "standalone": 0, "emotion_or_value": "7.6", "ending": 4.4})
        assert payload["scores"] == {"hook": 10, "standalone": 1, "emotion_or_value": 8, "ending": 4}
        assert payload["title"] == "" and payload["reason"] == ""

    def test_title_is_capped(self) -> None:
        raw = dict(json.loads(VALID_ANSWER))
        raw["title"] = "one two three four five six"
        assert validate_score_payload(raw, max_title_words=3)["title"] == "one two three"

    @pytest.mark.parametrize("bad_value", [True, False, "high", None, float("nan"), float("inf")])
    def test_rejects_bad_numbers(self, bad_value: Any) -> None:
        raw = dict(json.loads(VALID_ANSWER))
        raw["hook"] = bad_value
        with pytest.raises(LLMFormatError):
            validate_score_payload(raw)

    def test_rejects_missing_score(self) -> None:
        raw = dict(json.loads(VALID_ANSWER))
        del raw["ending"]
        with pytest.raises(LLMFormatError, match="ending"):
            validate_score_payload(raw)


class TestCombineLlmScores:
    def test_weighted_combination(self) -> None:
        scores = {"hook": 8, "standalone": 6, "emotion_or_value": 4, "ending": 2}
        assert combine_llm_scores(scores, DEFAULT_WEIGHTS) == pytest.approx(0.56)

    def test_missing_subscore_renormalises_weights(self) -> None:
        scores = {"hook": 8, "standalone": 6, "emotion_or_value": 4}
        assert combine_llm_scores(scores, DEFAULT_WEIGHTS) == pytest.approx(0.6235)

    def test_zero_weights_fall_back_to_uniform_mean(self) -> None:
        scores = {"hook": 8, "standalone": 6, "emotion_or_value": 4, "ending": 2}
        assert combine_llm_scores(scores, {}) == pytest.approx(0.5)
        assert combine_llm_scores(scores, {name: 0 for name in LLM_SUBSCORES}) == pytest.approx(0.5)

    def test_bounds_and_empty(self) -> None:
        assert combine_llm_scores({"hook": 20}, DEFAULT_WEIGHTS) == 1.0
        assert combine_llm_scores({}, DEFAULT_WEIGHTS) == 0.0


class TestCacheKeysAndMessages:
    def test_cache_key_depends_on_model_and_text(self) -> None:
        key = score_cache_key("gemma4:e2b-it-q4_K_M", "some text")
        assert key == score_cache_key("gemma4:e2b-it-q4_K_M", "some text")
        assert key != score_cache_key("qwen3.5:latest", "some text")
        assert key != score_cache_key("gemma4:e2b-it-q4_K_M", "other text")
        assert len(key) == 40

    def test_cache_key_changes_with_prompt_version(self, monkeypatch: pytest.MonkeyPatch) -> None:
        key = score_cache_key("m", "some text")
        assert PROMPT_VERSION == "score-v1"
        monkeypatch.setattr("reelcutter.llm.PROMPT_VERSION", "score-v2")
        assert score_cache_key("m", "some text") != key

    def test_text_hash_ignores_surrounding_whitespace(self) -> None:
        assert text_hash("  hello  ") == text_hash("hello")
        assert text_hash("hello world") != text_hash("helloworld")

    def test_build_score_messages(self) -> None:
        messages = build_score_messages({"id": "c001", "start": 60.0, "end": 120.0, "text": "Hello there. General Kenobi."})
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[0]["content"] == SYSTEM_PROMPT
        user = messages[1]["content"]
        assert "Hello there. General Kenobi." in user
        assert "duration 60 s" in user
        assert "Score this clip now." in user


class TestOllamaClient:
    def test_list_models_and_model_available(self) -> None:
        session = FakeSession([FakeResponse(payload={"models": [{"name": "gemma4:e2b-it-q4_K_M"}, {"name": "qwen3.5:latest"}]})])
        client = OllamaClient("http://localhost:11434/", session=session)
        assert client.list_models() == ["gemma4:e2b-it-q4_K_M", "qwen3.5:latest"]
        method, url, _, timeout = session.calls[0]
        assert method == "GET" and url == "http://localhost:11434/api/tags" and timeout == 10.0

    def test_model_available_matches_tags(self) -> None:
        payload = {"models": [{"name": "gemma4:e2b-it-q4_K_M"}, {"name": "qwen3.5:latest"}]}
        client = OllamaClient(session=FakeSession([FakeResponse(payload=payload), FakeResponse(payload=payload), FakeResponse(payload=payload)]))
        assert client.model_available("gemma4:e2b-it-q4_K_M") is True
        assert client.model_available("qwen3.5") is True
        assert client.model_available("missing:latest") is False

    def test_list_models_failures_raise_llm_error(self) -> None:
        with pytest.raises(LLMError, match="Cannot reach Ollama"):
            OllamaClient(session=FakeSession([requests.ConnectionError("refused")])).list_models()
        with pytest.raises(LLMError, match="HTTP 500"):
            OllamaClient(session=FakeSession([FakeResponse(status_code=500, text="oops")])).list_models()

    def test_chat_json_sends_expected_body(self) -> None:
        session = FakeSession([FakeResponse(payload={"message": {"role": "assistant", "content": '{"hook": 5}'}})])
        client = OllamaClient(session=session, keep_alive="15m", think=False)
        content = client.chat_json(
            "gemma4:e2b-it-q4_K_M",
            [{"role": "user", "content": "hi"}],
            schema=SCORE_SCHEMA,
            temperature=0.1,
            num_ctx=2048,
            num_predict=100,
        )
        assert content == '{"hook": 5}'
        method, url, body, timeout = session.calls[0]
        assert method == "POST" and url == "http://localhost:11434/api/chat"
        assert body["model"] == "gemma4:e2b-it-q4_K_M"
        assert body["messages"] == [{"role": "user", "content": "hi"}]
        assert body["stream"] is False
        assert body["format"] == SCORE_SCHEMA
        assert body["options"] == {"temperature": 0.1, "num_ctx": 2048, "num_predict": 100}
        assert body["keep_alive"] == "15m"
        assert body["think"] is False

    def test_chat_json_defaults_to_json_format(self) -> None:
        session = FakeSession([FakeResponse(payload={"message": {"content": "{}"}})])
        client = OllamaClient(session=session)
        client.chat_json("m", [{"role": "user", "content": "x"}])
        assert session.calls[0][2]["format"] == "json"

    def test_chat_json_errors(self) -> None:
        with pytest.raises(LLMError, match="did not answer within"):
            OllamaClient(session=FakeSession([requests.Timeout("slow")]), timeout=12).chat_json("m", [])
        with pytest.raises(LLMError, match="Cannot reach Ollama"):
            OllamaClient(session=FakeSession([requests.ConnectionError("refused")])).chat_json("m", [])
        with pytest.raises(LLMError, match="boom"):
            OllamaClient(session=FakeSession([FakeResponse(status_code=400, payload={"error": "boom"})])).chat_json("m", [])
        with pytest.raises(LLMFormatError, match="non-JSON"):
            OllamaClient(session=FakeSession([FakeResponse(json_error=True, text="<html>")])).chat_json("m", [])
        with pytest.raises(LLMFormatError, match="empty"):
            OllamaClient(session=FakeSession([FakeResponse(payload={"message": {"content": "  "}})])).chat_json("m", [])

    def test_unload(self) -> None:
        session = FakeSession([FakeResponse(payload={"done": True})])
        client = OllamaClient(session=session)
        assert client.unload("gemma4:e2b-it-q4_K_M") is True
        method, url, body, _ = session.calls[0]
        assert method == "POST" and url == "http://localhost:11434/api/generate"
        assert body == {"model": "gemma4:e2b-it-q4_K_M", "keep_alive": 0}

    def test_unload_never_raises(self) -> None:
        client = OllamaClient(session=FakeSession([requests.ConnectionError("gone")]))
        assert client.unload("m") is False
        assert OllamaClient(session=FakeSession([FakeResponse(status_code=500)])).unload("m") is False


class TestScoreClipWithRetries:
    def _candidate(self) -> dict[str, Any]:
        return {"id": "c001", "start": 0.0, "end": 60.0, "text": "A great story. It ends well."}

    def test_valid_first_answer(self) -> None:
        client = FakeChatClient([VALID_ANSWER])
        validated, attempts = score_clip_with_retries(client, "m", self._candidate())
        assert attempts == 1
        assert validated["scores"]["hook"] == 8
        assert client.calls[0]["schema"] == SCORE_SCHEMA
        assert client.calls[0]["temperature"] == 0.1

    def test_retries_on_invalid_json_then_succeeds(self) -> None:
        client = FakeChatClient(["not json", f"{THINK_OPEN}hmm{THINK_CLOSE}", VALID_ANSWER])
        validated, attempts = score_clip_with_retries(client, "m", self._candidate(), max_retries=2)
        assert attempts == 3
        assert validated["title"] == "Great moment"
        assert len(client.calls) == 3

    def test_gives_up_after_retries_with_attempt_count(self) -> None:
        client = FakeChatClient(["bad", '{"hook": 5}', "still bad"])
        with pytest.raises(LLMFormatError) as info:
            score_clip_with_retries(client, "m", self._candidate(), max_retries=1)
        assert info.value.attempts == 2
        assert len(client.calls) == 2
        assert info.value.stage == "score"

    def test_transport_errors_are_not_retried(self) -> None:
        client = FakeChatClient([LLMError("server down")])
        with pytest.raises(LLMError, match="server down"):
            score_clip_with_retries(client, "m", self._candidate(), max_retries=2)
        assert len(client.calls) == 1

    def test_passes_options_and_title_limit(self) -> None:
        raw = json.loads(VALID_ANSWER)
        raw["title"] = "one two three four"
        client = FakeChatClient([json.dumps(raw)])
        validated, _ = score_clip_with_retries(
            client, "m", self._candidate(), temperature=0.0, num_ctx=1024, num_predict=64, max_title_words=2
        )
        call = client.calls[0]
        assert call["temperature"] == 0.0 and call["num_ctx"] == 1024 and call["num_predict"] == 64
        assert validated["title"] == "one two"
