"""Ollama client + LLM scoring helpers with strict JSON output and retries.

Design:

* Uses the Ollama HTTP API (``POST /api/chat``) through ``requests``.
* Asks for structured output: the JSON schema is sent as ``format`` so the
  server constrains the model to valid JSON, with ``temperature`` 0-0.2.
* ``think: false`` disables "thinking" modes; any internal reasoning block is
  stripped defensively as well.
* Answers are parsed and validated defensively (scores clamped to 1-10,
  title truncated to ``max_title_words``); invalid answers raise
  :class:`LLMFormatError` and are retried up to ``scoring.llm_max_retries``
  times by :func:`score_clip_with_retries`.
* ``keep_alive`` keeps the model in memory between candidates of one run and
  :meth:`OllamaClient.unload` frees it afterwards (``keep_alive: 0``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from typing import Any, Mapping, Sequence

from .config import Config
from .utils import StageError, fmt_time, model_installed

#: Default Ollama server URL.
DEFAULT_URL = "http://localhost:11434"
#: Seconds to wait for a single answer.
DEFAULT_TIMEOUT = 180.0
#: Keep the model loaded between candidates of one scoring run.
DEFAULT_KEEP_ALIVE = "15m"
#: Version tag mixed into cache keys; bump when the prompt or schema changes.
PROMPT_VERSION = "score-v1"
#: The four LLM sub-scores requested for every candidate.
LLM_SUBSCORES = ("hook", "standalone", "emotion_or_value", "ending")

#: JSON schema sent as ``format`` to Ollama's ``/api/chat``.
SCORE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hook": {"type": "integer", "minimum": 1, "maximum": 10},
        "standalone": {"type": "integer", "minimum": 1, "maximum": 10},
        "emotion_or_value": {"type": "integer", "minimum": 1, "maximum": 10},
        "ending": {"type": "integer", "minimum": 1, "maximum": 10},
        "title": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["hook", "standalone", "emotion_or_value", "ending", "title", "reason"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are an expert short-form video editor who picks the best moments from long videos for YouTube Shorts, TikTok and Instagram Reels.

You receive the transcript of ONE candidate clip. Rate how good this clip would be as a standalone short vertical video. Judge it like a viewer who sees only this clip and knows nothing about the rest of the video.

Score each dimension with an integer from 1 (very weak) to 10 (excellent):
- hook: how strongly the first sentence grabs attention in the first 2-3 seconds.
- standalone: whether the clip makes complete sense on its own, with no missing context and no dangling references.
- emotion_or_value: how funny, surprising, moving, insightful or genuinely useful the clip is.
- ending: whether the clip ends on a complete thought, punchline or satisfying conclusion rather than being cut off mid-idea.

Also write:
- title: a catchy title for the clip, at most 8 words, in the same language as the transcript.
- reason: one short sentence explaining the main appeal of the clip, in the same language as the transcript.

Be strict and realistic: most clips are average (4-6); reserve 8-10 for truly exceptional moments. Judge only the transcript you are given. Reply with JSON only, matching the required schema, with no extra text."""


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class LLMError(StageError):
    """An LLM/Ollama failure (unreachable server, timeout, HTTP error)."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__("score", message, hint)


class LLMFormatError(LLMError):
    """The model answered, but not with a usable JSON object.

    Attributes:
        attempts: Number of requests made before giving up (set by
            :func:`score_clip_with_retries`).
    """

    def __init__(self, message: str, hint: str | None = None, attempts: int = 0) -> None:
        super().__init__(message, hint)
        self.attempts = attempts


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def truncate_words(text: str, max_words: int) -> str:
    """Keep at most ``max_words`` whitespace-separated words."""
    words = (text or "").split()
    if max_words > 0 and len(words) > max_words:
        words = words[:max_words]
    return " ".join(words)


def clean_title(value: Any, max_words: int = 8) -> str:
    """Normalise a clip title: strip quotes/space, drop trailing punctuation, cap words."""
    raw = str(value or "").strip().strip("\"'“”‘’«»").strip()
    raw = re.sub(r"\s+", " ", raw).rstrip(" .,;:-–—")
    return truncate_words(raw, max(1, int(max_words)))


def clean_reason(value: Any, max_chars: int = 300) -> str:
    """Normalise a one-line reason: collapse whitespace, strip quotes, cap length."""
    raw = re.sub(r"\s+", " ", str(value or "")).strip().strip("\"'“”‘’«»")
    if len(raw) > max_chars:
        raw = raw[:max_chars].rstrip() + "…"
    return raw


_THINK_OPEN_TAG = '<think>'
_THINK_CLOSE_TAG = '</think>'
_THINK_BLOCK = re.compile(re.escape(_THINK_OPEN_TAG) + r".*?" + re.escape(_THINK_CLOSE_TAG), re.DOTALL | re.IGNORECASE)
_THINK_DANGLING_OPEN = re.compile(re.escape(_THINK_OPEN_TAG) + r".*$", re.DOTALL | re.IGNORECASE)
_THINK_DANGLING_CLOSE = re.compile(r"^\s*" + re.escape(_THINK_CLOSE_TAG), re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove internal reasoning blocks (think tags) from a model answer."""
    cleaned = _THINK_BLOCK.sub("", text or "")
    cleaned = _THINK_DANGLING_CLOSE.sub("", cleaned)
    if _THINK_OPEN_TAG in cleaned.lower():
        cleaned = _THINK_DANGLING_OPEN.sub("", cleaned)
    return cleaned.strip()


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from a model answer.

    Handles think blocks, markdown code fences and leading/trailing prose.

    Raises:
        LLMFormatError: When no JSON object can be parsed.
    """
    cleaned = strip_thinking(text).strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    data: Any = None
    try:
        data = json.loads(cleaned)
    except (ValueError, TypeError):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(cleaned[start : end + 1])
            except ValueError:
                data = None
    if not isinstance(data, dict):
        snippet = cleaned[:200] + ("..." if len(cleaned) > 200 else "")
        raise LLMFormatError(f"Could not parse a JSON object from the model answer: {snippet!r}")
    return data


def validate_score_payload(payload: Mapping[str, Any], *, max_title_words: int = 8) -> dict[str, Any]:
    """Validate and coerce the model's JSON answer.

    Returns ``{"scores": {name: int 1..10}, "title": str, "reason": str}``.

    Raises:
        LLMFormatError: When a sub-score is missing or not numeric.
    """
    if not isinstance(payload, Mapping):
        raise LLMFormatError("The model answer is not a JSON object.")
    scores: dict[str, int] = {}
    for name in LLM_SUBSCORES:
        if name not in payload:
            raise LLMFormatError(f"The model answer is missing the '{name}' score.")
        value = payload[name]
        if isinstance(value, bool):
            raise LLMFormatError(f"The '{name}' score is a boolean, not a number.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise LLMFormatError(f"The '{name}' score is not a number: {value!r}") from None
        if not math.isfinite(number):
            raise LLMFormatError(f"The '{name}' score is not finite: {value!r}")
        scores[name] = int(max(1, min(10, round(number))))
    return {
        "scores": scores,
        "title": clean_title(payload.get("title", ""), max_title_words),
        "reason": clean_reason(payload.get("reason", "")),
    }


def combine_llm_scores(scores: Mapping[str, Any], weights: Mapping[str, Any] | None = None) -> float:
    """Combine the four 1-10 sub-scores into one 0-1 LLM score.

    Uses ``scoring.llm_weights`` (missing sub-scores are skipped and the
    weights renormalised; zero weights fall back to a uniform average).
    """
    weights = weights or {}
    total_w = 0.0
    acc = 0.0
    for name in LLM_SUBSCORES:
        value = scores.get(name)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        weight = max(0.0, float(weights.get(name, 0.0) or 0.0))
        acc += weight * number
        total_w += weight
    if total_w <= 0.0:
        present = []
        for name in LLM_SUBSCORES:
            try:
                if scores.get(name) is not None:
                    present.append(float(scores[name]))
            except (TypeError, ValueError):
                continue
        if not present:
            return 0.0
        acc = sum(present)
        total_w = float(len(present))
    return round(max(0.0, min(1.0, (acc / total_w) / 10.0)), 4)


def score_cache_key(model: str, text: str) -> str:
    """Cache key for one candidate text scored by one model."""
    return hashlib.sha1(f"{PROMPT_VERSION}|{model}|{text_hash(text)}".encode("utf-8")).hexdigest()


def text_hash(text: str) -> str:
    """SHA-1 of the normalised candidate text (stored in cache entries)."""
    return hashlib.sha1((text or "").strip().encode("utf-8")).hexdigest()


def build_score_messages(candidate: Mapping[str, Any]) -> list[dict[str, str]]:
    """Build the chat messages asking the model to score one candidate."""
    start = float(candidate.get("start", 0.0) or 0.0)
    end = float(candidate.get("end", 0.0) or 0.0)
    duration = max(0.0, end - start)
    text = str(candidate.get("text") or "").strip()
    user = (
        f"Candidate clip: {fmt_time(start)} to {fmt_time(end)} (duration {duration:.0f} s).\n\n"
        f"Transcript:\n\"\"\"\n{text}\n\"\"\"\n\n"
        "Score this clip now."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------- #
# Ollama HTTP client
# --------------------------------------------------------------------------- #
class OllamaClient:
    """Minimal Ollama HTTP client for the endpoints scoring needs."""

    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        keep_alive: str | int = DEFAULT_KEEP_ALIVE,
        think: bool | None = False,
        session: Any = None,
    ) -> None:
        self.base_url = (base_url or DEFAULT_URL).rstrip("/")
        self.timeout = float(timeout)
        self.keep_alive = keep_alive
        self.think = think
        self._session = session

    @classmethod
    def from_config(cls, cfg: Config, *, session: Any = None) -> "OllamaClient":
        """Create a client from ``scoring.ollama_url`` and ``scoring.llm_timeout``."""
        return cls(
            str(cfg.get("scoring.ollama_url", DEFAULT_URL)),
            timeout=float(cfg.get("scoring.llm_timeout", DEFAULT_TIMEOUT) or DEFAULT_TIMEOUT),
            session=session,
        )

    @property
    def session(self) -> Any:
        """Lazily created ``requests`` session (ignores system proxy env vars)."""
        if self._session is None:
            import requests

            session = requests.Session()
            session.trust_env = False
            self._session = session
        return self._session

    # -- endpoints -------------------------------------------------------- #
    def list_models(self) -> list[str]:
        """Return the installed model names from ``GET /api/tags``."""
        import requests

        try:
            response = self.session.get(f"{self.base_url}/api/tags", timeout=min(self.timeout, 10.0))
        except requests.RequestException as exc:
            raise LLMError(
                f"Cannot reach Ollama at {self.base_url} ({type(exc).__name__}: {exc}).",
                hint="Start Ollama (`ollama serve` or open the Ollama app) and check scoring.ollama_url in config.yaml.",
            ) from exc
        if response.status_code != 200:
            raise LLMError(
                f"Ollama at {self.base_url} answered HTTP {response.status_code} for /api/tags.",
                hint="Restart Ollama (`ollama serve`) and check scoring.ollama_url in config.yaml.",
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise LLMError(f"Ollama at {self.base_url} returned invalid JSON from /api/tags.") from exc
        models = payload.get("models") if isinstance(payload, dict) else None
        names: list[str] = []
        for item in models or []:
            if isinstance(item, Mapping) and item.get("name"):
                names.append(str(item["name"]))
        return names

    def model_available(self, model: str) -> bool:
        """Return True when ``model`` is installed on the Ollama server."""
        return model_installed(model, self.list_models())

    def chat_json(
        self,
        model: str,
        messages: Sequence[Mapping[str, str]],
        *,
        schema: Mapping[str, Any] | None = None,
        temperature: float = 0.1,
        num_ctx: int = 4096,
        num_predict: int = 220,
    ) -> str:
        """Send one non-streaming chat request and return the message content.

        ``schema`` is passed as ``format`` (Ollama structured outputs); when
        omitted, plain JSON mode (``format: "json"``) is used.

        Raises:
            LLMError: On network errors, timeouts or non-200 responses.
            LLMFormatError: When the HTTP body is not JSON or content is empty.
        """
        import requests

        body: dict[str, Any] = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "stream": False,
            "format": dict(schema) if schema is not None else "json",
            "options": {
                "temperature": float(temperature),
                "num_ctx": int(num_ctx),
                "num_predict": int(num_predict),
            },
            "keep_alive": self.keep_alive,
        }
        if self.think is not None:
            body["think"] = bool(self.think)
        try:
            response = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout)
        except requests.Timeout as exc:
            raise LLMError(
                f"Ollama did not answer within {self.timeout:.0f} s (model '{model}').",
                hint="Use a smaller model (--llm-model), close other GPU/CPU heavy apps, or raise scoring.llm_timeout in config.yaml.",
            ) from exc
        except requests.RequestException as exc:
            raise LLMError(
                f"Cannot reach Ollama at {self.base_url} ({type(exc).__name__}: {exc}).",
                hint="Start Ollama (`ollama serve` or open the Ollama app) and check scoring.ollama_url in config.yaml.",
            ) from exc
        if response.status_code != 200:
            detail = ""
            try:
                payload = response.json()
                if isinstance(payload, dict):
                    detail = str(payload.get("error") or "")
            except ValueError:
                detail = (response.text or "")[:300]
            detail = detail or (response.text or "")[:300] or "(no details)"
            raise LLMError(
                f"Ollama returned HTTP {response.status_code} for model '{model}': {detail}",
                hint=f"Check the model is installed (`ollama list`), or pass --llm-model with an installed model.",
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise LLMFormatError(f"Ollama returned a non-JSON HTTP body: {exc}") from exc
        message = payload.get("message") if isinstance(payload, dict) else None
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMFormatError("Ollama returned an empty answer.")
        return content

    def unload(self, model: str) -> bool:
        """Ask Ollama to unload ``model`` from memory (``keep_alive: 0``).

        Returns True on success. Never raises: unloading is best-effort cleanup.
        """
        import requests

        try:
            response = self.session.post(
                f"{self.base_url}/api/generate",
                json={"model": model, "keep_alive": 0},
                timeout=20.0,
            )
            return response.status_code == 200
        except requests.RequestException:
            return False


# --------------------------------------------------------------------------- #
# Retry wrapper
# --------------------------------------------------------------------------- #
def score_clip_with_retries(
    client: Any,
    model: str,
    candidate: Mapping[str, Any],
    *,
    schema: Mapping[str, Any] | None = None,
    temperature: float = 0.1,
    num_ctx: int = 4096,
    num_predict: int = 220,
    max_retries: int = 2,
    max_title_words: int = 8,
    logger: logging.Logger | None = None,
) -> tuple[dict[str, Any], int]:
    """Score one candidate, retrying when the answer is not valid JSON.

    Returns:
        ``(validated, attempts)`` where ``validated`` is the result of
        :func:`validate_score_payload` and ``attempts`` is the number of
        requests made (1 + retries used).

    Raises:
        LLMFormatError: After ``1 + max_retries`` invalid answers (``attempts``
            is set on the exception).
        LLMError: On transport/HTTP errors (not retried).
    """
    use_schema = schema if schema is not None else SCORE_SCHEMA
    messages = build_score_messages(candidate)
    retries = max(0, int(max_retries))
    attempts = 0
    last_error: LLMFormatError | None = None
    for attempt in range(retries + 1):
        attempts += 1
        try:
            content = client.chat_json(
                model,
                messages,
                schema=use_schema,
                temperature=temperature,
                num_ctx=num_ctx,
                num_predict=num_predict,
            )
            payload = parse_json_object(content)
            return validate_score_payload(payload, max_title_words=max_title_words), attempts
        except LLMFormatError as exc:
            last_error = exc
            if logger is not None and attempt < retries:
                logger.warning(
                    "Invalid LLM answer for candidate %s (%s); retrying (%d/%d)...",
                    candidate.get("id", "?"),
                    exc.message,
                    attempt + 1,
                    retries,
                )
    message = last_error.message if last_error else "unknown error"
    raise LLMFormatError(
        f"Invalid LLM answer for candidate {candidate.get('id', '?')} after {attempts} attempt(s): {message}",
        hint="The model did not return valid JSON. Try another model (--llm-model) or re-run; valid answers are cached.",
        attempts=attempts,
    )


def score_clip(
    client: Any,
    model: str,
    candidate: Mapping[str, Any],
    *,
    cfg: Config | None = None,
    logger: logging.Logger | None = None,
) -> tuple[dict[str, Any], int]:
    """Score one candidate using the ``scoring.*`` settings of ``cfg``."""
    cfg = cfg or Config({}, ".")
    return score_clip_with_retries(
        client,
        model,
        candidate,
        schema=SCORE_SCHEMA,
        temperature=float(cfg.get("scoring.llm_temperature", 0.1)),
        num_ctx=int(cfg.get("scoring.llm_num_ctx", 4096)),
        num_predict=int(cfg.get("scoring.llm_max_tokens", 220)),
        max_retries=int(cfg.get("scoring.llm_max_retries", 2)),
        max_title_words=int(cfg.get("scoring.max_title_words", 8)),
        logger=logger,
    )
