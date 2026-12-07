"""Layer 2: the LLM sees the row and names the column a flagged value belongs to: its
current column (veto), a candidate column (confirm, new source) or nothing usable
(abstain, Layer 1 stands).

Any OpenAI-compatible endpoint works (`api="vllm"` or `"openai"`; key from
OPENAI_API_KEY or LLM_API_KEY). `base_url="file:<path>"` reads the URL from that
file before every batch, so a restarted server is picked up. A request that still
fails after retries counts as an abstention and is reported.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

logger = logging.getLogger(__name__)

_PROMPT_TEMPLATE = """Table row: {row}

The value currently in column '{target_col}' might be misfielded (recorded in \
the wrong column). Decide where it truly belongs.

Options: {options}

If the value is correctly placed and belongs in '{target_col}', answer \
'{target_col}'. Otherwise answer the single column name from the options it \
most likely actually belongs to. Answer with exactly one column name, nothing \
else."""

# LLM-only baseline: no hint that the value is wrong, all columns as options
_NEUTRAL_TEMPLATE = """Table row: {row}

Which column of this table does the value '{value}', currently in column \
'{target_col}', belong to?

Options: {options}

Answer with exactly one column name, nothing else."""

_FAILURE_REASONS = ("timeout", "connection_error", "other_error")


def _empty_failure_counts() -> dict[str, int]:
    return {reason: 0 for reason in _FAILURE_REASONS}


def _empty_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


class LLMVerifier:
    """`last_usage`: token counts of the last batch; `total_failures`: since `reset_stats()`."""

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        remote_model: str | None = None,
        timeout: float = 120.0,
        temperature: float | None = 0.0,
        api: str = "vllm",
        reasoning_effort: str | None = None,
        max_concurrency: int = 32,
        max_retries: int = 2,
        retry_backoff: float = 1.0,
        recovery_wait: float = 2700.0,
        prompt: str = "verify",
    ) -> None:
        self.base_url = base_url or os.environ.get("LLM_BASE_URL")
        if not self.base_url:
            raise ValueError(
                "LLMVerifier needs an OpenAI-compatible endpoint: set llm_base_url or LLM_BASE_URL."
            )
        self.model_name = model_name
        # name the server knows the model by (vLLM --served-model-name)
        self.remote_model = remote_model or os.environ.get("LLM_REMOTE_MODEL") or model_name
        if api not in ("vllm", "openai"):
            raise ValueError(f"api must be 'vllm' or 'openai', not {api!r}")
        self.api = api
        self.reasoning_effort = reasoning_effort
        env_key = os.environ.get("OPENAI_API_KEY") if api == "openai" else None
        # vLLM ignores the key, but the Authorization header must be well-formed
        self.api_key = api_key or env_key or os.environ.get("LLM_API_KEY") or "EMPTY"
        self.timeout = timeout
        self.temperature = temperature
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.recovery_wait = recovery_wait
        if prompt not in ("verify", "neutral"):
            raise ValueError(f"prompt must be 'verify' or 'neutral', not {prompt!r}")
        self.prompt = prompt
        self.last_usage = _empty_usage()
        self.total_failures = _empty_failure_counts()

    def reset_stats(self) -> None:
        self.total_failures = _empty_failure_counts()

    def verify_many(self, cases: list[tuple[dict, str, list[str]]]) -> list[str | None]:
        """One verdict per `(row, target_col, candidates)`: `target_col` (veto), a
        candidate (source) or None (abstain).
        """

        self.last_usage = _empty_usage()
        if not cases:
            return []
        self._url = _resolve_url(self.base_url)

        prepared = []
        for row, target_col, candidate_columns in cases:
            if self.prompt == "neutral":
                options = _shuffled([target_col, *candidate_columns], key=f"{row}|{target_col}")
                prompt = _NEUTRAL_TEMPLATE.format(row=row, value=row.get(target_col),
                                                  target_col=target_col, options=options)
            else:
                options = _options_for(target_col, candidate_columns)
                prompt = _PROMPT_TEMPLATE.format(row=row, target_col=target_col, options=options)
            prepared.append((prompt, options))

        workers = min(self.max_concurrency, len(prepared))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(self._chat_safe, [p for p, _ in prepared]))

        failures = _empty_failure_counts()
        for _, usage, reason in results:
            for k in self.last_usage:
                self.last_usage[k] += usage.get(k, 0) or 0
            if reason is not None:
                failures[reason] += 1
                self.total_failures[reason] += 1

        n_failed = sum(failures.values())
        if n_failed:
            logger.warning("LLMVerifier: %d/%d requests failed this batch: %s", n_failed, len(prepared), failures)

        return [
            _match_option(content, options) if content is not None else None
            for (content, _, _), (_, options) in zip(results, prepared)
        ]

    def _chat(self, prompt: str) -> tuple[str, dict]:
        payload = {"model": self.remote_model, "messages": [{"role": "user", "content": prompt}]}
        if self.api == "vllm":
            # Qwen3 instruct-mode sampling (temperature configurable), except
            # presence_penalty 0: the answer repeats a column name from the prompt.
            payload.update({
                "max_tokens": 12,
                "temperature": self.temperature,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 0.0,
                # Qwen3 thinks by default, and with max_tokens=12 the answer would be cut off
                "chat_template_kwargs": {"enable_thinking": False},
            })
        else:
            # reasoning models count hidden reasoning tokens here too, so leave room
            payload["max_completion_tokens"] = 1024
            if self.temperature is not None:
                payload["temperature"] = self.temperature
            if self.reasoning_effort is not None:
                payload["reasoning_effort"] = self.reasoning_effort
        req = urllib.request.Request(
            self._url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"].strip(), data.get("usage") or {}

    def _chat_safe(self, prompt: str) -> tuple[str | None, dict, str | None]:
        """Returns (content, usage, failure_reason). Timeouts and connection errors are
        retried for up to `recovery_wait` seconds (re-reading the endpoint), other errors
        `max_retries` times.
        """

        reason = None
        attempt = 0
        deadline = time.monotonic() + self.recovery_wait
        while True:
            try:
                content, usage = self._chat(prompt)
                return content, usage, None
            except TimeoutError:
                reason = "timeout"
            except urllib.error.HTTPError as exc:
                if 400 <= exc.code < 500 and exc.code != 429:
                    # a rejected request (bad parameter, key, model) will not succeed on retry
                    logger.warning("LLMVerifier: HTTP %d: %s", exc.code, exc.read()[:300])
                    return None, {}, "other_error"
                reason = "connection_error"
            except urllib.error.URLError:
                reason = "connection_error"
            except Exception as exc:
                reason = "other_error"
                logger.debug("LLMVerifier: unexpected error on attempt %d: %r", attempt, exc)
            attempt += 1
            server_down = reason in ("timeout", "connection_error")
            if server_down and time.monotonic() < deadline:
                time.sleep(min(30.0, self.retry_backoff * attempt))
                try:
                    self._url = _resolve_url(self.base_url)
                except FileNotFoundError:
                    return None, {}, reason
                continue
            if not server_down and attempt <= self.max_retries:
                time.sleep(self.retry_backoff * attempt)
                continue
            return None, {}, reason


def _resolve_url(base_url: str, wait_seconds: int = 2700) -> str:
    """The server job writes the file when ready and removes it when it ends, so wait
    for a follow-up server.
    """
    if not base_url.startswith("file:"):
        return base_url
    path = Path(base_url[len("file:"):]).expanduser()
    deadline = time.monotonic() + wait_seconds
    while not path.exists():
        if time.monotonic() > deadline:
            raise FileNotFoundError(f"no LLM server: {path} missing for {wait_seconds} s")
        logger.warning("LLMVerifier: %s missing, waiting for the server", path)
        time.sleep(30)
    return path.read_text().strip()


def _shuffled(options: list[str], key: str) -> list[str]:
    # deterministic per cell, so the current column is not always first
    seed = int(hashlib.md5(key.encode()).hexdigest(), 16)
    out = list(dict.fromkeys(options))
    random.Random(seed).shuffle(out)
    return out


def _options_for(target_col: str, candidate_columns: list[str]) -> list[str]:
    # target_col first, so "correctly placed" is always an explicit answer
    return [target_col] + [c for c in candidate_columns if c != target_col]


def _match_option(answer: str, options: list[str]) -> str | None:
    """Exact match first, then containment, longest option first ('ReleaseDate' before 'Date')."""

    lowered = answer.lower()
    for option in options:
        if option.lower() == lowered:
            return option
    for option in sorted(options, key=len, reverse=True):
        if option.lower() in lowered:
            return option
    return None
