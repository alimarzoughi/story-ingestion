"""OpenAI wrapper: structured-output chat calls and embeddings, with retries and call counting."""
from __future__ import annotations

import json
import threading
import time
from typing import Any

from .config import Settings

# client errors that a retry cannot fix (bad request, auth, model gone): fail at once instead of sleeping
NO_RETRY_STATUS = {400, 401, 403, 404}


class LLM:
    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        from openai import OpenAI  # imported lazily so tests can run without the SDK

        self.client = OpenAI(api_key=settings.openai_api_key, max_retries=3, timeout=60)
        self.settings = settings
        self._lock = threading.Lock()
        self.calls: dict[str, int] = {}
        self.tokens: dict[str, int] = {"input": 0, "output": 0}
        self.tokens_by_model: dict[str, dict[str, int]] = {}

    def check_models(self, *models: str) -> None:
        """Stop the run when a configured model no longer exists. gpt-5-nano and gpt-5-mini were shut down on
        2026-12-11; every run after that spent its 25 minutes retrying 404s and was cancelled, which GitHub does not
        report as a failure. A failed run is red and emails the owner."""
        for model in dict.fromkeys(m for m in models if m):
            try:
                self.client.models.retrieve(model)
            except Exception as exc:
                if getattr(exc, "status_code", None) == 404:
                    raise SystemExit(f"[llm] model {model} is not available: {str(exc)[:200]}\n"
                                     "Set OPENAI_ENRICH_MODEL / OPENAI_VERIFY_MODEL to a current model.")
                raise

    def _count(self, kind: str, usage: Any, model: str | None = None) -> None:
        with self._lock:
            self.calls[kind] = self.calls.get(kind, 0) + 1
            if usage is not None:
                tin = getattr(usage, "prompt_tokens", 0) or 0
                tout = getattr(usage, "completion_tokens", 0) or 0
                self.tokens["input"] += tin
                self.tokens["output"] += tout
                if model:
                    per = self.tokens_by_model.setdefault(model, {"calls": 0, "input": 0, "output": 0})
                    per["calls"] += 1
                    per["input"] += tin
                    per["output"] += tout

    def reasoning_effort_for(self, model: str) -> str | None:
        """gpt-5 family: the global setting ('minimal' by default). gpt-6 family: OPENAI_VERIFY_REASONING_EFFORT,
        default 'low'. gpt-6 has no 'minimal' and defaults to 'medium' if nothing is sent, which bills far more
        reasoning tokens as output -- so an effort is always sent."""
        if model.startswith("gpt-5"):
            return self.settings.reasoning_effort
        if model.startswith("gpt-6"):
            effort = self.settings.verify_reasoning_effort or "low"
            return "low" if effort == "minimal" else effort
        return None

    def structured(self, *, kind: str, model: str, system: str, user: str, schema: dict, schema_name: str,
                   max_output_tokens: int = 1200) -> dict:
        last: Exception | None = None
        for attempt in range(3):
            try:
                return self._send(kind, model, system, user, schema, schema_name, max_output_tokens)
            except json.JSONDecodeError as exc:
                last = exc
            except Exception as exc:  # rate limits etc. (the SDK already retried transport errors)
                if getattr(exc, "status_code", None) in NO_RETRY_STATUS:
                    raise RuntimeError(f"{kind} failed: {exc}") from exc
                last = exc
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"{kind} failed: {last}")

    def _send(self, kind: str, model: str, system: str, user: str, schema: dict, schema_name: str,
              max_output_tokens: int) -> dict:
        effort = self.reasoning_effort_for(model)
        if effort and effort not in ("minimal", "none"):
            # reasoning tokens count toward max_completion_tokens; headroom is free (billed on actual usage)
            max_output_tokens += 2000
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}},
            "max_completion_tokens": max_output_tokens,
        }
        if effort:
            kwargs["reasoning_effort"] = effort
        elif not model.startswith(("gpt-5", "gpt-6")):
            kwargs["temperature"] = 0
        resp = self.client.chat.completions.create(**kwargs)
        self._count(kind, getattr(resp, "usage", None), model)
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            raise RuntimeError("response truncated (max_completion_tokens)")
        return json.loads(choice.message.content or "")

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        for i in range(0, len(texts), 64):
            batch = [t[:8000] for t in texts[i : i + 64]]
            resp = self.client.embeddings.create(model=self.settings.embed_model, input=batch, dimensions=self.settings.embed_dims)
            self._count("embed", getattr(resp, "usage", None))
            out.extend([d.embedding for d in sorted(resp.data, key=lambda d: d.index)])
        return out

    def usage_summary(self) -> str:
        calls = ", ".join(f"{k}={v}" for k, v in sorted(self.calls.items())) or "none"
        per_model = "; ".join(f"{m}: {t['calls']} calls, in={t['input']} out={t['output']}"
                              for m, t in sorted(self.tokens_by_model.items()))
        return f"llm calls: {calls}; tokens in={self.tokens['input']} out={self.tokens['output']}" + (
            f" | by model: {per_model}" if per_model else "")
