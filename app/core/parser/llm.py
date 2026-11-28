"""Optional LLM intent parser (OpenAI-compatible endpoint: Groq / Gemini / OpenRouter / Ollama).

The LLM only maps text -> one tool call with fields copied verbatim from the message.
It never computes numbers. Any failure (network, timeout, bad JSON, no tool call) -> None.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from app.core.parser.schemas import (
    PlaceOrder,
    RecordTrade,
    Report,
    SetAssumption,
    SetLimit,
    ValueCompany,
)

log = logging.getLogger(__name__)

TIMEOUT_S = 10.0

TOOL_MODELS = (PlaceOrder, RecordTrade, ValueCompany, SetAssumption, SetLimit, Report)

SYSTEM_PROMPT = (
    "You convert one user message (Russian or English) about a paper-trading stock portfolio "
    "into exactly one function call. Rules: copy numbers exactly as the user wrote them, keep "
    "'%' signs (e.g. \"9%\"), never calculate or convert anything, never invent values. "
    "Omit any field the user did not state. Past tense (bought/купил) means record_trade; "
    "imperative (buy/купи) means place_order. Dates: copy as written (e.g. \"вчера\"). "
    "If the message is not one of these actions, do not call any function."
)


def _strip_titles(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_strip_titles(v) for v in schema]
    return schema


def build_tools() -> list[dict[str, Any]]:
    tools = []
    for model in TOOL_MODELS:
        schema = _strip_titles(model.model_json_schema())
        schema["properties"].pop("intent", None)
        if "required" in schema:
            schema["required"] = [r for r in schema["required"] if r != "intent"]
        tools.append({
            "type": "function",
            "function": {
                "name": model.model_fields["intent"].default,
                "description": (model.__doc__ or "").strip(),
                "parameters": schema,
            },
        })
    return tools


TOOL_NAMES = {m.model_fields["intent"].default for m in TOOL_MODELS}


class LLMParser:
    def __init__(self, base_url: str, api_key: str | None, model: str,
                 timeout: float = TIMEOUT_S, client: Any = None) -> None:
        self.model = model
        self.timeout = timeout
        if client is None:
            from openai import OpenAI

            # Ollama and some local servers don't need a key, but the SDK wants a string.
            client = OpenAI(base_url=base_url, api_key=api_key or "not-needed",
                            timeout=timeout, max_retries=0)
        self.client = client
        self.tools = build_tools()

    @classmethod
    def from_settings(cls, settings) -> "LLMParser | None":
        if not settings.llm_enabled:
            return None
        key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
        try:
            return cls(settings.llm_base_url, key, settings.llm_model)
        except Exception as exc:
            log.error("LLM client init failed: %r", exc)
            return None

    def parse(self, text: str) -> dict[str, Any] | None:
        """Raw intent dict (same shape as rules.parse) or None on any failure."""
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": text}],
                tools=self.tools,
                tool_choice="auto",
                temperature=0,
                timeout=self.timeout,
            )
            calls = resp.choices[0].message.tool_calls or []
            if not calls:
                return None
            fn = calls[0].function
            if fn.name not in TOOL_NAMES:
                log.warning("LLM returned unknown tool %r", fn.name)
                return None
            args = json.loads(fn.arguments or "{}")
            if not isinstance(args, dict):
                return None
            args.pop("intent", None)
            return {"intent": fn.name, **args}
        except Exception as exc:
            log.warning("LLM parse failed: %r", exc)
            return None


# ---------------------------------------------------------------------------
# Rephrasing of ready-made texts (valuation explanation). The LLM must not touch numbers:
# the output is accepted only if it contains exactly the same numbers as the input.
# ---------------------------------------------------------------------------

import re as _re

_NUM_RE = _re.compile(r"\d+(?:[.,]\d+)*")

PARAPHRASE_PROMPT = (
    "Перефразируй текст для инвестора живым языком на русском, 3-5 предложений. "
    "Используй ТОЛЬКО числа из исходного текста, без изменений, ничего не считай и не добавляй "
    "новых чисел, фактов или прогнозов. Не давай инвестиционных рекомендаций."
)


def numbers_in(text: str) -> list[str]:
    return sorted(n.replace(",", "") for n in _NUM_RE.findall(text))


def numbers_preserved(source: str, output: str) -> bool:
    """Every number of the output appears in the source and no source number is lost."""
    src, out = numbers_in(source), numbers_in(output)
    return set(out) <= set(src) and set(src) <= set(out)


def paraphrase(llm: LLMParser, text: str) -> str | None:
    """Rephrased text, or None (LLM error or the numbers were changed)."""
    try:
        resp = llm.client.chat.completions.create(
            model=llm.model,
            messages=[{"role": "system", "content": PARAPHRASE_PROMPT},
                      {"role": "user", "content": text}],
            temperature=0.3, timeout=llm.timeout)
        out = (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        log.warning("LLM paraphrase failed: %r", exc)
        return None
    if not out or not numbers_preserved(text, out):
        log.info("LLM paraphrase rejected: numbers changed")
        return None
    return out

