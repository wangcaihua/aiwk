"""OpenAI 兼容（火山方舟）客户端与 JSON 调用辅助。"""

import json
import os
import re
from typing import Any

from openai import APIError, AsyncOpenAI, OpenAI

from aiwiki.config import api_key, base_url, llm_model


def _provider() -> str:
    return os.getenv("AIWIKI_LLM_PROVIDER", "").strip().lower()


def _echo_json(system: str, user: str) -> dict[str, Any]:
    """Deterministic, schema-valid offline JSON response for AIWIKI_LLM_PROVIDER=echo."""
    combined = f"{system}\n{user}".lower()
    if "contradiction" in combined:
        return {
            "contradiction": False,
            "severity": "low",
            "summary": "echo: no contradiction detected",
        }
    if "approve" in combined and "confidence" in combined:
        return {
            "approve": True,
            "confidence": 0.95,
            "evidence": [
                "echo: structure verified",
                "echo: sources aligned",
                "echo: formatting valid",
            ],
        }
    if "pages" in combined and "slug" in combined:
        return {
            "pages": [
                {
                    "slug": "index",
                    "title": "Overview",
                    "section": "概览",
                    "summary": "Echo generated overview page.",
                },
                {
                    "slug": "core-concepts",
                    "title": "Core Concepts",
                    "section": "核心主题",
                    "summary": "Echo generated core concepts page.",
                },
            ]
        }
    if "summaries" in combined:
        # Extract section keys if provided as [SECTION key] blocks in echo mode
        found_keys = re.findall(r"\[SECTION\s+([^\]]+)\]", user)
        if found_keys:
            return {
                "summaries": {
                    k.strip(): f"Echo summary for {k.strip()}."
                    for k in found_keys
                }
            }
        return {"summaries": {}}
    if "doc_summary" in combined or "summary" in combined:
        first_line = next((ln.strip() for ln in user.splitlines() if ln.strip()), "Document")
        clean_title = first_line.lstrip("# ").strip()[:80]
        return {"summary": f"Echo document summary for {clean_title}."}
    return {
        "echo": True,
        "system": system[:80],
        "user": user[:200],
    }


def _echo_text(system: str, user: str) -> str:
    """Deterministic offline Markdown response for AIWIKI_LLM_PROVIDER=echo."""
    first_line = next((ln.strip() for ln in user.splitlines() if ln.strip()), "Echo Page")
    title = first_line.lstrip("# ").strip()[:80] or "Echo Page"
    body = user.strip()[:400] or "Echo content."
    return f"# {title}\n\n## Overview\n\n{body}\n"


def sync_client() -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key)


def async_client() -> AsyncOpenAI:
    return AsyncOpenAI(base_url=base_url, api_key=api_key)


def _default_json_max_tokens() -> int:
    raw = os.getenv("AIWIKI_LLM_MAX_TOKENS", "").strip()
    if raw:
        try:
            return max(1024, min(65536, int(raw)))
        except ValueError:
            pass
    return 16384


def _extract_json(text: str) -> dict[str, Any]:
    """从模型输出中提取 JSON，兼容 ```json 代码块包裹与字符串内未转义换行符。"""
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    payload = fence.group(1) if fence else text
    start, end = payload.find("{"), payload.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"模型输出中未找到 JSON 对象：{text[:200]}")
    raw = payload[start : end + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(raw, strict=False)


def chat_json(
    system: str,
    user: str,
    temperature: float = 0.2,
    *,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """同步调用，要求模型返回 JSON 对象。

    优先走 response_format=json_object；若端点不支持则降级为普通调用并正则提取。
    默认显式传递足够的 max_tokens，避免长 Markdown JSON 响应被默认上限截断。
    """
    if _provider() == "echo":
        return _echo_json(system, user)
    eff_max_tokens = max_tokens if max_tokens is not None else _default_json_max_tokens()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    with sync_client() as client:
        try:
            completion = client.chat.completions.create(
                model=llm_model,
                messages=messages,
                temperature=temperature,
                max_tokens=eff_max_tokens,
                response_format={"type": "json_object"},
            )
        except APIError:
            try:
                completion = client.chat.completions.create(
                    model=llm_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=eff_max_tokens,
                )
            except APIError as exc:
                if "max_tokens" in str(exc).lower():
                    completion = client.chat.completions.create(
                        model=llm_model,
                        messages=messages,
                        temperature=temperature,
                    )
                else:
                    raise
    choice = completion.choices[0]
    if getattr(choice, "finish_reason", None) == "length":
        raise ValueError("模型输出达到长度上限，JSON 被截断。")
    return _extract_json(choice.message.content or "")


def chat_text_sync(
    system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None
) -> str:
    """同步调用，返回纯文本/Markdown 响应。"""
    if _provider() == "echo":
        first_line = next((ln.strip() for ln in user.splitlines() if ln.strip()), "Echo")
        return f"Echo summary: {first_line.lstrip('# ').strip()[:120]}"
    kwargs: dict[str, Any] = {
        "model": llm_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    with sync_client() as client:
        try:
            completion = client.chat.completions.create(**kwargs)
        except APIError as exc:
            if "max_tokens" in str(exc).lower() and "max_tokens" in kwargs:
                kwargs.pop("max_tokens", None)
                completion = client.chat.completions.create(**kwargs)
            else:
                raise
    choice = completion.choices[0]
    content = (choice.message.content or "").strip()
    if not content:
        raise ValueError("模型未返回文本内容。")
    return content


async def chat_text(
    system: str, user: str, temperature: float = 0.3, *, max_tokens: int | None = None
) -> str:
    """异步调用，返回 Markdown 正文。"""
    if _provider() == "echo":
        return _echo_text(system, user)
    async with async_client() as client:
        completion = await client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            **({"max_tokens": max_tokens} if max_tokens is not None else {}),
        )
    choice = completion.choices[0]
    if choice.finish_reason == "length":
        raise ValueError("模型输出达到长度上限，正文可能不完整。")
    if not choice.message.content or not choice.message.content.strip():
        raise ValueError("模型未返回正文。")
    return choice.message.content
