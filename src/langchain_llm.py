"""LangChain wrapper (optional - fallback OpenAI nếu không tương thích)."""

from __future__ import annotations

import os

from openai import OpenAI


def invoke_llm(prompt: str, model: str | None = None) -> tuple[str, int]:
    """Gọi LLM; thử LangChain trước, fallback OpenAI SDK."""
    model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    try:
        from langchain_core.messages import HumanMessage
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=model, temperature=0, api_key=os.getenv("OPENAI_API_KEY"))
        response = llm.invoke([HumanMessage(content=prompt)])
        tokens = getattr(response, "usage_metadata", None)
        total = tokens.get("total_tokens", 0) if tokens else 0
        return str(response.content), total
    except Exception:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        total = response.usage.total_tokens if response.usage else 0
        return response.choices[0].message.content or "", total
