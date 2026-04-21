"""LLM client factory with resilience wrappers.

Wraps the Groq ChatLLM with retry-with-backoff and timeout so
transient API errors do not crash the pipeline.
"""

import os
import time
import logging

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from pipeline.config import (
    LLM_MODEL,
    LLM_RETRY_COUNT,
    LLM_RETRY_BACKOFF,
    LLM_TIMEOUT_SECONDS,
)
from pipeline.resilience import retry_with_backoff, with_timeout

load_dotenv()

logger = logging.getLogger("pipeline.llm_client")


def new_llm(temperature: float, max_tokens: int):
    """Create a Groq LLM instance.  Returns ``None`` if the API key
    is not configured."""
    if "GROQ_API_KEY" not in os.environ:
        return None
    return ChatGroq(
        model=LLM_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
    )


@retry_with_backoff(max_retries=LLM_RETRY_COUNT, backoff_factor=LLM_RETRY_BACKOFF)
@with_timeout(timeout_seconds=LLM_TIMEOUT_SECONDS)
def invoke_llm(llm, messages: list) -> str:
    """Invoke the LLM with retry and timeout protection.

    Parameters
    ----------
    llm:
        A ``ChatGroq`` instance (from ``new_llm``).
    messages:
        List of ``SystemMessage`` / ``HumanMessage`` objects.

    Returns
    -------
    str
        The LLM response content.  Returns an empty string on
        unrecoverable failure.
    """
    start = time.time()
    response = llm.invoke(messages)
    elapsed = time.time() - start
    content = response.content or ""
    logger.info(
        "LLM call completed in %.2fs (model=%s, response_len=%d)",
        elapsed,
        LLM_MODEL,
        len(content),
    )
    return content
