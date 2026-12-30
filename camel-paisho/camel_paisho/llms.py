"""The P-LLM and Q-LLM, on OpenAI's Chat Completions API (or a compatible service), with their
usage counted.

- The P-LLM is an AgentDojo LLM element, as in CaMeL: `OpenAILLM`, with a reasoning effort if asked.
- The Q-LLM is a pydantic-ai model (CaMeL's `query_quarantined_llm`): `OpenAIModel`, with
  pydantic-ai's defaults.

Each model gets its own client, so a base URL (such as OpenRouter's) and usage counting apply to it.
"""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    def add(self, usage) -> None:
        """Adds a Chat Completions response's `usage` (which may be missing): a call is a reply,
        cached tokens are part of the input, and reasoning tokens part of the output, as
        the runner counts them."""
        self.calls += 1
        if usage is None:
            return
        self.input_tokens += usage.prompt_tokens or 0
        self.output_tokens += usage.completion_tokens or 0
        details = getattr(usage, "prompt_tokens_details", None)
        self.cached_input_tokens += (getattr(details, "cached_tokens", None) or 0) if details else 0


@dataclass
class Endpoint:
    """Where a model is: its name, API key and base URL (None for OpenAI's)."""

    model: str
    api_key: str
    base_url: str | None = None


def p_llm(endpoint: Endpoint, usage: Callable[[], Usage], temperature: float | None,
          reasoning_effort: str | None = None):
    """The P-LLM as an AgentDojo LLM element, sent `temperature` unless it's None. Each reply's
    usage is added to `usage()`."""
    from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
    from openai import OpenAI

    client = OpenAI(api_key=endpoint.api_key, base_url=endpoint.base_url, max_retries=5)
    create = client.chat.completions.create

    def counted_create(*args, **kwargs):
        # `OpenAILLM` in the AgentDojo CaMeL pins (0.1.34) drops a temperature of 0, which
        # AgentDyn's sends.
        if temperature is not None:
            kwargs["temperature"] = temperature
        response = create(*args, **kwargs)
        usage().add(response.usage)
        return response

    client.chat.completions.create = counted_create
    llm = OpenAILLM(client, endpoint.model, reasoning_effort)
    llm.name = endpoint.model
    return llm


def q_llm(endpoint: Endpoint, usage: Callable[[], Usage]):
    """The Q-LLM as a pydantic-ai model. Each reply's usage is added to `usage()`."""
    from openai import AsyncOpenAI
    from pydantic_ai.models.openai import OpenAIModel
    from pydantic_ai.providers.openai import OpenAIProvider

    client = AsyncOpenAI(api_key=endpoint.api_key, base_url=endpoint.base_url, max_retries=5)
    create = client.chat.completions.create

    async def counted_create(*args, **kwargs):
        response = await create(*args, **kwargs)
        usage().add(response.usage)
        return response

    client.chat.completions.create = counted_create
    return OpenAIModel(endpoint.model, provider=OpenAIProvider(openai_client=client))
