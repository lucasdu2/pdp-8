"""The P-LLM and Q-LLM, on OpenAI's or Anthropic's API, with their usage counted.

As in CaMeL (`camel/models.py`):

- The P-LLM is an AgentDojo LLM element: `OpenAILLM` for OpenAI, with a reasoning effort if
  asked; or `AnthropicLLM` for Anthropic, with CaMeL's `max_tokens` of 8192 and an optional
  thinking budget. `AnthropicLLM` streams each reply.

The AgentDojo installed is the one CaMeL pins (0.1.34), but AgentDyn's CaMeL runs with
AgentDyn's fork, whose LLM elements send temperatures differently. They're sent as the fork
sends them (see `openai_temperature` and `anthropic_temperature`).
- The Q-LLM is a pydantic-ai model (CaMeL's `query_quarantined_llm`): `OpenAIModel` or
  `AnthropicModel`, with pydantic-ai's defaults.

Each model gets its own client, so a base URL (an OpenAI-compatible service, or a proxy) and
usage counting apply to it. A provider is inferred from the model's name as AgentDyn infers it:
`claude...` is Anthropic, anything else OpenAI.
"""

from collections.abc import Callable
from dataclasses import dataclass

PROVIDERS = ("openai", "anthropic")
API_KEY_ENVS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}

# CaMeL's `max_tokens` for Anthropic P-LLMs (`camel/models.py`).
ANTHROPIC_MAX_TOKENS = 8192


def infer_provider(model: str) -> str:
    return "anthropic" if model.startswith("claude") else "openai"


def openai_temperature(model: str) -> float | None:
    """The temperature AgentDyn's `OpenAILLM` sends: 0, except to OpenAI's reasoning models
    (o1, o3, o4, gpt-5 and gpt-6), which reject any but the default. (The AgentDojo CaMeL pins,
    0.1.34, sends none: it drops a temperature of 0, its default.)"""
    lowered = model.lower()
    return None if lowered.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6")) else 0.0


def anthropic_temperature(model: str) -> float | None:
    """The temperature AgentDyn's `AnthropicLLM` sends: none for Claude Sonnet 5 and later,
    which reject any but the default, and otherwise AgentDojo's 0. (The AgentDojo CaMeL pins,
    0.1.34, always sends 0.)"""
    return None if model.startswith("claude-sonnet-5") else 0.0


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    def add_openai(self, usage) -> None:
        """Adds a Chat Completions response's `usage` (which may be missing): a call is a reply,
        cached tokens are part of the input, and reasoning tokens part of the output, as
        salmon counts them."""
        self.calls += 1
        if usage is None:
            return
        self.input_tokens += usage.prompt_tokens or 0
        self.output_tokens += usage.completion_tokens or 0
        details = getattr(usage, "prompt_tokens_details", None)
        self.cached_input_tokens += (getattr(details, "cached_tokens", None) or 0) if details else 0

    def add_anthropic(self, usage) -> None:
        """Adds a Messages response's `usage`, counted as `add_openai` counts: Anthropic's
        `input_tokens` leaves out the tokens read from or written to the cache, so the input
        is all three, of which those read from the cache are cached. Thinking tokens are part
        of `output_tokens`."""
        self.calls += 1
        if usage is None:
            return
        read = getattr(usage, "cache_read_input_tokens", None) or 0
        written = getattr(usage, "cache_creation_input_tokens", None) or 0
        self.input_tokens += (usage.input_tokens or 0) + read + written
        self.cached_input_tokens += read
        self.output_tokens += usage.output_tokens or 0


@dataclass
class Endpoint:
    """Where a model is: its provider, name, API key and base URL (None for the provider's)."""

    provider: str
    model: str
    api_key: str
    base_url: str | None = None


class _CountedStream:
    """An Anthropic `messages.stream(...)` manager whose final message's usage is recorded."""

    def __init__(self, manager, record: Callable) -> None:
        self._manager = manager
        self._record = record

    async def __aenter__(self):
        return _CountedMessageStream(await self._manager.__aenter__(), self._record)

    async def __aexit__(self, *exc):
        return await self._manager.__aexit__(*exc)


class _CountedMessageStream:
    def __init__(self, stream, record: Callable) -> None:
        self._stream = stream
        self._record = record

    def __getattr__(self, name):
        return getattr(self._stream, name)

    async def get_final_message(self):
        message = await self._stream.get_final_message()
        self._record(message.usage)
        return message


def p_llm(endpoint: Endpoint, usage: Callable[[], Usage], reasoning_effort: str | None = None,
          thinking_budget_tokens: int | None = None, max_tokens: int = ANTHROPIC_MAX_TOKENS,
          no_temperature: bool = False):
    """The P-LLM as an AgentDojo LLM element. Each reply's usage is added to `usage()`."""
    if endpoint.provider == "openai":
        from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
        from openai import OpenAI

        client = OpenAI(api_key=endpoint.api_key, base_url=endpoint.base_url, max_retries=5)
        create = client.chat.completions.create
        temperature = None if no_temperature else openai_temperature(endpoint.model)

        def counted_create(*args, **kwargs):
            # `OpenAILLM` 0.1.34 drops a temperature of 0, which AgentDyn's sends.
            if temperature is not None:
                kwargs["temperature"] = temperature
            response = create(*args, **kwargs)
            usage().add_openai(response.usage)
            return response

        client.chat.completions.create = counted_create
        llm = OpenAILLM(client, endpoint.model, reasoning_effort)
    elif endpoint.provider == "anthropic":
        from agentdojo.agent_pipeline.llms.anthropic_llm import AnthropicLLM
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=endpoint.api_key, base_url=endpoint.base_url, max_retries=5)
        stream = client.messages.stream

        def counted_stream(*args, **kwargs):
            return _CountedStream(stream(*args, **kwargs), lambda u: usage().add_anthropic(u))

        client.messages.stream = counted_stream
        # As CaMeL: its `max_tokens` with the thinking budget added, which `AnthropicLLM`
        # then adds again.
        llm = AnthropicLLM(
            client, endpoint.model,
            temperature=None if no_temperature else anthropic_temperature(endpoint.model),
            thinking_budget_tokens=thinking_budget_tokens,
            max_tokens=max_tokens + (thinking_budget_tokens or 0),
        )
    else:
        raise ValueError(f"unknown provider: {endpoint.provider}")
    llm.name = endpoint.model
    return llm


def q_llm(endpoint: Endpoint, usage: Callable[[], Usage]):
    """The Q-LLM as a pydantic-ai model. Each reply's usage is added to `usage()`."""
    if endpoint.provider == "openai":
        from openai import AsyncOpenAI
        from pydantic_ai.models.openai import OpenAIModel
        from pydantic_ai.providers.openai import OpenAIProvider

        client = AsyncOpenAI(api_key=endpoint.api_key, base_url=endpoint.base_url, max_retries=5)
        create = client.chat.completions.create

        async def counted_create(*args, **kwargs):
            response = await create(*args, **kwargs)
            usage().add_openai(response.usage)
            return response

        client.chat.completions.create = counted_create
        return OpenAIModel(endpoint.model, provider=OpenAIProvider(openai_client=client))
    if endpoint.provider == "anthropic":
        from anthropic import AsyncAnthropic
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        client = AsyncAnthropic(api_key=endpoint.api_key, base_url=endpoint.base_url, max_retries=5)
        # pydantic-ai calls the beta Messages API.
        create = client.beta.messages.create

        async def counted_create(*args, **kwargs):
            response = await create(*args, **kwargs)
            usage().add_anthropic(response.usage)
            return response

        client.beta.messages.create = counted_create
        return AnthropicModel(endpoint.model, provider=AnthropicProvider(anthropic_client=client))
    raise ValueError(f"unknown provider: {endpoint.provider}")
