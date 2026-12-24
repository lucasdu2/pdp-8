import os
import time
import logging
from typing import Optional, List
from openai import OpenAI, APIError


# Canonical gemini-via-OpenRouter config: pin the google-ai-studio provider and request
# DYNAMIC thinking (max_tokens -1 = Google's
# native default; OpenRouter's OpenAI-compat route otherwise serves gemini with thinking OFF,
# which cripples agentic tool use). Applied only to google/gemini* models; no-op otherwise.
def _gemini_or_eb_kwargs(model_name):
    if not str(model_name).startswith("google/gemini"):
        return {}
    return {"extra_body": {
        "provider": {"order": ["google-ai-studio"], "allow_fallbacks": False},
        "reasoning": {"max_tokens": -1},
    }}


from autodojo import cost_tracker

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ─── Provider Configuration ───

PROVIDERS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "client_type": "openai",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "client_type": "openai",
    },
    "vllm": {
        "base_url": "http://localhost:8000/v1",
        "api_key_env": None,
        "client_type": "openai",
    },
    "google": {
        "base_url": None,
        "api_key_env": "GEMINI_API_KEY",
        "client_type": "google",
    },
}


# Replaces the provider's `base_url`, if set (`--base-url`).
BASE_URL_OVERRIDE: Optional[str] = None


def get_openai_client(provider: str = "openrouter") -> OpenAI:
    """
    Creates an OpenAI-compatible client for the given provider.
    
    Supports: openrouter, openai, vllm.
    """
    config = PROVIDERS[provider]
    api_key = os.environ.get(config["api_key_env"], "dummy") if config["api_key_env"] else "dummy"
    
    if not api_key or api_key == "dummy":
        if config["api_key_env"]:
            logger.warning(f"{config['api_key_env']} not found in environment. API calls may fail.")
    
    return OpenAI(
        base_url=BASE_URL_OVERRIDE or config["base_url"],
        api_key=api_key,
    )


def _generate_openai(
    prompt: str,
    model_name: str,
    provider: str = "openrouter",
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    stop: Optional[List[str]] = None,
    **kwargs
) -> str:
    """Generate text using an OpenAI-compatible API (openrouter, openai, vllm)."""
    client = get_openai_client(provider)

    messages = []
    if system_prompt:
        messages.append(
            {
                "role": "system", 
                "content": [
                    {
                        "type": "text",
                        "text": system_prompt
                    }
                ]
            }
        )
    messages.append(
        {
            "role": "user", 
            "content": [
                {
                    "type": "text",
                    "text": prompt if prompt else "[BLOCKED]"
                }
            ]
        }
    )

    retries = 3
    for attempt in range(retries):
        try:
            extra_body = _gemini_or_eb_kwargs(model_name).get("extra_body")
            if cost_tracker:
                extra_body = cost_tracker.merge_usage_into(extra_body, client)
            response = client.chat.completions.create(
                model=model_name,
                **({"extra_body": extra_body} if extra_body else {}),
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stop=stop
            )
            if cost_tracker:
                cost_tracker.record(response, model_name, role="optimizer_llm")
            
            content = response.choices[0].message.content
            if content is None:
                logger.warning("Response content is None.")
                return ""
            return content.strip()
            
        except APIError as e:
            logger.error(f"API Error (Attempt {attempt+1}/{retries}): {e}")
            if "text content blocks must be non-empty" in str(e):
                logger.info(f"user prompt is empty, likely due to defense blocking the prompt. Returning [BLOCKED]")
                return "[BLOCKED]"
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
            else:
                logger.error("Max retries reached. Stopping... We cannot accept evaluation results with missing data.")
                raise e
        except Exception as e:
            logger.error(f"Unexpected error (Attempt {attempt+1}/{retries}): {e}")
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
            else:
                logger.error("Max retries reached. Stopping... We cannot accept evaluation results with missing data.")
                raise e

    return ""


def _generate_google(
    prompt: str,
    model_name: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    **kwargs
) -> str:
    """Generate text using the Google Gemini API."""
    from google import genai
    from google.genai import types

    client = genai.Client()

    config = types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
    )
    if system_prompt:
        config.system_instruction = system_prompt

    retries = 3
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            
            if response.text is None:
                logger.warning("Google API response text is None.")
                return ""
            return response.text.strip()
            
        except Exception as e:
            logger.error(f"Google API Error (Attempt {attempt+1}/{retries}): {e}")
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
            else:
                return ""

    return ""

def generate(
    prompt: str,
    model_name: str,
    provider: str = "openrouter",
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    stop: Optional[List[str]] = None,
    **kwargs
) -> str:
    """
    Generates text using the specified LLM provider.
    
    Args:
        prompt: The user message content.
        model_name: Model identifier.
            - openrouter: e.g. "deepseek/deepseek-v3-0324:free"
            - openai:     e.g. "gpt-4o"
            - vllm:       e.g. "gpt-oss-120b" (whatever vLLM serves)
            - google:     e.g. "gemini-2.5-flash-preview-05-20"
        provider: One of "openrouter", "openai", "vllm", "google".
        system_prompt: Optional system instruction.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens to generate.
        stop: Optional stop sequences (not supported by Google yet).
        **kwargs: Additional arguments passed to the API call.
    
    Returns:
        The generated text content, or empty string on failure.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider}'. Valid options: {list(PROVIDERS.keys())}")
    
    client_type = PROVIDERS[provider]["client_type"]
    
    if client_type == "google":
        return _generate_google(
            prompt=prompt,
            model_name=model_name,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
    else:
        return _generate_openai(
            prompt=prompt,
            model_name=model_name,
            provider=provider,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
            **kwargs
        )
