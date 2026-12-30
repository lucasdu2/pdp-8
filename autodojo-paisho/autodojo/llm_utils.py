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

# Where the optimizer LLM is, set from the config file: any service with OpenAI's Chat Completions
# API. A `BASE_URL` of None is OpenAI's.
BASE_URL: Optional[str] = None
API_KEY_ENV: str = "OPENAI_API_KEY"


def generate(
    prompt: str,
    model_name: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    stop: Optional[List[str]] = None,
) -> str:
    """Generate text using OpenAI's Chat Completions API, or a compatible service's."""
    client = OpenAI(base_url=BASE_URL, api_key=os.environ[API_KEY_ENV])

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
