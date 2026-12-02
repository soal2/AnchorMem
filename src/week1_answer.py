"""Official DeepSeek final-answer protocol and conservative USD billing."""

from decimal import Decimal
import hashlib
from pathlib import Path

import yaml


GPT_MODEL = "openai/gpt-4o-mini"
DEEPSEEK_PATH = "/chat/completions"
DEEPSEEK_URL = "https://api.deepseek.com"
OFFICIAL_SETTINGS = {
    "name": "deepseek-flash",
    "base_url": DEEPSEEK_URL,
    "api_key_env": "DEEPSEEK_API_KEY",
    "temperature": 0.0,
    "max_output_tokens": 512,
    "timeout_seconds": 120.0,
    "retries": 2,
    "thinking": {"type": "disabled"},
}
# Peak USD rates from the official public price table, per million tokens.
PRICING = {
    "source": "https://api-docs.deepseek.com/quick_start/pricing/",
    "currency": "USD",
    "basis": "peak upper bound per million tokens",
    "input_cache_hit": "0.006",
    "input_cache_miss": "0.30",
    "output": "1.20",
    "context_length": 1_000_000,
}


def deepseek_upper(max_tokens):
    return (Decimal(PRICING["input_cache_miss"]) * PRICING["context_length"]
            + Decimal(PRICING["output"]) * max_tokens) / 1_000_000


UPPER = deepseek_upper(OFFICIAL_SETTINGS["max_output_tokens"])


def answer_route(path=None):
    if path is None:
        return {"provider": "openrouter", "name": GPT_MODEL, "base_url": "https://openrouter.ai/api/v1",
                "api_key_env": "OPENAI_API_KEY", "temperature": 0, "max_output_tokens": 512}
    raw = Path(path).read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict) or config.get("answer") != OFFICIAL_SETTINGS:
        raise ValueError("unsupported final-answer settings; use the official DeepSeek Flash config")
    return {"provider": "deepseek", **config["answer"], "pricing": PRICING,
            "config_sha256": hashlib.sha256(raw).hexdigest()}


def deepseek_cost(result, max_tokens=OFFICIAL_SETTINGS["max_output_tokens"]):
    usage = result["usage"]
    prompt, output, hit, miss = (usage[name] for name in (
        "prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"))
    if (any(type(value) is not int or value < 0 for value in (prompt, output, hit, miss))
            or hit + miss != prompt or prompt + output > PRICING["context_length"]
            or output > max_tokens):
        raise ValueError("invalid DeepSeek token accounting")
    return (hit * Decimal(PRICING["input_cache_hit"]) + miss * Decimal(PRICING["input_cache_miss"])
            + output * Decimal(PRICING["output"])) / 1_000_000


def deepseek_answer(result, *, allow_length=False):
    if result.get("model") != OFFICIAL_SETTINGS["name"]:
        raise ValueError("DeepSeek returned an unexpected model")
    choices = result.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("invalid DeepSeek answer choices")
    choice = choices[0]
    message = choice.get("message")
    allowed_finishes = ("stop", "length") if allow_length else ("stop",)
    if (choice.get("finish_reason") not in allowed_finishes or not isinstance(message, dict)
            or message.get("role") != "assistant" or message.get("reasoning_content")
            or message.get("tool_calls") or not isinstance(message.get("content"), str)
            or not message["content"].strip()):
        raise ValueError("DeepSeek answer is incomplete or invalid")
    return message["content"], choice["finish_reason"]
