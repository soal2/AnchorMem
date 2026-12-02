"""Frozen week-one build routes and official Chat Completions adaptation."""

import json

from .week1_answer import DEEPSEEK_URL, GPT_MODEL, OFFICIAL_SETTINGS, PRICING

BUILD_TOKENS = {"ours": 4096, "mem0": 4096, "memorybank": 400}
BASELINE_METHODS = ("mem0", "memorybank")


def build_routes(config, baseline_methods=()):
    baseline_methods = set(baseline_methods)
    if baseline_methods - set(BASELINE_METHODS):
        raise ValueError("official baseline build supports only Mem0 and MemoryBank")
    llm = config.model_dump().get("llm", {})
    official = {**OFFICIAL_SETTINGS, "provider": "deepseek", "pricing": PRICING}
    gpt = {"provider": "openrouter", "name": GPT_MODEL, "base_url": "https://openrouter.ai/api/v1",
           "api_key_env": "OPENAI_API_KEY", "temperature": 0}
    ours = {**gpt, "max_output_tokens": BUILD_TOKENS["ours"]}
    if llm.get("name") == official["name"] or llm.get("base_url") == DEEPSEEK_URL or llm.get("api_key_env") == official["api_key_env"]:
        ours = {**official, "max_output_tokens": BUILD_TOKENS["ours"]}
        if any(llm.get(key) != ours[key] for key in
               ("name", "base_url", "api_key_env", "temperature", "max_output_tokens", "timeout_seconds")):
            raise ValueError("use the official DeepSeek Flash build service config")
        ours["observation_rewrite"] = {**gpt, "max_output_tokens": BUILD_TOKENS["ours"]}
    elif llm and any(llm.get(key) != ours[key] for key in ("name", "base_url", "api_key_env")):
        raise ValueError("formal VikingJev build supports the original OpenRouter GPT route or official DeepSeek")
    elif llm:
        ours.update({key: llm[key] for key in ("temperature", "max_output_tokens")})
    return {"ours": ours, **{
        method: {**(official if method in baseline_methods else gpt),
                 "max_output_tokens": BUILD_TOKENS[method]}
        for method in BASELINE_METHODS
    }}


def official_build_body(method, payload):
    common = {"model", "messages", "temperature", "max_tokens", "response_format", "stream"}
    extras = {"ours": set(), "mem0": {"top_p"},
              "memorybank": {"top_p", "stop", "frequency_penalty", "presence_penalty", "n"}}
    if (set(payload) - common - extras[method] or payload.get("stream", False) is not False
            or payload.get("n", 1) != 1 or payload.get("temperature") != 0
            or type(payload.get("max_tokens")) is not int or payload["max_tokens"] != BUILD_TOKENS[method]):
        raise ValueError("unsupported official build parameters")
    messages = payload.get("messages")
    if (not isinstance(messages, list) or not messages or any(
            not isinstance(message, dict) or set(message) != {"role", "content"}
            or message["role"] not in {"system", "user"} or not isinstance(message["content"], str)
            for message in messages)):
        raise ValueError("official build requires text prompts")
    body = {**payload, "thinking": OFFICIAL_SETTINGS["thinking"], "stream": False}
    response_format = body.get("response_format")
    if method == "ours":
        descriptor = response_format.get("json_schema") if isinstance(response_format, dict) else None
        if (not isinstance(descriptor, dict) or response_format.get("type") != "json_schema"
                or descriptor.get("name") != "grounded_facts"):
            raise ValueError("official VikingJev build requires the grounded facts schema")
        schema = descriptor.get("schema")
        if not isinstance(schema, dict) or messages[0]["role"] != "system":
            raise ValueError("official VikingJev build requires a system prompt and schema")
        body["messages"] = [
            {**messages[0], "content": messages[0]["content"] +
             "\nReturn one JSON object conforming to this schema: " + json.dumps(schema, ensure_ascii=False)},
            *messages[1:],
        ]
        body["response_format"] = {"type": "json_object"}
    elif method == "mem0":
        if (response_format != {"type": "json_object"}
                or [message["role"] for message in messages] not in (["system", "user"], ["user"])):
            raise ValueError("official Mem0 build requires the pinned extract or update JSON prompt")
    elif response_format is not None:
        raise ValueError("official MemoryBank build requires a text summary")
    body.pop("n", None)  # DeepSeek Chat Completions returns one choice by default.
    return body


def validate_build_content(method, body, content):
    if method == "memorybank":
        return
    result = json.loads(content)
    field = "memory" if method == "mem0" and len(body["messages"]) == 1 else "facts"
    if not isinstance(result, dict) or set(result) != {field} or not isinstance(result[field], list):
        raise ValueError("invalid official build JSON envelope")
    if method == "mem0":
        for item in result[field]:
            if field == "facts":
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("invalid Mem0 fact")
            elif (not isinstance(item, dict) or not isinstance(item.get("text"), str)
                  or not item["text"].strip() or not isinstance(item.get("id"), str)
                  or item.get("event") not in ("ADD", "UPDATE", "DELETE", "NONE")
                  or (item["event"] == "UPDATE" and not isinstance(item.get("old_memory"), str))):
                raise ValueError("invalid Mem0 memory action")
