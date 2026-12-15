import json

import llm
import pytest
from click.testing import CliRunner
from llm.cli import cli

import llm_bf16
from conftest import TEST_KEY

CHAT = "/v1/chat/completions"

EXPECTED_MODEL_IDS = [
    "bf16/auto",
    "bf16/auto:fast",
    "bf16/auto:coding",
    "bf16/auto:reasoning",
    "bf16/deepseek-v4.1-flash-1017-exl3-2.5bpw",
    "bf16/deepseek/deepseek-v4.1-flash-uncensored",
    "bf16/deepseek/deepseek-v4.1-flash-uncensored-fast",
    "bf16/moonshotai/kimi-k3.1-pro-uncensored",
    "bf16/qwen/qwen4-35b-a3b-uncensored",
    "bf16/zai-org/glm-5.3-flash-uncensored",
    "bf16/zai-org/glm-5.3-uncensored",
]


def completion(message, finish_reason="stop"):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1793491200,
        "model": "bf16/auto",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
    }


def sse(chunks):
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return (body + "data: [DONE]\n\n").encode("utf-8")


def chunk(delta, finish_reason=None):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 1793491200,
        "model": "bf16/auto",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def bf16_model_ids():
    return [
        model.model_id
        for model in llm.get_models()
        if isinstance(model, llm_bf16.BF16Chat)
    ]


def test_registers_all_models():
    assert bf16_model_ids() == EXPECTED_MODEL_IDS
    async_ids = [
        model.model_id
        for model in llm.get_async_models()
        if isinstance(model, llm_bf16.BF16AsyncChat)
    ]
    assert async_ids == EXPECTED_MODEL_IDS


def test_model_capabilities():
    model = llm.get_model("bf16/moonshotai/kimi-k3.1-pro-uncensored")
    assert model.model_name == "moonshotai/kimi-k3.1-pro-uncensored"
    assert model.api_base == llm_bf16.API_BASE
    assert model.needs_key == "bf16"
    assert model.key_env_var == "BF16_API_KEY"
    assert model.supports_tools
    assert model.supports_schema
    assert "image/png" in model.attachment_types
    assert str(model) == "bf16.ai: bf16/moonshotai/kimi-k3.1-pro-uncensored"

    text_only = llm.get_model("bf16/zai-org/glm-5.3-uncensored")
    assert text_only.attachment_types == set()

    router = llm.get_model("bf16/auto")
    assert router.model_name == "bf16/auto"


def test_prompt(fake_api):
    fake_api.add(
        "POST",
        CHAT,
        json_body=completion({"role": "assistant", "content": "Hello there"}),
    )
    model = llm.get_model("bf16/auto")
    response = model.prompt("Say hello", stream=False)
    assert response.text() == "Hello there"

    request = fake_api.last()
    assert request["headers"]["authorization"] == f"Bearer {TEST_KEY}"
    body = request["json"]
    assert body["model"] == "bf16/auto"
    assert body["messages"][-1] == {"role": "user", "content": "Say hello"}
    assert body.get("stream") in (None, False)


def test_key_set_with_llm_keys(fake_api, monkeypatch, user_path):
    monkeypatch.delenv("BF16_API_KEY")
    (user_path / "keys.json").write_text(
        json.dumps({"bf16": "sk-bf16-v1-stored"}), "utf-8"
    )
    fake_api.add(
        "POST",
        CHAT,
        json_body=completion({"role": "assistant", "content": "ok"}),
    )
    model = llm.get_model("bf16/qwen/qwen4-35b-a3b-uncensored")
    assert model.prompt("hi", stream=False).text() == "ok"
    request = fake_api.last()
    assert request["headers"]["authorization"] == "Bearer sk-bf16-v1-stored"
    assert request["json"]["model"] == "qwen/qwen4-35b-a3b-uncensored"


def test_missing_key_errors(monkeypatch):
    monkeypatch.delenv("BF16_API_KEY")
    model = llm.get_model("bf16/auto")
    with pytest.raises(llm.NeedsKeyException):
        model.prompt("hi", stream=False).text()


def test_streaming(fake_api):
    fake_api.add(
        "POST",
        CHAT,
        sse_body=sse(
            [
                chunk({"role": "assistant", "content": "Hel"}),
                chunk({"content": "lo"}),
                chunk({}, finish_reason="stop"),
            ]
        ),
    )
    model = llm.get_model("bf16/auto:fast")
    response = model.prompt("Say hello")
    assert list(response) == ["Hel", "lo"]
    body = fake_api.last()["json"]
    assert body["stream"] is True
    assert body["model"] == "bf16/auto:fast"


def test_schema(fake_api):
    fake_api.add(
        "POST",
        CHAT,
        json_body=completion({"role": "assistant", "content": '{"name": "Pelican"}'}),
    )
    model = llm.get_model("bf16/auto")
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }
    response = model.prompt("Invent a bird", schema=schema, stream=False)
    assert json.loads(response.text()) == {"name": "Pelican"}
    body = fake_api.last()["json"]
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == schema


def test_tool_calls(fake_api):
    fake_api.add(
        "POST",
        CHAT,
        json_body=completion(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_cve",
                            "arguments": '{"cve_id": "CVE-2024-3094"}',
                        },
                    }
                ],
            },
            finish_reason="tool_calls",
        ),
    )

    def lookup_cve(cve_id: str) -> str:
        "Look up a CVE identifier."
        return "xz backdoor"

    model = llm.get_model("bf16/auto:coding")
    response = model.prompt("What is CVE-2024-3094?", tools=[lookup_cve], stream=False)
    response.text()
    calls = response.tool_calls()
    assert len(calls) == 1
    assert calls[0].name == "lookup_cve"
    assert calls[0].arguments == {"cve_id": "CVE-2024-3094"}
    body = fake_api.last()["json"]
    assert body["tools"][0]["function"]["name"] == "lookup_cve"


@pytest.mark.asyncio
async def test_async_prompt(fake_api):
    fake_api.add(
        "POST",
        CHAT,
        json_body=completion({"role": "assistant", "content": "async ok"}),
    )
    model = llm.get_async_model("bf16/zai-org/glm-5.3-flash-uncensored")
    response = model.prompt("hi", stream=False)
    assert await response.text() == "async ok"
    body = fake_api.last()["json"]
    assert body["model"] == "zai-org/glm-5.3-flash-uncensored"


def test_refresh_command(fake_api, user_path):
    fake_api.add(
        "GET",
        "/v1/models",
        json_body={
            "object": "list",
            "data": [
                {
                    "id": "bf16/auto",
                    "name": "Smart Router",
                    "context_length": 1048576,
                    "max_output_tokens": 65536,
                    "input_modalities": ["text", "image"],
                    "supports_reasoning": True,
                    "supports_tools": True,
                    "supports_json_schema": True,
                },
                {
                    "id": "example/new-model",
                    "name": "New Model",
                    "context_length": 262144,
                    "max_tokens": 32768,
                    "modalities": {"input": ["text"], "output": ["text"]},
                    "supports_tools": True,
                },
            ],
        },
    )
    runner = CliRunner()
    result = runner.invoke(cli, ["bf16", "refresh"])
    assert result.exit_code == 0, result.output
    assert "Added models: bf16/example/new-model" in result.output
    # No key is sent to the public catalog endpoint
    assert "authorization" not in fake_api.last()["headers"]

    cached = json.loads((user_path / "bf16_models.json").read_text("utf-8"))
    assert [m["id"] for m in cached["models"]] == ["bf16/auto", "example/new-model"]
    assert bf16_model_ids() == ["bf16/auto", "bf16/example/new-model"]
    new_model = llm.get_model("bf16/example/new-model")
    assert new_model.attachment_types == set()
    assert new_model.supports_tools
    assert not new_model.supports_schema


def test_corrupt_cache_falls_back(user_path):
    (user_path / "bf16_models.json").write_text("not json", "utf-8")
    assert bf16_model_ids() == EXPECTED_MODEL_IDS


def test_models_command():
    result = CliRunner().invoke(cli, ["bf16", "models", "--json"])
    assert result.exit_code == 0, result.output
    assert next(m["id"] for m in json.loads(result.output)) == "bf16/auto"

    result = CliRunner().invoke(cli, ["bf16", "models"])
    assert result.exit_code == 0, result.output
    assert "- id: bf16/zai-org/glm-5.3-uncensored" in result.output
    assert "context_length: 1,048,576" in result.output


def test_account_command(fake_api):
    fake_api.add(
        "GET",
        "/v1/me",
        json_body={"tier": "standard", "balance": {"available_usd": 4.2}},
    )
    result = CliRunner().invoke(cli, ["bf16", "account"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["balance"]["available_usd"] == 4.2
    request = fake_api.last()
    assert request["headers"]["authorization"] == f"Bearer {TEST_KEY}"


def test_account_command_without_key(monkeypatch):
    monkeypatch.delenv("BF16_API_KEY")
    result = CliRunner().invoke(cli, ["bf16", "account"])
    assert result.exit_code == 1
    assert "llm keys set bf16" in result.output


def test_llm_model_id():
    assert llm_bf16.DEFAULT_API_BASE == "https://api.bf16.ai/v1"
    assert llm_bf16.llm_model_id("bf16/auto") == "bf16/auto"
    assert (
        llm_bf16.llm_model_id("qwen/qwen4-35b-a3b-uncensored")
        == "bf16/qwen/qwen4-35b-a3b-uncensored"
    )


def test_refresh_from_cli_manifest_hydrates_future_model(fake_api, user_path):
    fake_api.add(
        "GET",
        "/v1/cli-manifest.json",
        json_body={
            "schema_version": 1,
            "defaults": {"flagship": "acme/future-v9-uncensored"},
            "aliases": {"future9": "acme/future-v9-uncensored"},
            "models": [
                {
                    "id": "acme/future-v9-uncensored",
                    "name": "Acme Future V9 Uncensored",
                    "context_window": 2097152,
                    "max_output_tokens": 262144,
                    "pricing_per_million": {
                        "input": 0.11,
                        "cached_input": 0.02,
                        "output": 0.44,
                    },
                    "capabilities": {
                        "vision": True,
                        "tool_calling": True,
                        "reasoning": True,
                        "structured_outputs": True,
                    },
                },
            ],
            "clients": {"total_count": 49, "slugs": ["future-ide"]},
        },
    )

    runner = CliRunner()
    result = runner.invoke(cli, ["bf16", "refresh"])
    assert result.exit_code == 0, result.output
    assert "Added models: bf16/acme/future-v9-uncensored" in result.output

    assert bf16_model_ids() == ["bf16/acme/future-v9-uncensored"]
    future = llm.get_model("bf16/default")
    assert future.model_id == "bf16/acme/future-v9-uncensored"
    assert future.model_name == "acme/future-v9-uncensored"
    assert future.supports_tools
    assert future.supports_schema
    assert "image/png" in future.attachment_types

    via_alias = llm.get_model("bf16/future9")
    assert via_alias.model_id == "bf16/acme/future-v9-uncensored"

    default_res = runner.invoke(cli, ["bf16", "default"])
    assert default_res.exit_code == 0, default_res.output
    assert default_res.output.strip() == "bf16/acme/future-v9-uncensored"

    models_res = runner.invoke(cli, ["bf16", "models"])
    assert models_res.exit_code == 0, models_res.output
    assert "max_output_tokens: 262,144" in models_res.output
    assert "$0.11 in / $0.44 out" in models_res.output


def test_fetch_cli_manifest_caches_and_falls_back_offline(fake_api):
    fake_api.add(
        "GET",
        "/v1/cli-manifest.json",
        json_body={
            "schema_version": 1,
            "defaults": {"flagship": "acme/future-v9-uncensored"},
            "models": [{"id": "acme/future-v9-uncensored", "name": "Future V9"}],
        },
    )
    first = llm_bf16.fetch_cli_manifest()
    second = llm_bf16.fetch_cli_manifest()
    assert first == second
    assert len(fake_api.requests) == 1

    # Unreachable / failing manifest returns None silently
    llm_bf16.clear_manifest_cache()
    assert llm_bf16.fetch_cli_manifest() is None
    assert llm_bf16.get_default_model() == llm_bf16.DEFAULT_FLAGSHIP_MODEL
