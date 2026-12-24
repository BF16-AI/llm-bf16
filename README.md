# llm-bf16

[![PyPI](https://img.shields.io/pypi/v/llm-bf16.svg)](https://pypi.org/project/llm-bf16/)
[![Test](https://github.com/BF16-AI/llm-bf16/actions/workflows/test.yml/badge.svg)](https://github.com/BF16-AI/llm-bf16/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/BF16-AI/llm-bf16/blob/main/LICENSE)

[LLM](https://llm.datasette.io/) plugin for models hosted by [bf16.ai](https://bf16.ai), an OpenAI-compatible inference API with 1M-token context models, prompt caching and Zero Data Retention.

"bf16" is the name of the service — it is not a reference to the bfloat16 number format.

## Installation

Install this plugin in the same environment as LLM:

```bash
llm install llm-bf16
```

## Configuration

Create an API key at [bf16.ai/dashboard/keys](https://bf16.ai/dashboard/keys) (keys start with `sk-bf16-v1-`), then store it with LLM:

```bash
llm keys set bf16
# Paste key here
```

You can also set the `BF16_API_KEY` environment variable, or pass `--key` to an individual prompt.

## Usage

All bf16.ai models are available under a `bf16/` prefix. Run `llm models -q bf16` to list them:

| LLM model ID | Notes |
| --- | --- |
| `bf16/auto` | Smart router: balances quality and latency |
| `bf16/auto:fast` | Smart router: lowest latency and output cost |
| `bf16/auto:coding` | Smart router: strongest tool use and code adherence |
| `bf16/auto:reasoning` | Smart router: reasoning-capable models only |
| `bf16/deepseek/deepseek-v4.1-flash-uncensored` | DeepSeek V4.1 Flash 1214 (131K max output, native parallel tools, `$0.14/$0.55` uncached — below Official Peak & Off-Peak*; cache `$0.045` priced separately) |
| `bf16/deepseek/deepseek-v4.1-flash-uncensored-fast` | DeepSeek V4.1 Flash 1214 Fast (~200+ tok/s / ~3× faster decode on 1214 weights, `$0.28/$1.12`) |
| `bf16/moonshotai/kimi-k3.1-pro-uncensored` | Kimi K3.1 Pro |
| `bf16/qwen/qwen4-35b-a3b-uncensored` | Qwen4 35B A3B |
| `bf16/zai-org/glm-5.3-flash-uncensored` | GLM 5.3 Flash |
| `bf16/zai-org/glm-5.3-uncensored` | GLM 5.3 (text only, no image input) |
| `bf16/zai-org/glm-5.4-uncensored` | GLM-5.4 (slower output than GLM-5.3, `$2.00/$4.40`) |

Every model has a 1M-token context window and supports streaming, tools, schemas and reasoning. All models except `glm-5.3-uncensored` accept image attachments. See [bf16.ai/models](https://bf16.ai/models) and [bf16.ai/pricing](https://bf16.ai/pricing) for current limits and prices.

```bash
llm -m bf16/auto 'Explain the difference between a mutex and a semaphore'

# Long-context review of a codebase
files-to-prompt src/ | llm -m bf16/auto:coding -s 'Review this code for injection and auth bugs'

# Images
llm -m bf16/moonshotai/kimi-k3.1-pro-uncensored 'Describe this diagram' -a architecture.png

# Structured output
llm -m bf16/auto --schema 'name, role, motivation' 'Invent a character for a heist novel'

# Tools
llm -m bf16/auto:coding --functions 'def add(a: int, b: int) -> int: return a + b' 'What is 1234 + 4321?' --td

# Reasoning effort
llm -m bf16/auto:reasoning -o reasoning_effort high 'Prove that there are infinitely many primes'
```

Set a default model:

```bash
llm models default bf16/auto
```

The models also work from Python:

```python
import llm

model = llm.get_model("bf16/auto")
print(model.prompt("Write a haiku about prompt caching").text())
```

## Commands

```bash
llm bf16 models           # list bf16.ai models and their capabilities
llm bf16 models --json    # the same, as JSON
llm bf16 default          # print the current default flagship model ID
llm bf16 refresh          # fetch the latest catalog from /v1/cli-manifest.json (fallback /v1/models)
llm bf16 account          # show the balance and tier for your key
```

The plugin ships with a snapshot of the model catalog so it works offline and never makes network calls at start-up. `llm bf16 refresh` downloads the live manifest from `GET /v1/cli-manifest.json` (with automatic fallback to `GET /v1/models`, no key required) and caches it as `bf16_models.json` in LLM's user directory (`dirname "$(llm logs path)"`). Delete that file to return to the bundled list.

## Development

```bash
cd llm-bf16
python -m venv venv
source venv/bin/activate
pip install -e '.[test]'
pytest
```

The tests run against a local fake HTTP server and never contact the real API.

## Links

- Docs: [bf16.ai/docs](https://bf16.ai/docs)
- Error reference: [bf16.ai/docs/errors](https://bf16.ai/docs/errors)
- Privacy: [bf16.ai/legal/privacy](https://bf16.ai/legal/privacy)

## License

Apache-2.0
