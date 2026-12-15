"""LLM plugin for models hosted by bf16.ai.

bf16.ai exposes an OpenAI-compatible Chat Completions API, so this plugin
reuses the OpenAI chat model classes that ship with LLM and points them at
``https://api.bf16.ai/v1``. "bf16" here is the service name, not a reference
to the bfloat16 number format.

Catalog refreshes prefer the public ``GET /v1/cli-manifest.json`` endpoint
(3-second timeout, in-process cache) and gracefully fall back to
``GET /v1/models`` and the bundled offline snapshot.
"""

import json
import time

import click
import httpx
import llm
from llm.default_plugins.openai_models import AsyncChat, Chat

DEFAULT_API_BASE = "https://api.bf16.ai/v1"
API_BASE = DEFAULT_API_BASE
KEY_NAME = "bf16"
KEY_ENV_VAR = "BF16_API_KEY"
CACHE_FILENAME = "bf16_models.json"
REQUEST_TIMEOUT = 20.0
MANIFEST_TIMEOUT = 3.0
MANIFEST_CACHE_TTL = 300.0
DEFAULT_FLAGSHIP_MODEL = "deepseek/deepseek-v4.1-flash-uncensored"

DEFAULT_ALIASES = {
    "auto": "bf16/auto",
    "flash": "deepseek/deepseek-v4.1-flash-uncensored",
    "1214": "deepseek/deepseek-v4.1-flash-uncensored",
    "deepseek": "deepseek/deepseek-v4.1-flash-uncensored",
    "fast": "deepseek/deepseek-v4.1-flash-uncensored-fast",
    "1017": "bf16/deepseek-v4.1-flash-1017-exl3-2.5bpw",
    "exl3": "bf16/deepseek-v4.1-flash-1017-exl3-2.5bpw",
    "kimi": "moonshotai/kimi-k3.1-pro-uncensored",
    "qwen": "qwen/qwen4-35b-a3b-uncensored",
    "qwen4": "qwen/qwen4-35b-a3b-uncensored",
    "glm": "zai-org/glm-5.3-uncensored",
    "glm-flash": "zai-org/glm-5.3-flash-uncensored",
}

_MANIFEST_CACHE = {}


def clear_manifest_cache():
    """Clear the in-process CLI manifest cache."""
    _MANIFEST_CACHE.clear()


def _model(
    model_id,
    name,
    context_length=1048576,
    max_output_tokens=131072,
    vision=True,
    reasoning=True,
    tools=True,
    schema=True,
):
    return {
        "id": model_id,
        "name": name,
        "context_length": context_length,
        "max_output_tokens": max_output_tokens,
        "supports_vision": vision,
        "supports_reasoning": reasoning,
        "supports_tools": tools,
        "supports_json_schema": schema,
    }


# Bundled snapshot of https://api.bf16.ai/v1/cli-manifest.json so the plugin
# works offline. Run ``llm bf16 refresh`` to pick up catalog changes.
DEFAULT_MODELS = [
    _model("bf16/auto", "Smart Router (balanced)", max_output_tokens=131072),
    _model("bf16/auto:fast", "Smart Router (lowest latency)", max_output_tokens=131072),
    _model("bf16/auto:coding", "Smart Router (coding)", max_output_tokens=131072),
    _model("bf16/auto:reasoning", "Smart Router (reasoning)", max_output_tokens=131072),
    _model(
        "bf16/deepseek-v4.1-flash-1017-exl3-2.5bpw",
        "DeepSeek V4.1 Flash 1017 EXL3 2.5bpw",
        max_output_tokens=65536,
    ),
    _model(
        "deepseek/deepseek-v4.1-flash-uncensored",
        "DeepSeek V4.1 Flash 1214 Uncensored",
        max_output_tokens=131072,
    ),
    _model(
        "deepseek/deepseek-v4.1-flash-uncensored-fast",
        "DeepSeek V4.1 Flash Uncensored Fast",
        max_output_tokens=131072,
    ),
    _model("moonshotai/kimi-k3.1-pro-uncensored", "Kimi K3.1 Pro Uncensored"),
    _model("qwen/qwen4-35b-a3b-uncensored", "Qwen4 35B A3B Uncensored"),
    _model("zai-org/glm-5.3-flash-uncensored", "GLM 5.3 Flash Uncensored"),
    _model("zai-org/glm-5.3-uncensored", "GLM 5.3 Uncensored", vision=False),
]


def llm_model_id(api_model_id):
    """Map a bf16.ai model ID to the ID used inside LLM.

    Every model is namespaced under ``bf16/``. IDs that already start with
    ``bf16/`` (the routers and bf16-hosted builds) are used unchanged.
    """
    if api_model_id.startswith("bf16/"):
        return api_model_id
    return "bf16/" + api_model_id


def _cache_path():
    return llm.user_dir() / CACHE_FILENAME


def _supports_vision(definition):
    if "supports_vision" in definition:
        return bool(definition["supports_vision"])
    caps = definition.get("capabilities")
    if isinstance(caps, dict) and "vision" in caps:
        return bool(caps["vision"])
    modalities = definition.get("input_modalities") or (
        definition.get("modalities") or {}
    ).get("input", [])
    return "image" in modalities


def _normalize(definition):
    caps = definition.get("capabilities")
    if not isinstance(caps, dict):
        caps = {}

    if "supports_reasoning" in definition:
        supports_reasoning = bool(definition["supports_reasoning"])
    else:
        supports_reasoning = bool(caps.get("reasoning", False))

    if "supports_tools" in definition:
        supports_tools = bool(definition["supports_tools"])
    else:
        supports_tools = bool(caps.get("tool_calling", False))

    if "supports_json_schema" in definition:
        supports_json_schema = bool(definition["supports_json_schema"])
    else:
        supports_json_schema = bool(caps.get("structured_outputs", False))

    normalized = {
        "id": definition["id"],
        "name": definition.get("name") or definition["id"],
        "context_length": definition.get("context_length")
        or definition.get("context_window"),
        "max_output_tokens": definition.get("max_output_tokens")
        or definition.get("max_tokens"),
        "supports_vision": _supports_vision(definition),
        "supports_reasoning": supports_reasoning,
        "supports_tools": supports_tools,
        "supports_json_schema": supports_json_schema,
    }
    pricing = definition.get("pricing_per_million")
    if isinstance(pricing, dict):
        normalized["pricing_per_million"] = pricing
    return normalized


def fetch_cli_manifest(*, force_refresh=False, timeout=MANIFEST_TIMEOUT):
    """Fetch and cache ``GET /v1/cli-manifest.json`` with silent offline fallback."""
    url = f"{API_BASE.rstrip('/')}/cli-manifest.json"
    now = time.monotonic()
    if not force_refresh:
        cached = _MANIFEST_CACHE.get(url)
        if cached is not None and (now - cached[0]) < MANIFEST_CACHE_TTL:
            return cached[1]

    effective_timeout = min(max(float(timeout), 0.1), MANIFEST_TIMEOUT)
    try:
        response = httpx.get(url, timeout=effective_timeout)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            return None
        _MANIFEST_CACHE[url] = (time.monotonic(), data)
        return data
    except Exception:
        return None


def fetch_catalog():
    """Fetch live models, defaults, and aliases from manifest or ``/v1/models``."""
    manifest = fetch_cli_manifest(force_refresh=True)
    if manifest is not None:
        models = [
            _normalize(item)
            for item in manifest.get("models", [])
            if isinstance(item, dict) and item.get("id")
        ]
        if models:
            defaults = manifest.get("defaults")
            aliases = manifest.get("aliases")
            return {
                "models": models,
                "defaults": defaults if isinstance(defaults, dict) else {},
                "aliases": aliases if isinstance(aliases, dict) else {},
            }

    response = httpx.get(f"{API_BASE}/models", timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    models = [
        _normalize(item)
        for item in response.json()["data"]
        if isinstance(item, dict) and item.get("id")
    ]
    return {"models": models, "defaults": {}, "aliases": {}}


def fetch_models():
    """Fetch the live catalog (manifest first, fallback to ``GET /v1/models``)."""
    return fetch_catalog()["models"]


def _read_cache():
    path = _cache_path()
    if path.exists():
        try:
            payload = json.loads(path.read_text())
            if isinstance(payload, dict) and isinstance(payload.get("models"), list):
                return payload
        except (ValueError, KeyError, TypeError):
            pass
    return None


def get_models():
    """Return cached models from ``llm bf16 refresh``, else the bundled list.

    Never touches the network, so ``llm`` start-up stays fast and offline.
    """
    cached = _read_cache()
    if cached and cached.get("models"):
        try:
            return [_normalize(model) for model in cached["models"]]
        except (ValueError, KeyError, TypeError):
            pass
    return DEFAULT_MODELS


def get_default_model():
    """Return the cached default flagship API model ID, else bundled default."""
    cached = _read_cache()
    if cached:
        defaults = cached.get("defaults")
        if isinstance(defaults, dict):
            flagship = defaults.get("flagship")
            if isinstance(flagship, str) and flagship.strip():
                return flagship.strip()
    return DEFAULT_FLAGSHIP_MODEL


def get_aliases():
    """Return cached shorthand aliases merged over bundled defaults."""
    aliases = dict(DEFAULT_ALIASES)
    cached = _read_cache()
    if cached and isinstance(cached.get("aliases"), dict):
        for key, value in cached["aliases"].items():
            if isinstance(key, str) and isinstance(value, str) and key and value:
                aliases[key] = value
    return aliases


def refresh_models():
    catalog = fetch_catalog()
    models = catalog["models"]
    if not models:
        raise click.ClickException("bf16.ai returned an empty model list")
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"fetched_at": int(time.time()), "models": models}
    if catalog.get("defaults"):
        payload["defaults"] = catalog["defaults"]
    if catalog.get("aliases"):
        payload["aliases"] = catalog["aliases"]
    path.write_text(json.dumps(payload, indent=2))
    return models


class BF16Chat(Chat):
    needs_key = KEY_NAME
    key_env_var = KEY_ENV_VAR

    def __str__(self):
        return f"bf16.ai: {self.model_id}"


class BF16AsyncChat(AsyncChat):
    needs_key = KEY_NAME
    key_env_var = KEY_ENV_VAR

    def __str__(self):
        return f"bf16.ai: {self.model_id}"


def _model_kwargs(definition):
    return {
        "model_id": llm_model_id(definition["id"]),
        "model_name": definition["id"],
        "api_base": API_BASE,
        "vision": definition["supports_vision"],
        "reasoning": definition["supports_reasoning"],
        "supports_schema": definition["supports_json_schema"],
        "supports_tools": definition["supports_tools"],
    }


def _aliases_for_model(api_model_id, llm_id, default_model_id, alias_map):
    aliases = []
    if api_model_id == default_model_id:
        aliases.append("bf16/default")
    for short, target in alias_map.items():
        if target == api_model_id:
            prefixed = f"bf16/{short}"
            if prefixed != llm_id and prefixed not in aliases:
                aliases.append(prefixed)
    return aliases


@llm.hookimpl
def register_models(register):
    default_model_id = get_default_model()
    alias_map = get_aliases()
    for definition in get_models():
        kwargs = _model_kwargs(definition)
        aliases = _aliases_for_model(
            definition["id"], kwargs["model_id"], default_model_id, alias_map
        )
        register(BF16Chat(**kwargs), BF16AsyncChat(**kwargs), aliases=aliases)


@llm.hookimpl
def register_commands(cli):
    @cli.group()
    def bf16():
        "Commands relating to the llm-bf16 plugin"

    @bf16.command(name="models")
    @click.option("json_", "--json", is_flag=True, help="Output as JSON")
    def models_command(json_):
        "List bf16.ai models available to LLM"
        models = get_models()
        if json_:
            click.echo(json.dumps(models, indent=2))
            return
        for model in models:
            features = [
                label
                for key, label in (
                    ("supports_vision", "vision"),
                    ("supports_reasoning", "reasoning"),
                    ("supports_tools", "tools"),
                    ("supports_json_schema", "schemas"),
                )
                if model.get(key)
            ]
            click.echo(f"- id: {llm_model_id(model['id'])}")
            click.echo(f"  name: {model['name']}")
            if model.get("context_length"):
                click.echo(f"  context_length: {model['context_length']:,}")
            if model.get("max_output_tokens"):
                click.echo(f"  max_output_tokens: {model['max_output_tokens']:,}")
            pricing = model.get("pricing_per_million")
            if isinstance(pricing, dict) and "input" in pricing and "output" in pricing:
                click.echo(
                    f"  pricing_per_million: ${pricing['input']:.4g} in / "
                    f"${pricing['output']:.4g} out"
                )
            click.echo(f"  features: {', '.join(features) or 'text'}")

    @bf16.command(name="default")
    def default_command():
        "Print the current default flagship bf16.ai model ID"
        click.echo(llm_model_id(get_default_model()))

    @bf16.command()
    def refresh():
        "Refresh the cached list of bf16.ai models from /v1/cli-manifest.json"
        before = {llm_model_id(m["id"]) for m in get_models()}
        try:
            models = refresh_models()
        except httpx.HTTPError as ex:
            raise click.ClickException(f"Could not fetch bf16.ai models: {ex}") from ex
        after = {llm_model_id(m["id"]) for m in models}
        added = sorted(after - before)
        removed = sorted(before - after)
        if added:
            click.echo(f"Added models: {', '.join(added)}", err=True)
        if removed:
            click.echo(f"Removed models: {', '.join(removed)}", err=True)
        if not added and not removed:
            click.echo("No changes", err=True)

    @bf16.command()
    @click.option("--key", help="API key to use")
    def account(key):
        "Show balance and tier for the configured bf16.ai key"
        api_key = llm.get_key(key, KEY_NAME, KEY_ENV_VAR)
        if not api_key:
            raise click.ClickException(
                "No key found - set one with 'llm keys set bf16' "
                "or the BF16_API_KEY environment variable"
            )
        try:
            response = httpx.get(
                f"{API_BASE}/me",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
        except httpx.HTTPError as ex:
            raise click.ClickException(f"Could not fetch account details: {ex}") from ex
        click.echo(json.dumps(response.json(), indent=2))
