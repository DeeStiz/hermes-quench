"""Native Hermes provider for a local Quench server."""
import http.client
import json
import re
import threading
import time
from typing import NamedTuple

URL = "http://127.0.0.1:8090/v1"
LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


class Model(NamedTuple):
    context: int
    efforts: tuple
    default: str | None
    reasoning: bool


def parse(rows):
    found = {}
    for row in rows:
        info = row["quench"]
        if info["lane"] != "llm" or "chat" not in info["capabilities"]:
            continue
        name, length = row["id"], row["context_length"]
        t = info["thinking"]
        levels, default, kind = t["efforts"], t["default"], t["kind"]
        if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_./:+@-]{0,255}", name)
                or name in found or type(length) is not int or not 0 < length <= 16_777_216
                or kind not in ("levels", "switch", "never", "always")
                or not isinstance(levels, list) or not set(levels).issubset(LEVELS)
                or bool(levels) != (kind in ("switch", "levels"))
                or (default not in levels if levels else default is not None)
                or t["can_disable"] is not ("none" in levels)):
            raise ValueError("Invalid Quench metadata")
        found[name] = Model(length, tuple(v for v in LEVELS if v in levels),
                            default, kind != "never")
    if not found:
        raise ValueError("Empty Quench chat catalog")
    return found


def fetch(timeout):
    # No proxies, redirects, or credentials on the discovery path.
    conn = http.client.HTTPConnection("127.0.0.1", 8090, timeout=min(timeout, 2))
    try:
        conn.request("GET", "/v1/models")
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"Quench returned HTTP {response.status}")
        raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("Oversize catalog")
        return parse(json.loads(raw)["data"])
    finally:
        conn.close()


_lock = threading.Lock()
_models = {}
_until = 0.0


def catalog(force=False, timeout=2, strict=False):
    global _models, _until
    with _lock:
        if force or strict or time.monotonic() >= _until:
            try:
                _models = fetch(timeout)
            except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, RecursionError):
                _until = time.monotonic() + 5
                if strict:
                    raise
            else:
                _until = time.monotonic() + 30
        return _models


def local(route):
    return (str(route.get("base_url", "")).rstrip("/") == URL
            and route.get("api_mode", "chat_completions") == "chat_completions")


def account_status():
    from hermes_cli.config_store import ConfigStore
    config = ConfigStore.active().read("raw", on_error="raise", backup=False)
    route = (config.get("providers") or {}).get("quench") or {}
    count = len(route.get("models") or []) if local(route) else 0
    label = f"Local Quench · {count} configured models" if count else "Run hermes auth add quench"
    return {"logged_in": bool(count), "source": "quench", "source_label": label}


def sync(*, create=False):
    from hermes_cli.config_store import ConfigStore
    store = ConfigStore.active()
    version = store.cas_version()
    config = store.read("raw", on_error="raise", backup=False)
    route = (config.get("providers") or {}).get("quench")
    if route is None and not create:
        return
    if route is not None and not local(route):
        raise ValueError("Existing Quench endpoint differs from the local server")
    found = catalog(strict=True)
    patch = changes(config, route, found)
    if patch:
        store.patch_keys(set_keys=patch, expected_version=version)
    return found


def changes(config, route, found):
    if route is None:
        route = dict(name="Quench", base_url=URL, api_mode="chat_completions",
                     default_model=next(iter(found)), discover_models=False)
        patch = {"providers.quench": route}
    else:
        patch = {}
        if route.get("default_model") and route["default_model"] not in found:
            raise ValueError("Quench default model missing from catalog")
    old = route.get("models", {})
    overrides = (config.get("model_overrides") or {}).get("quench", {})
    if not isinstance(old, dict) or not isinstance(overrides, dict):
        raise ValueError("Manual model list, refusing to replace")
    models = {}
    caps = {name: dict(fields) for name, fields in overrides.items()}
    for name, model in found.items():
        fields = dict(old.get(name) or {})
        fields["context_length"] = model.context
        if model.efforts:
            fields["reasoning_efforts"] = list(model.efforts)
        else:
            fields.pop("reasoning_efforts", None)
        models[name] = fields
        caps.setdefault(name, {}).update(context_window=model.context,
                                         supports_reasoning=model.reasoning)
    for name in old.keys() - found.keys():
        if set(old[name] or {}) - {"context_length", "reasoning_efforts"}:
            models[name] = old[name]
        elif name in caps:
            for key in ("context_window", "supports_reasoning"):
                caps[name].pop(key, None)
            if not caps[name]:
                del caps[name]
    if "providers.quench" in patch:
        route["models"] = models
    elif models != old:
        patch["providers.quench.models"] = models
    if caps != overrides:
        patch["model_overrides.quench"] = caps
    if route.get("discover_models") is not False:
        patch["providers.quench.discover_models"] = False
    return patch


def auth(action, args):
    if action == "status":
        print(account_status()["source_label"])
    elif action in ("add", "refresh"):
        found = sync(create=True)
        print(f"Quench · {len(found)} chat models at {URL}")
    else:
        return False
    return True


if __package__:
    from providers import register_provider
    from providers.base import ProviderProfile

    class Quench(ProviderProfile):
        def resolve_api_key_secret(self):
            return ("quench-local", "quench:local")

        def fetch_models(self, *, api_key=None, base_url=None, timeout=8.0):
            if base_url and base_url.rstrip("/") != URL:
                return None
            return list(catalog(timeout=timeout)) or None

        def invalidate_catalog_cache(self):
            global _until
            with _lock:
                _until = 0.0

        def live_context_length(self, model, *, api_key="", base_url=""):
            if base_url and base_url.rstrip("/") != URL:
                return None
            return self.get_model_context_length(model)

        def get_model_context_length(self, model):
            row = catalog().get(model)
            return row.context if row else None

        def supported_reasoning_efforts(self, model):
            row = catalog().get(model)
            return row.efforts if row else None

        def default_reasoning_config(self, model=None):
            row = catalog().get(model)
            if row and row.default:
                return {"enabled": row.default != "none", "effort": row.default}
            return None

        def build_api_kwargs_extras(self, *, model=None, reasoning_config=None, **kwargs):
            row = catalog().get(model)
            if not row or not row.efforts or not reasoning_config:
                return {}, {}
            effort = reasoning_config.get("effort")
            if reasoning_config.get("enabled") is False:
                effort = "none"
            if effort not in row.efforts:
                effort = row.default
            return {}, {"reasoning_effort": effort}

        def sync_catalog(self):
            return sync()

    register_provider(Quench(
        name="quench", display_name="Quench", description="Local Quench chat models",
        base_url=URL, env_vars=("QUENCH_API_KEY",), ambient_credentials=True,
        picker_catalog=lambda force_refresh=False: list(catalog(force_refresh)) or None,
        account_card={"name": "Quench", "flow": "external",
                      "docs_url": "https://github.com/DeeStiz/hermes-quench"},
        account_status=account_status, auth_handler=auth,
    ))
