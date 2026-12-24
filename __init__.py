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


def account_status():
    from hermes_cli.config import get_env_value
    ready = get_env_value("QUENCH_API_KEY") == "quench-local"
    label = "Local Quench · native" if ready else "Run hermes auth add quench"
    return {"logged_in": ready, "source": "quench", "source_label": label}


def auth(action, args):
    if action == "status":
        print(account_status()["source_label"])
    elif action in ("add", "refresh"):
        from hermes_cli.config import get_env_value, save_env_value
        from hermes_cli.models import cached_provider_model_ids
        from hermes_cli.config_store import ConfigStore
        config = ConfigStore.active().read("raw", on_error="raise", backup=False)
        if "quench" in (config.get("providers") or {}):
            raise ValueError("Back up and remove the named Quench endpoint first (see README)")
        found = catalog(strict=True)
        # Hermes requires a profile-local value to list an explicitly configured
        # API provider. Never overwrite credentials, even for a keyless server.
        if get_env_value("QUENCH_API_KEY") not in (None, "", "quench-local"):
            raise ValueError("QUENCH_API_KEY already configured")
        if not account_status()["logged_in"]:
            save_env_value("QUENCH_API_KEY", "quench-local")
        if not account_status()["logged_in"]:
            raise ValueError("Could not register local Quench in the Hermes profile")
        cached_provider_model_ids("quench", force_refresh=True)
        print(f"Quench · {len(found)} native chat models at {URL}")
    else:
        return False
    return True


class Capabilities(dict):
    """Hermes looks up profile.model_capabilities.get(model) on demand."""
    def get(self, model, default=None):
        row = catalog().get(model)
        if row is None:
            return default
        return {"context_window": row.context, "supports_reasoning": row.reasoning}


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
            if account_status()["logged_in"]:
                from hermes_cli.models import cached_provider_model_ids
                cached_provider_model_ids("quench", force_refresh=True)

        def quench_metadata(self, model):
            return catalog().get(model)

    register_provider(Quench(
        aliases=("custom:quench",), catalog_aliases=True,
        name="quench", display_name="Quench", description="Local Quench chat models",
        base_url=URL, env_vars=("QUENCH_API_KEY",), ambient_credentials=True,
        picker_catalog=lambda force_refresh=False: list(catalog(force_refresh)) or None,
        account_card={"name": "Quench", "flow": "external",
                      "docs_url": "https://github.com/DeeStiz/hermes-quench"},
        model_capabilities=Capabilities(), account_status=account_status, auth_handler=auth,
    ))
    from .menus import install
    install()
