"""Native Hermes provider for a local Quench server."""
import http.client
import json
import re
import threading
import time
from typing import NamedTuple

URL = "http://127.0.0.1:8090/v1"
MODEL_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_./:+@-]{0,255}")
LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


class Model(NamedTuple):
    context: int
    efforts: tuple
    default: str | None
    reasoning: bool
    architecture: str = ""


def parse(rows):
    found = {}
    for row in rows:
        info = row["quench"]
        if info["lane"] != "llm" or "chat" not in info["capabilities"]:
            continue
        name, length = row["id"], row["context_length"]
        t = info["thinking"]
        levels, default, kind = t["efforts"], t["default"], t["kind"]
        if (not MODEL_ID.fullmatch(name)
                or name in found or type(length) is not int or not 0 < length <= 16_777_216
                or kind not in ("levels", "switch", "never", "always")
                or not isinstance(levels, list) or not set(levels).issubset(LEVELS)
                or bool(levels) != (kind in ("switch", "levels"))
                or (default not in levels if levels else default is not None)
                or t["can_disable"] is not ("none" in levels)):
            raise ValueError("Invalid Quench metadata")
        found[name] = Model(length, tuple(v for v in LEVELS if v in levels),
                            default, kind != "never", info.get("architecture", ""))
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


def load_fallback(path):
    """Only local chat IDs, independent of changes to other providers' credentials."""
    try:
        with path.open("rb") as f:
            raw = f.read(2_000_001)
        if len(raw) <= 2_000_000:
            data = json.loads(raw)
            if isinstance(data, dict) and data.get("url") == URL:
                ids = data.get("models")
                if (isinstance(ids, list) and all(isinstance(m, str) and MODEL_ID.fullmatch(m) for m in ids)
                        and len(ids) == len(set(ids))):
                    return tuple(ids)
    except (OSError, ValueError, RecursionError):
        pass
    return ()


def publish_fallback(models):
    # Hermes reads fallback_models before its background catalog refresh finishes.
    # Publish a whole tuple so readers never see an empty or partially updated list.
    if _provider is None:
        return
    ids = tuple(models)
    _provider.fallback_models = ids
    # A previous write may have failed, or another process may have changed the file.
    if load_fallback(_snapshot) == ids:
        return
    try:
        from hermes_constants import mkdir_under_hermes_home
        from utils import atomic_json_write
        mkdir_under_hermes_home(_snapshot.parent)
        atomic_json_write(_snapshot, {"url": URL, "models": ids}, mode=0o600)
    except (ImportError, OSError):
        pass  # A read-only profile can still use this process's catalog.


_provider = None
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
                publish_fallback(_models)
        return _models


def account_status():
    from hermes_cli.auth import _load_auth_store
    ready = _load_auth_store().get("providers", {}).get("quench", {}).get("local_url") == URL
    label = "Local Quench · native" if ready else "Run hermes auth add quench"
    return {"logged_in": ready, "source": "quench", "source_label": label}


def remove_legacy_marker():
    """Only migrate a single exact 0.2 assignment, never a real or duplicate key."""
    from io import StringIO
    from dotenv.parser import parse_stream
    from hermes_cli import config
    key = "QUENCH_API_KEY"
    path = config.get_env_path()
    if not path.exists() or config._env_write_blocked(key, "remove"):
        return
    with config._env_write_lock(path):
        text = path.read_bytes().decode("utf-8")
        bindings = list(parse_stream(StringIO(text)))
        matches = [b for b in bindings if b.key == key]
        if len(matches) != 1 or any(b.error for b in bindings):
            return
        old = matches[0]
        if old.original.string.strip() != "QUENCH_API_KEY=quench-local":
            return
        lines = text.splitlines(keepends=True)
        index = old.original.line - 1
        # dotenv attaches preceding whitespace and blank lines to each binding.
        while index < len(lines) and not lines[index].strip():
            index += 1
        if index >= len(lines) or lines[index].strip() != "QUENCH_API_KEY=quench-local":
            return
        del lines[index]
        config._write_env_lines(path, lines, preserve_mode=True, newline="")
    config._publish_env_value(key, None)
    config.invalidate_env_cache()


def auth(action, args):
    if action == "status":
        print(account_status()["source_label"])
    elif action in ("add", "refresh"):
        from hermes_cli import auth as store
        from hermes_cli.models import cached_provider_model_ids
        from hermes_cli.config_store import ConfigStore
        config = ConfigStore.active().read("raw", on_error="raise", backup=False)
        if "quench" in (config.get("providers") or {}):
            raise ValueError("Back up and remove the named Quench endpoint first (see README)")
        found = catalog(strict=True)
        with store._auth_store_lock():
            data = store._load_auth_store()
            state = data.get("providers", {}).get("quench")
            if state is None:
                store._store_provider_state(data, "quench", {"local_url": URL}, set_active=False)
                store._save_auth_store(data)
            elif state.get("local_url") != URL:
                raise ValueError("Different Quench registration already present")
        if action == "add":
            remove_legacy_marker()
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
    from hermes_constants import get_hermes_home
    from providers import register_provider
    from providers.base import ProviderProfile

    class Quench(ProviderProfile):
        def resolve_api_key_secret(self):
            from hermes_cli.runtime_provider_missing_key import NO_KEY_PLACEHOLDER
            return (NO_KEY_PLACEHOLDER if account_status()["logged_in"] else "", "local")

        def create_client(self, **kwargs):
            from openai import OpenAI
            from .guards import guard_request, install_compression

            class LocalClient(OpenAI):
                def _prepare_options(self, options):
                    options = super()._prepare_options(options)
                    guard_request(options, catalog)
                    return options

                def _validate_headers(self, headers, custom_headers):
                    # A keyless request is valid only on the local route.
                    if any(k.lower() == "authorization" for k in headers):
                        raise ValueError("Quench does not accept credentials")

            if str(kwargs.get("base_url") or URL).rstrip("/") != URL:
                raise ValueError("Only the local Quench endpoint is supported")
            install_compression()
            kwargs.update(api_key="", base_url=URL, _enforce_credentials=False)
            return LocalClient(**kwargs)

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

    _snapshot = get_hermes_home() / "cache" / "quench-chat-models.json"
    _provider = Quench(
        fallback_models=load_fallback(_snapshot),
        aliases=("custom:quench",), catalog_aliases=True,
        name="quench", display_name="Quench", description="Local Quench chat models",
        base_url=URL, auth_type="local", strict_client=True, ambient_credentials=True,
        picker_catalog=lambda force_refresh=False: list(catalog(force_refresh)) or None,
        account_card={"name": "Quench", "flow": "external",
                      "docs_url": "https://github.com/DeeStiz/hermes-quench"},
        model_capabilities=Capabilities(), account_status=account_status, auth_handler=auth,
    )
    register_provider(_provider)
    from .menus import install
    install()
