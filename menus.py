"""Compatibility with Hermes menus that bypass ProviderProfile effort hooks."""
from functools import wraps


def _profile(provider, base_url):
    if (provider or "").lower() not in ("quench", "custom:quench"):
        return None
    from providers import get_provider_profile
    p = get_provider_profile("quench")
    if not hasattr(p, "quench_metadata") or (base_url and base_url.rstrip("/") != p.base_url):
        return None
    return p


def install():
    # Consult the currently bound profile on every call. A gateway can serve
    # several Hermes homes and can disable or replace a plugin without exiting.
    from agent import reasoning_effort as efforts
    from hermes_cli import inventory

    def wrap(module, name, factory):
        original = getattr(module, name, None)
        if original is None or getattr(original, "_quench_menu", False):
            return
        wrapped = wraps(original)(factory(original))
        wrapped._quench_menu = True
        setattr(module, name, wrapped)

    def levels(original):
        def menu(provider, model, base_url=None, *args, **kwargs):
            p = _profile(provider, base_url)
            item = p.quench_metadata(model) if p else None
            if item is not None:
                return item.efforts
            return original(provider, model, base_url, *args, **kwargs)
        return menu

    def capabilities(original):
        def apply(rows, **kwargs):
            result = original(rows, **kwargs)
            for row in rows:
                if row.get("is_user_defined"):
                    continue
                p = _profile(row.get("slug"), row.get("api_url"))
                if p is None:
                    continue
                for name, cap in row.get("capabilities", {}).items():
                    item = p.quench_metadata(name)
                    if item is None:
                        continue
                    cap.update(reasoning=item.reasoning, context_window=item.context,
                               can_disable_reasoning="none" in item.efforts)
                    cap.pop("reasoning_efforts", None)
                    if item.efforts:
                        cap["reasoning_efforts"] = list(item.efforts)
            return result
        return apply

    wrap(efforts, "explicit_route_efforts", levels)
    wrap(efforts, "offered_effort_levels", levels)
    wrap(inventory, "_apply_capabilities", capabilities)
