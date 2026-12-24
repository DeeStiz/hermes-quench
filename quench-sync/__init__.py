"""Optional refresh hooks for the Hermes native model cache."""
import logging
import threading
import time

_lock = threading.Lock()
_next = 0.0


def refresh(**kwargs):
    global _next
    from providers import get_provider_profile
    if not _lock.acquire(blocking=False):
        return
    try:
        if time.monotonic() < _next:
            return
        _next = time.monotonic() + 30
        profile = get_provider_profile("quench")
        if hasattr(profile, "sync_catalog"):
            profile.sync_catalog()
    except Exception as exc:
        logging.getLogger(__name__).warning("Quench refresh skipped (%s)", type(exc).__name__)
    finally:
        _lock.release()


def register(ctx):
    ctx.register_hook("on_session_open", refresh)
    ctx.register_idle_task("refresh", lambda run: refresh(), interval_hours=1,
                           min_idle_hours=0, first_run="immediate")
