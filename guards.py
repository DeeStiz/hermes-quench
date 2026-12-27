"""Bound Quench tool rounds without changing the stored Hermes transcript."""
import logging
import os
import time
from functools import wraps

log = logging.getLogger(__name__)
BUDGETS = {"low": 512, "high": 2048, "xhigh": 8192}


def budget(effort):
    default = BUDGETS.get(effort)
    if default is None:
        return None
    raw = os.environ.get("QUENCH_REASONING_BUDGET_" + effort.upper())
    if raw is None:
        return default
    if raw == "unlimited":
        return raw
    if raw.isascii() and raw.isdecimal() and len(raw) <= 6 and 1 <= int(raw) <= 131200:
        return int(raw)
    log.warning("Invalid Quench %s reasoning budget, using %d", effort, default)
    return default


def repeated_reads(messages):
    """Three distinct single calls and their results replayed in order."""
    rounds = []
    result = None
    for msg in reversed(messages):
        role = msg.get("role")
        if role == "user":
            break
        if role == "tool":
            result = msg
            continue
        calls = msg.get("tool_calls") or []
        if (role != "assistant" or len(calls) != 1 or not result
                or not result.get("tool_call_id") or result["tool_call_id"] != calls[0].get("id")):
            break
        rounds.append((calls[0].get("function"), result.get("content")))
        result = None
        if len(rounds) >= 6 and rounds[:3] == rounds[-3:]:
            a, b, c = (item[0] for item in rounds[:3])
            if a and b and c and a != b and a != c and b != c:
                return True
    return False


def repeated_block(messages):
    # Ignore tool results and IDs. A repeated plan with different tool calls
    # is exactly the failure we need to catch. Never look across user turns.
    seen = set()
    for msg in reversed(messages):
        role = msg.get("role")
        if role == "user":
            break
        if role != "assistant" or not msg.get("tool_calls"):
            continue
        for kind, text, minimum in (
            ("reasoning", msg.get("reasoning_content") or msg.get("reasoning"), 256),
            ("progress", msg.get("content"), 80),
        ):
            if not isinstance(text, str) or len(text) < minimum:
                continue
            key = (kind, " ".join(text.split()))
            if len(key[1]) < minimum:
                continue
            if key in seen:
                return kind
            seen.add(key)
    if repeated_reads(messages):
        return "tool sequence"
    return None


# Rebuild the same prefix on every request. Moving a hint to the end of the
# prompt on each round would invalidate Quench's cached tool results.
READ_PLAN = (
    "For investigations, group independent read-only checks by question. Gather related "
    "evidence together in one tool call when safe. Prefer a direct terminal call for "
    "shell work. Use execute_code to aggregate several sources or compute comparisons. "
    "Return compact labeled results with paths, numbers and errors. Reuse prior results. "
    "Verify material claims against primary evidence, including conflicting evidence. "
    "Keep all required checks, permissions and routing. Keep changes separate from reads."
)
READ_CHECK = (
    "Check whether the evidence now answers the request. If so, report the findings "
    "with sources, measurements and remaining uncertainties. Otherwise group the next "
    "independent reads around specific unanswered questions. Continue required work."
)


def guide_reads(messages):
    """Add advice on the wire, never between a call and its tool results."""
    plan = {"role": "system", "content": READ_PLAN}
    if plan in messages:
        return messages
    guided = []
    started = False
    rounds = 0
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role == "user":
            rounds = 0
            if not started:
                guided.append(plan)
                started = True
        guided.append(msg)
        if started and role == "tool" and (i + 1 == len(messages) or messages[i + 1].get("role") != "tool"):
            rounds += 1
            if rounds % 8 == 0:
                guided.append({"role": "system", "content": READ_CHECK})
    return guided


def guard_request(options, catalog):
    """OpenAI _prepare_options runs just before SDK extra_body merging."""
    if options.url != "/chat/completions" or not isinstance(options.json_data, dict):
        return
    extra = dict(options.extra_json or {})
    body = {**options.json_data, **extra}
    row = catalog().get(body.get("model"))
    if not row or row.architecture != "qwen4":
        return
    effort = body.get("reasoning_effort") or row.default
    messages = body.get("messages") or []
    if body.get("tools") and body.get("tool_choice") in (None, "auto"):
        repeat = repeated_block(messages)
        if repeat:
            # Request a final answer from the evidence already gathered.
            # Leave explicit tool contracts alone.
            extra.update(tool_choice="none", reasoning_effort="none", messages=[
                *messages, {"role": "system", "content":
                    "The tool loop repeated. Answer the user's request now from the results "
                    "already available. State what remains unverified. Do not call more tools."}
            ])
            effort = "none"
            log.warning("Quench interrupted repeated %s across tool rounds", repeat)
        elif effort == "low" and any(
            (tool.get("function") or {}).get("name") == "terminal" for tool in body["tools"]
        ):
            extra["messages"] = guide_reads(messages)
    target = budget(effort)
    if target is not None and "reasoning_budget" not in body:
        extra["reasoning_budget"] = target
    options.extra_json = extra or None
    if effort in row.efforts and body.get("reasoning_effort"):
        log.info("Quench chat effort=%s budget=%s", effort,
                 "explicit" if "reasoning_budget" in body else target)


def low_progress(agent, messages):
    """Report tool activity to the GUI only. Never append to model history."""
    send = getattr(agent, "interim_assistant_callback", None)
    turn = getattr(agent, "_current_turn_id", None)
    config = getattr(agent, "reasoning_config", None) or {}
    if (not send or not turn or getattr(agent, "platform", None) != "desktop"
            or config.get("effort") != "low" or config.get("enabled") is False):
        return

    # maybe_prepare runs after interim commentary and before tool execution.
    # Count requests, not successes. The message list can shrink on compaction.
    message = messages[-1] if messages else {}
    calls = message.get("tool_calls")
    if message.get("role") != "assistant" or not calls:
        return
    now = time.time()
    previous, count, due = getattr(agent, "_quench_progress", (None, 0, 0))
    start = agent._inflight_turn_started
    if turn != previous:
        count, due = 0, start + 15
    count += len(calls)
    if message.get("content"):
        due = now + 45
    report = now >= due
    agent._quench_progress = (turn, count, now + 45 if report else due)
    if report:
        # Never echo arbitrary tool names, arguments, paths or results.
        names = {(call.get("function") or {}).get("name") for call in calls}
        activity = {
            "terminal": "Running shell commands",
            "read_file": "Reading files",
            "search_files": "Searching files",
            "execute_code": "Running code",
        }.get(next(iter(names))) if len(names) == 1 else None
        label = "tool call" if count == 1 else "tool calls"
        send(f"{activity or 'Using tools'} · {count} {label} requested in {int(now - start)}s",
             already_streamed=False)


def install_compression():
    """Hermes a6a705983d has no provider hook for speculative summaries."""
    from agent import auxiliary_client, prepared_compaction
    from agent.auxiliary_task_config import _get_auxiliary_task_config
    from .menus import _profile

    prepare = prepared_compaction.maybe_prepare
    if getattr(prepare, "_quench_guard", False):
        return

    @wraps(prepare)
    def maybe_prepare(agent, messages, *, origin):
        if _profile(getattr(agent, "provider", None), getattr(agent, "base_url", None)):
            if origin == "tool-batch":
                try:
                    low_progress(agent, messages)
                except Exception:
                    log.debug("Quench progress unavailable", exc_info=True)
            route = _get_auxiliary_task_config("compression")
            if (route.get("provider") or "auto").lower() in ("auto", "main", "quench", "custom:quench"):
                return None
        return prepare(agent, messages, origin=origin)

    build = auxiliary_client._build_call_kwargs

    @wraps(build)
    def call_kwargs(*args, **kwargs):
        result = build(*args, **kwargs)
        if kwargs.get("task") == "compression":
            provider = args[0] if args else kwargs.get("provider")
            profile = _profile(provider, kwargs.get("base_url"))
            row = profile.quench_metadata(result["model"]) if profile else None
            if row and "none" in row.efforts:
                result["reasoning_effort"] = "none"
            if row and row.architecture == "qwen4" and result.get("messages"):
                # After long tool histories Qwen4 can continue the quoted work
                # even without a tools catalog. Restate the task at the end.
                result["tool_choice"] = "none"
                result["messages"] = [*result["messages"], {
                    "role": "system",
                    "content": "End of source material. Return only the requested summary as text. "
                               "Do not continue the conversation or call tools.",
                }]
        return result

    maybe_prepare._quench_guard = True
    auxiliary_client._build_call_kwargs = call_kwargs
    prepared_compaction.maybe_prepare = maybe_prepare
