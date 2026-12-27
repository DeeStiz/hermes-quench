import importlib.util
import json
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch


class Profile:
    def __init__(self, **fields):
        vars(self).update(fields)


registry = Mock()
spec = importlib.util.spec_from_file_location("quench_test", Path(__file__).with_name("__init__.py"))
plugin = importlib.util.module_from_spec(spec)
menus = SimpleNamespace(explicit_route_efforts=lambda *a: ("legacy",),
                        offered_effort_levels=lambda *a: ("legacy",))
inventory = SimpleNamespace(_apply_capabilities=lambda rows: None)
modules = {"hermes_constants": SimpleNamespace(get_hermes_home=Mock()),
           "providers": registry, "providers.base": Mock(ProviderProfile=Profile),
           "agent": SimpleNamespace(reasoning_effort=menus),
           "hermes_cli": SimpleNamespace(inventory=inventory,
               auth_plugin_providers=SimpleNamespace(_profile_row=lambda pp: "other"),
               auth=SimpleNamespace(_api_key_provider=lambda *a: a,
                                    is_provider_explicitly_configured=lambda p: False)), "quench_test": plugin}
with tempfile.TemporaryDirectory() as home, patch.dict("sys.modules", modules):
    modules["hermes_constants"].get_hermes_home.return_value = Path(home)
    spec.loader.exec_module(plugin)
    from quench_test import guards
provider = registry.register_provider.call_args.args[0]


registry.get_provider_profile.return_value = provider


def row():
    return {"id": "test", "context_length": 131072, "quench": {
        "lane": "llm", "capabilities": ["chat"],
        "thinking": {"kind": "levels", "efforts": ["high", "low"], "default": "low",
                     "can_disable": False}}}


class Tests(unittest.TestCase):
    def setUp(self):
        plugin._models = {}
        plugin._until = 0
        self.data = plugin.parse([row()])
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.snapshot = Path(temp.name) / "cache" / "quench-chat-models.json"
        self.enterContext(patch.object(plugin, "_snapshot", self.snapshot, create=True))
        self.enterContext(patch.object(provider, "fallback_models", (), create=True))
        writer = SimpleNamespace(atomic_json_write=lambda path, obj, **kw: path.write_text(json.dumps(obj)))
        paths = SimpleNamespace(mkdir_under_hermes_home=lambda p: p.mkdir(parents=True, exist_ok=True))
        self.enterContext(patch.dict("sys.modules", {"utils": writer, "hermes_constants": paths}))

    def test_tool_loop(self):
        repeated = "same plan " * 30
        for key in ("content", "reasoning", "reasoning_content"):
            messages = [{"role": "user", "content": "Investigate"}]
            for i in range(2):
                messages.extend([{"role": "assistant", key: repeated, "tool_calls": [{"id": str(i)}]},
                                 {"role": "tool", "content": str(i)}])
            self.assertIsNone(guards.repeated_block(messages[:-2]))
            self.assertIsNone(guards.repeated_block(messages + [{"role": "user"}]))
            self.assertIsNone(guards.repeated_block([dict(m, **{key: "OK"}) for m in messages]))
            body = dict(model="test", messages=messages, tools=[{}],
                        reasoning_effort="none" if key == "content" else "low")
            row4 = self.data["test"]._replace(architecture="qwen4")
            options = SimpleNamespace(url="/chat/completions", json_data=body, extra_json=None)
            lookup = lambda: {"test": row4}
            guards.guard_request(options, lookup)
            self.assertEqual(options.extra_json["tool_choice"], "none")
            self.assertEqual(options.extra_json["reasoning_effort"], "none")
            self.assertEqual(options.extra_json["messages"][:-1], messages)
            self.assertEqual(len(messages), 5)
            body["tool_choice"] = "required"
            options.extra_json = None
            guards.guard_request(options, lookup)
            self.assertNotIn("tool_choice", options.extra_json or {})

    def test_guided_reads(self):
        user = {"role": "user", "content": "Inspect"}
        batch = [{"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]},
                 {"role": "tool", "tool_call_id": "a", "content": "first"},
                 {"role": "tool", "tool_call_id": "b", "content": "second"}]
        history = [user] + batch * 8
        guided = guards.guide_reads(history)
        plan = {"role": "system", "content": guards.READ_PLAN}
        check = {"role": "system", "content": guards.READ_CHECK}
        self.assertEqual(guided, [plan, *history, check])
        self.assertEqual(guards.guide_reads(history + batch), guided + batch)
        self.assertEqual(guards.guide_reads(history + batch * 7 + [user] + batch),
                         guided + batch * 7 + [user] + batch)
        self.assertEqual(guards.guide_reads(guided), guided)
        self.assertEqual(len(history), 25)

    def test_guidance_scope(self):
        row4 = self.data["test"]._replace(architecture="qwen4")
        messages = [{"role": "user", "content": "Inspect"}]
        body = dict(model="test", messages=messages, tools=[{"function": {"name": "terminal"}}])
        def request(**kwargs):
            options = SimpleNamespace(url="/chat/completions", json_data=body, extra_json=kwargs)
            guards.guard_request(options, lambda: {"test": row4})
            return {**body, **(options.extra_json or {})}
        guided = request(reasoning_effort="low", tool_choice="auto")
        self.assertEqual(guided["messages"], guards.guide_reads(messages))
        self.assertEqual(guided["tools"], body["tools"])
        self.assertEqual(guided["tool_choice"], "auto")
        self.assertEqual(guided["reasoning_budget"], 512)
        self.assertEqual(len(messages), 1)
        for override in ({"reasoning_effort": "high"}, {"reasoning_effort": "none"},
                         {"tool_choice": "required"}, {"tool_choice": "none"},
                         {"tools": []}, {"tools": [{"function": {"name": "other"}}]}):
            self.assertIs(request(**override)["messages"], messages)

    def test_tool_replay(self):
        history = []
        for index, offset in enumerate((1, 2, 3, 4, 1, 2, 3)):
            call = {"id": str(index), "function": {"name": "read", "arguments": str(offset)}}
            history += [{"role": "assistant", "tool_calls": [call]},
                        {"role": "tool", "tool_call_id": str(index), "content": str(offset)}]
        self.assertEqual(guards.repeated_block(history), "tool sequence")
        self.assertIsNone(guards.repeated_block(history[:-2]))
        history[-1]["content"] = "updated"
        self.assertIsNone(guards.repeated_block(history))
        for msg in history:
            if msg["role"] == "assistant":
                msg["tool_calls"][0]["function"]["arguments"] = "poll"
        history[-1]["content"] = "3"
        self.assertIsNone(guards.repeated_block(history))

    def test_budgets(self):
        options = SimpleNamespace(url="/chat/completions", json_data={"model": "test"}, extra_json=None)
        guards.guard_request(options, lambda: self.data)
        self.assertIsNone(options.extra_json)
        self.data["test"] = self.data["test"]._replace(architecture="qwen4")
        with patch.dict("os.environ", {"QUENCH_REASONING_BUDGET_LOW": "128"}):
            guards.guard_request(options, lambda: self.data)
            self.assertEqual(options.extra_json, {"reasoning_budget": 128})
            options.extra_json = {"reasoning_budget": 72, "other": 1}
            guards.guard_request(options, lambda: self.data)
            self.assertEqual(options.extra_json, {"reasoning_budget": 72, "other": 1})
        for value, expected in (("0", 512), ("131201", 512), ("bad", 512), ("unlimited", "unlimited")):
            with patch.dict("os.environ", {"QUENCH_REASONING_BUDGET_LOW": value}):
                self.assertEqual(guards.budget("low"), expected)
        self.assertIsNone(guards.budget("none"))

    def test_gui_progress(self):
        send = Mock()
        agent = SimpleNamespace(platform="desktop", reasoning_config={"effort": "low"},
                                interim_assistant_callback=send, _current_turn_id="a",
                                _inflight_turn_started=100)
        message = {"role": "assistant", "content": "", "reasoning_content": "private",
                   "tool_calls": [{"function": {"name": "terminal", "arguments": "private"}}]}
        with patch.object(guards.time, "time") as clock:
            for moment in (102, 114, 115, 122, 159):
                clock.return_value = moment
                guards.low_progress(agent, [message])
            send.assert_called_once_with("Running shell commands · 3 tool calls requested in 15s",
                                         already_streamed=False)
            clock.return_value = 160
            guards.low_progress(agent, [message])
            self.assertEqual(send.call_count, 2)
            self.assertIn("6 tool calls", send.call_args.args[0])
            clock.return_value = 205
            guards.low_progress(agent, [dict(message, content="Here is what I found")])
            clock.return_value = 206
            guards.low_progress(agent, [message])
            self.assertEqual(send.call_count, 2)
            agent._current_turn_id = "b"
            agent._inflight_turn_started = 320
            clock.return_value = 335
            guards.low_progress(agent, [dict(message, tool_calls=[{"function": {"name": "private"}}])])
            self.assertEqual(send.call_args.args[0], "Using tools · 1 tool call requested in 15s")
        self.assertEqual(message["content"], "")

    def test_progress_scope(self):
        send = Mock()
        agent = dict(platform="desktop", reasoning_config={"effort": "low"},
                     interim_assistant_callback=send, _current_turn_id="turn", _inflight_turn_started=1)
        for override in ({"platform": "cli"}, {"reasoning_config": {"effort": "high"}},
                         {"reasoning_config": {"effort": "low", "enabled": False}},
                         {"interim_assistant_callback": None}, {"_current_turn_id": None}):
            guards.low_progress(SimpleNamespace(**{**agent, **override}),
                                [{"role": "assistant", "tool_calls": [{}]}])
        send.assert_not_called()

    def test_compression(self):
        prepared = SimpleNamespace(maybe_prepare=lambda *a, **kw: "started")
        transcript = [{"role": "system", "content": "Summarize"}, {"role": "user", "content": "Tool history"}]
        aux = SimpleNamespace(_build_call_kwargs=lambda *a, **kw: {"model": "test", "messages": transcript})
        route = {"provider": "auto"}
        agent = SimpleNamespace(provider="quench", base_url=plugin.URL)
        task = SimpleNamespace(_get_auxiliary_task_config=lambda task: route)
        modules["agent"].prepared_compaction = prepared
        modules["agent"].auxiliary_client = aux
        self.data["test"] = self.data["test"]._replace(efforts=("none", "low"))
        with patch.dict("sys.modules", {**modules, "agent.auxiliary_task_config": task}), \
                patch.object(plugin, "fetch", return_value=self.data):
            guards.install_compression()
            guards.install_compression()
            self.assertIsNone(prepared.maybe_prepare(agent, [], origin="tool-batch"))
            agent.platform = "desktop"
            agent.reasoning_config = {"effort": "low"}
            agent._current_turn_id = "a"
            agent._inflight_turn_started = 1
            agent.interim_assistant_callback = Mock(side_effect=RuntimeError("disconnected"))
            messages = [{"role": "assistant", "tool_calls": [{}]}]
            self.assertIsNone(prepared.maybe_prepare(agent, messages, origin="tool-batch"))
            agent.interim_assistant_callback.assert_called_once()
            self.assertEqual(messages, [{"role": "assistant", "tool_calls": [{}]}])
            route["provider"] = "other"
            self.assertEqual(prepared.maybe_prepare(agent, [], origin="tool-batch"), "started")
            self.assertEqual(aux._build_call_kwargs("quench", task="compression")["reasoning_effort"], "none")
            self.assertNotIn("tool_choice", aux._build_call_kwargs("quench", task="compression"))
            self.data["test"] = self.data["test"]._replace(architecture="qwen4")
            summary = aux._build_call_kwargs("quench", task="compression")
            self.assertEqual(summary["tool_choice"], "none")
            self.assertEqual(summary["messages"][:-1], transcript)
            self.assertEqual(summary["messages"][-1]["role"], "system")
            self.assertEqual(len(transcript), 2)
            for route_name, kind in (("other", "compression"), ("quench", "title_generation")):
                self.assertEqual(aux._build_call_kwargs(route_name, task=kind),
                                 {"model": "test", "messages": transcript})
            self.assertNotIn("reasoning_effort", aux._build_call_kwargs("quench", task="title_generation"))
            self.assertNotIn("reasoning_effort", aux._build_call_kwargs("other", task="compression"))

    def test_filter(self):
        self.assertEqual(plugin.parse([row(), {"quench": {"lane": "image"}}]), self.data)
        for rows in ([], [row(), row()], [dict(row(), context_length=True)],
                     [dict(row(), id="bad\nname")]):
            with self.assertRaises(ValueError):
                plugin.parse(rows)

    def test_wire(self):
        with patch.object(plugin, "fetch", return_value=self.data):
            self.assertEqual(provider.get_model_context_length("test"), 131072)
            self.assertEqual(provider.supported_reasoning_efforts("test"), ("low", "high"))
            for effort, expected in (("high", "high"), ("none", "low"), ("max", "low")):
                self.assertEqual(provider.build_api_kwargs_extras(
                    model="test", reasoning_config={"effort": effort}),
                    ({}, {"reasoning_effort": expected}))
            self.assertEqual(provider.build_api_kwargs_extras(model="unknown"), ({}, {}))

    def test_switch(self):
        item = row()
        item["quench"]["thinking"].update(kind="switch", efforts=["none", "high"],
                                          can_disable=True, default="high")
        with patch.object(plugin, "fetch", return_value=plugin.parse([item])):
            self.assertEqual(provider.build_api_kwargs_extras(
                model="test", reasoning_config={"enabled": False}), ({}, {"reasoning_effort": "none"}))

    def test_cache(self):
        with patch.object(plugin, "fetch", side_effect=[self.data, OSError(), ValueError()]) as fetch:
            self.assertIsNone(provider.fetch_models(base_url="https://example.org"))
            self.assertEqual(provider.fetch_models(), ["test"])
            self.assertEqual(provider.fetch_models(), ["test"])
            provider.invalidate_catalog_cache()
            self.assertEqual(provider.fetch_models(), ["test"])
            with self.assertRaises(ValueError):
                plugin.catalog(strict=True)
            self.assertEqual(fetch.call_count, 3)

    def test_mobile_picker_cache_miss(self):
        # Hermes builds this list before scheduling a per-provider cache refresh.
        def cold_picker(current):
            return list(provider.fallback_models) or [current]

        rows = [dict(row(), id=f"model-{i}") for i in range(31)]
        rows.append({"quench": {"lane": "image"}})
        found = plugin.parse(rows)
        with patch.object(plugin, "fetch", side_effect=[found, OSError(), self.data]):
            self.assertEqual(provider.picker_catalog(True), list(found))
            self.assertEqual(cold_picker("model-1"), list(found))
            self.assertEqual(plugin.load_fallback(self.snapshot), tuple(found))
            self.assertEqual(provider.picker_catalog(True), list(found))
            self.assertEqual(cold_picker("model-1"), list(found))
            self.assertEqual(provider.picker_catalog(True), ["test"])
            self.assertEqual(cold_picker("test"), ["test"])
            self.assertEqual(plugin.load_fallback(self.snapshot), ("test",))

    def test_picker_snapshot_is_scoped_and_validated(self):
        self.snapshot.parent.mkdir()
        other = self.snapshot.parent / "other"
        self.assertEqual(plugin.load_fallback(other), ())
        for text in ("{", "[]", "null", json.dumps({"url": "https://example.org", "models": ["x"]})):
            self.snapshot.write_text(text)
            self.assertEqual(plugin.load_fallback(self.snapshot), ())
        for invalid in (["x", "x"], ["bad id"], ["x", 5], None, "not a list", ["x" * 257]):
            self.snapshot.write_text(json.dumps({"url": plugin.URL, "models": invalid}))
            self.assertEqual(plugin.load_fallback(self.snapshot), ())

    def test_picker_read_only_home(self):
        with patch("utils.atomic_json_write", side_effect=PermissionError()), \
                patch.object(plugin, "fetch", return_value=self.data):
            self.assertEqual(provider.fetch_models(), ["test"])
        self.assertEqual(provider.fallback_models, ("test",))
        self.assertFalse(self.snapshot.exists())

    def test_picker_snapshot_retry(self):
        with patch.object(plugin, "fetch", return_value=self.data):
            with patch("utils.atomic_json_write", side_effect=OSError("disk full")):
                plugin.catalog(strict=True)
            self.assertEqual(provider.fallback_models, ("test",))
            self.assertFalse(self.snapshot.exists())
            plugin.catalog(strict=True)
            self.assertEqual(plugin.load_fallback(self.snapshot), ("test",))
            with patch("utils.atomic_json_write") as writer:
                plugin.catalog(force=True)
                writer.assert_not_called()
            self.snapshot.unlink()
            plugin.catalog(force=True)
            self.assertEqual(plugin.load_fallback(self.snapshot), ("test",))

    def test_native_menus(self):
        with patch.dict("sys.modules", modules), patch.object(plugin, "fetch", return_value=self.data):
            for menu in (menus.explicit_route_efforts, menus.offered_effort_levels):
                for slug in ("quench", "custom:quench"):
                    self.assertEqual(menu(slug, "test"), ("low", "high"))
                self.assertEqual(menu("other", "test"), ("legacy",))
                self.assertEqual(menu("quench", "test", "https://example.org"), ("legacy",))
            self.assertEqual(provider.model_capabilities.get("test")["context_window"], 131072)
            self.assertIn("custom:quench", provider.aliases)
            rows = [{"slug": slug, "capabilities": {"test": {}}} for slug in ("quench", "other")]
            inventory._apply_capabilities(rows)
            cap = rows[0]["capabilities"]["test"]
            self.assertFalse(cap["can_disable_reasoning"])
            self.assertEqual(cap["reasoning_efforts"], ["low", "high"])
            self.assertEqual(rows[1]["capabilities"]["test"], {})

    def test_fixed_reasoning(self):
        for kind in ("never", "always"):
            item = row()
            item["quench"]["thinking"].update(kind=kind, efforts=[], default=None)
            provider.invalidate_catalog_cache()
            with patch.dict("sys.modules", modules), patch.object(plugin, "fetch", return_value=plugin.parse([item])):
                self.assertEqual(menus.offered_effort_levels("quench", "test"), ())
                self.assertEqual(provider.build_api_kwargs_extras(
                    model="test", reasoning_config={"effort": "none"}), ({}, {}))

    def test_keyless_registration(self):
        cli = modules["hermes_cli"]
        self.assertEqual(cli.auth_plugin_providers._profile_row(provider)[-1], ())
        self.assertEqual(cli.auth_plugin_providers._profile_row(SimpleNamespace(name="other")), "other")
        with patch.dict("sys.modules", modules), patch.object(provider, "account_status", return_value={"logged_in": True}):
            self.assertTrue(cli.auth.is_provider_explicitly_configured("quench"))
            self.assertFalse(cli.auth.is_provider_explicitly_configured("other"))

    def test_no_redirect(self):
        with patch.object(plugin.http.client, "HTTPConnection") as client:
            conn = client.return_value
            conn.getresponse.return_value.status = 302
            with self.assertRaises(ValueError):
                plugin.fetch(1)
            conn.request.assert_called_once_with("GET", "/v1/models")
            conn.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
