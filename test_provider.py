import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class Profile:
    def __init__(self, **fields):
        vars(self).update(fields)


registry = Mock()
spec = importlib.util.spec_from_file_location("quench_test", Path(__file__).with_name("__init__.py"))
plugin = importlib.util.module_from_spec(spec)
with patch.dict("sys.modules", {"providers": registry, "providers.base": Mock(ProviderProfile=Profile)}):
    spec.loader.exec_module(plugin)
provider = registry.register_provider.call_args.args[0]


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

    def test_snapshot(self):
        patch_data = plugin.changes({}, None, self.data)
        route = patch_data["providers.quench"]
        caps = patch_data["model_overrides.quench"]
        caps["test"]["supports_vision"] = False
        cfg = {"model_overrides": {"quench": caps}}
        self.assertEqual(plugin.changes(cfg, route, self.data), {})
        self.assertFalse(plugin.local({"base_url": "https://example.org"}))
        with self.assertRaises(ValueError):
            plugin.changes(cfg, dict(route, default_model="missing"), self.data)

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
