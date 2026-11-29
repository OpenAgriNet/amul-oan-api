"""Stdlib-only capture parity tests; no network, models, or credentials."""
import ast
import asyncio
import importlib.util
import logging
import os
from pathlib import Path
import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("audit_link", ROOT / "agents/tools/beckn/retrieval_audit.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def example():
    items = [{"id": str(i), "descriptor": {"name": f"Document {i}", "long_desc": f"Passage {i}"}} for i in range(12)]
    return {"context": {"transaction_id": "test-txn", "message_id": "test-msg"},
            "message": {"catalog": {"providers": [{"items": items}]}}}, items


def formatter(result, emitter, baseline=False):
    tree = ast.parse((ROOT / "agents/tools/beckn/network.py").read_text())
    functions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name in ("_providers", "_items", "_tag_map", "network_search_documents")]
    if baseline:
        function = functions[-1]
        # Remove only the added emit try-block, leaving identical formatting.
        function.body = [n for n in function.body if not isinstance(n, ast.Try)]
    async def search(*args):
        return {"amulvet": result}, {}
    module = types.ModuleType("agents.tools.beckn.retrieval_audit")
    module.emit_retrieval_link = emitter
    env = {"Any": object, "VET_LEG": "amulvet", "_seeker_search_per_leg": search,
           "logger": logging.getLogger("test"), "report_tool": lambda *args: None,
           "mentions_banned_pesticide": lambda s: "BLOCKED" in s}
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), "network.py", "exec"), env)
    def run(k):
        with patch.dict(sys.modules, {module.__name__: module}):
            return asyncio.run(env["network_search_documents"]("farmer query", k))
    return run


class RetrievalAuditTests(unittest.TestCase):
    def test_default_off_and_invalid_config_never_calls_observer(self):
        result, items = example()
        for env in ({}, {"RETRIEVAL_AUDIT_LINK_ENABLED": "true", "RETRIEVAL_AUDIT_SAMPLE_RATE": "nan"},
                    {"RETRIEVAL_AUDIT_LINK_ENABLED": "true", "RETRIEVAL_AUDIT_SAMPLE_RATE": "0"}):
            with patch.dict(os.environ, env, clear=True), patch.dict(sys.modules, {"app.observability": None}):
                audit.emit_retrieval_link("q", result, items[:3], "output")

    def test_selection_matches_actual_cutoff_and_output(self):
        result, items = example()
        for k in (3, 8, 12):
            calls = []
            def emit(*args): calls.append(args)
            output = formatter(result, emit)(k)
            self.assertEqual(output, formatter(result, None, baseline=True)(k))
            self.assertEqual([i["id"] for i in calls[0][2]], [i["id"] for i in items[:k]])
            link = audit.selection_link(*calls[0])
            self.assertEqual(link["tool_output_sha256"], audit.sha(output))
            self.assertEqual(len(link["selected_catalog_ids"]), k)

    def test_observer_throw_cannot_change_returned_text(self):
        result, _ = example()
        def broken(*args): raise RuntimeError("telemetry broken")
        self.assertEqual(formatter(result, broken)(3), formatter(result, None, baseline=True)(3))

    def test_emitter_is_child_observation_and_contains_failures(self):
        result, items = example()
        calls = []
        @contextmanager
        def observe(name, **kwargs):
            calls.append((name, kwargs)); yield
        mod = types.ModuleType("app.observability"); mod.start_observation = observe
        env = {"RETRIEVAL_AUDIT_LINK_ENABLED": "true", "RETRIEVAL_AUDIT_SAMPLE_RATE": "1"}
        with patch.dict(os.environ, env, clear=True), patch.dict(sys.modules, {mod.__name__: mod}):
            audit.emit_retrieval_link("q", result, items[:3], "actual-output")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "retrieval_provider_selection_v1")
        self.assertEqual(calls[0][1]["output"]["selected_catalog_ids"], ["0", "1", "2"])
        mod.start_observation = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline"))
        with patch.dict(os.environ, env, clear=True), patch.dict(sys.modules, {mod.__name__: mod}):
            audit.emit_retrieval_link("q", result, items[:3], "actual-output")

    def test_source_tag_representations_have_identical_digest(self):
        result, items = example()
        digests = []
        for tags in ([{"code": "source", "value": "guide.pdf"}],
                     [{"descriptor": {"code": "source"}, "value": "guide.pdf"}],
                     [{"list": [{"descriptor": {"code": "source"}, "value": "guide.pdf"}]}]):
            items[0]["tags"] = tags
            digests.append(audit.selection_link("q", result, items[:1], "output")["provider_catalog_sha256"])
        self.assertEqual(len(set(digests)), 1)

    def test_different_call_ids_have_different_identity(self):
        result, items = example()
        first = audit.selection_link("q", result, items[:3], "text")
        result["context"]["message_id"] = "another"
        second = audit.selection_link("q", result, items[:3], "text")
        self.assertNotEqual(first["message_id"], second["message_id"])
        self.assertEqual(first["provider_catalog_sha256"], second["provider_catalog_sha256"])
