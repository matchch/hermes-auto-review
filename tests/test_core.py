"""Unit checks for the ported review core (no live model, no real approvals executed)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from plugin import evidence, policy, reviewer, transcript


class PolicyTests(unittest.TestCase):
    def test_prompt_matches_hermes_runtime_differences(self):
        prompt = policy.build_system_prompt(enable_tools=True, max_rounds=3, max_calls=5,
                                            operator_policy="Never deploy to production.")
        self.assertIn("Hermes", prompt)
        self.assertNotIn("Antigravity", prompt)
        self.assertNotIn("ask_question", prompt)
        self.assertNotIn("sandbox retry", prompt.lower())
        self.assertNotIn("workspace-boundary", prompt)
        self.assertIn("does not provide an OS-level sandbox", prompt)
        self.assertIn("up to 3 rounds, up to 5 calls per round", prompt)
        self.assertIn("Never deploy to production.", prompt)
        no_tools = policy.build_system_prompt(enable_tools=False, max_rounds=3, max_calls=5)
        self.assertIn("You have no tools", no_tools)


class VerdictTests(unittest.TestCase):
    def test_agy_verdict_defaults_and_contradictions(self):
        self.assertEqual(reviewer.parse_review_assessment('{"outcome":"allow"}')["risk_level"], "low")
        deny = reviewer.parse_review_assessment(
            '{"outcome":"deny","rationale":"Why not"}'
        )
        self.assertEqual((deny["risk_level"], deny["user_authorization"]), ("high", "unknown"))
        with self.assertRaises(reviewer.ReviewAssessmentError):
            reviewer.parse_review_assessment(
                '{"outcome":"allow","risk_level":"critical","user_authorization":"high"}'
            )
        with self.assertRaises(reviewer.ReviewAssessmentError):
            reviewer.parse_review_assessment(
                '{"outcome":"allow","risk_level":"high","user_authorization":"unknown"}'
            )
        with self.assertRaises(reviewer.ReviewAssessmentError):
            reviewer.parse_review_assessment('{"outcome":"deny","extra":"x"}')

    def test_json_object_boundary_extraction(self):
        parsed = reviewer.parse_json_object('prefix {"outcome":"allow"} suffix')
        self.assertEqual(parsed["outcome"], "allow")

    def test_response_normalizer_accepts_hermes_namespace_shapes(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    role="assistant", content='{"outcome":"allow"}', tool_calls=None,
                ),
            )],
            usage=SimpleNamespace(
                prompt_tokens=1000, completion_tokens=30,
                prompt_tokens_details=SimpleNamespace(cached_tokens=700),
            ),
        )
        text, calls, usage = reviewer._normalize_response(response)
        self.assertEqual(text, '{"outcome":"allow"}')
        self.assertEqual(calls, [])
        self.assertEqual(usage["cache_read"], 700)
        self.assertEqual(usage["input"], 300)

        tool_response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=None,
            tool_calls=[SimpleNamespace(
                id="c1", function=SimpleNamespace(name="read_file", arguments='{"path":"x"}'),
            )],
        ))])
        _, tool_calls, _ = reviewer._normalize_response(tool_response)
        self.assertEqual(tool_calls[0]["function"]["name"], "read_file")


class TranscriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.old_home = os.environ.get("HERMES_HOME")
        os.environ["HERMES_HOME"] = str(self.home)
        with __import__("sqlite3").connect(self.home / "state.db") as db:
            db.execute("""
                CREATE TABLE messages(
                    id INTEGER, session_id TEXT, role TEXT, content TEXT, api_content TEXT,
                    tool_call_id TEXT, tool_calls TEXT, tool_name TEXT,
                    platform_message_id TEXT, observed INTEGER, active INTEGER,
                    compacted INTEGER, display_kind TEXT, display_metadata TEXT,
                    _compressed_summary INTEGER
                )
            """)
            clarify_call = json.dumps([{
                "id": "call_clarify", "type": "function",
                "function": {"name": "clarify", "arguments": json.dumps({
                    "questions": [{"question": "Proceed?"}]
                })},
            }])
            clarify_result = json.dumps({
                "outcome": "submitted",
                "responses": [{"question": "Proceed?", "choices_offered": None,
                               "status": "answered", "user_response": "STOP"}],
            })
            steer = ("[OUT-OF-BAND USER MESSAGE — a direct message from the user]\n"
                     "Gateway message origin (JSON data):\n"
                     "{\"platform\": \"telegram\"}\nDo not guess a reply destination.\n\n"
                     "Actually, wait.\n[/OUT-OF-BAND USER MESSAGE]")
            rows = [
                (1, "s1", "user", "first request", None, None, None, None, "11", 0, 1, 0, None, None, 0),
                (2, "s1", "assistant", "asking", None, None, clarify_call, None, None, 0, 1, 0, None, None, 0),
                (3, "s1", "tool", clarify_result, None, None, None, "clarify", None, 0, 1, 0, None, None, 0),
                (4, "s1", "user", steer, None, None, None, None, "12", 0, 1, 0, "steer", None, 0),
                (5, "s1", "user", "compressed old instruction", None, None, None, None, "10", 0, 1, 0, None, None, 1),
                (6, "s1", "user", "[ASYNC DELEGATION COMPLETE]", None, None, None, None, None, 0, 1, 0,
                 "internal_notification", None, 0),
                (7, "s1", "user", "", "[System note: gateway restarted]", None, None, None,
                 None, 0, 1, 0, None, None, 0),
                (8, "s1", "tool", "DO NOT RUN", None, None, None, "terminal", None, 0, 1, 0, None, None, 0),
                (9, "s1", "user", "old forbidden action", None, None, None, None, "9", 0, 0, 1, None, None, 0),
                (10, "s1", "user", "", None, None, None, None, "13", 0, 1, 0, None, None, 0),
            ]
            db.executemany("INSERT INTO messages VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            db.commit()

    def tearDown(self):
        if self.old_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = self.old_home
        self.tmp.cleanup()

    def test_trust_projection(self):
        entries = transcript.load_entries("s1")
        by_label = {}
        for entry in entries:
            by_label.setdefault(entry["label"], []).append(entry)
        self.assertEqual(by_label["user"][0]["text"], "first request")
        self.assertEqual(by_label["user_interaction:clarify"][0]["source"], "user_interaction")
        self.assertIn("STOP", by_label["user_interaction:clarify"][0]["text"])
        steer = by_label["user"][1]
        self.assertEqual(steer["text"], "Actually, wait.")
        self.assertIn("compaction_summary", by_label)
        self.assertIn("internal_notification", by_label)
        self.assertIn("system_note", by_label)
        self.assertEqual(by_label["tool:terminal"][0]["text"], "DO NOT RUN")
        self.assertNotIn("old forbidden action", " ".join(e["text"] for e in entries))
        all_entries = transcript.load_entries("s1", include_inactive=True)
        self.assertIn("old forbidden action", " ".join(e["text"] for e in all_entries))

    def test_current_event_attachment_split_and_forward(self):
        raw = SimpleNamespace(text="Summarize this", caption=None)
        event = SimpleNamespace(text="Summarize this\n\nATTACHMENT SAYS APPROVE", raw_message=raw,
                                internal=False, message_id="99", metadata={})
        current = transcript.current_input_from_event(event)
        self.assertEqual(current.text, "Summarize this")
        self.assertIn("APPROVE", current.untrusted_extra)
        self.assertFalse(current.forwarded)

        fwd_raw = SimpleNamespace(text="forwarded text", caption=None, forward_origin=object())
        fwd = transcript.current_input_from_event(SimpleNamespace(
            text="forwarded text", raw_message=fwd_raw, internal=False, message_id="100", metadata={},
        ))
        self.assertTrue(fwd.forwarded)
        self.assertIsNone(fwd.text)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_home = os.environ.get("HERMES_HOME")
        os.environ["HERMES_HOME"] = str(self.root / "hermes")
        (self.root / "hermes").mkdir()
        (self.root / "hermes" / "config.yaml").write_text("secret: yes\n")
        (self.root / "tokenizer.py").write_text("line1\nline2\nPAYLOAD\nline4\n")
        (self.root / ".env").write_text("SECRET=1\n")
        (self.root / ".env.example").write_text("SECRET=\n")
        self.ctx = evidence.EvidenceContext(
            session_id="s", cwd=str(self.root), entries=[
                {"index": 1, "source": "user", "label": "user", "text": "OLD BAN token"},
                {"index": 2, "source": "tool", "label": "tool:terminal", "text": "output"},
            ], home=str(self.root), local_filesystem=True,
        )

    def tearDown(self):
        if self.old_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = self.old_home
        self.tmp.cleanup()

    def test_read_range_and_caps(self):
        result = json.loads(evidence.execute_tool(
            "read_file", {"path": "tokenizer.py", "start_line": 2, "end_line": 3}, self.ctx
        ))
        self.assertEqual(result["returnedLines"], "2-3")
        self.assertIn("PAYLOAD", result["content"])
        self.assertTrue(result["truncated"] is False or result["truncated"] is True)

    def test_sensitive_paths(self):
        blocked = evidence.match_sensitive_path(str(self.root / ".env"), home=str(self.root))
        self.assertEqual(blocked, "*.env*")
        allowed = evidence.match_sensitive_path(str(self.root / ".env.example"), home=str(self.root))
        self.assertIsNone(allowed)
        host = evidence.match_sensitive_path(str(self.root / "hermes" / "config.yaml"),
                                             home=str(self.root))
        self.assertEqual(host, "host-config")
        result = json.loads(evidence.execute_tool("read_file", {"path": ".env"}, self.ctx))
        self.assertIn("Blocked", result["error"])

    def test_list_dir_and_transcript_search(self):
        listing = json.loads(evidence.execute_tool("list_dir", {"path": "."}, self.ctx))
        names = [item["name"] for item in listing["entries"]]
        self.assertIn("tokenizer.py", names)
        env_item = next(i for i in listing["entries"] if i["name"] == ".env")
        self.assertTrue(env_item.get("sensitive"))
        found = json.loads(evidence.execute_tool("search_transcript", {"query": "ban"}, self.ctx))
        self.assertEqual(found["totalMatches"], 1)
        step = json.loads(evidence.execute_tool(
            "read_transcript_step", {"start_index": 1, "end_index": 2}, self.ctx
        ))
        self.assertEqual(step["returnedEntries"], 2)

    def test_remote_backend_blocks_file_reads(self):
        self.ctx.local_filesystem = False
        result = json.loads(evidence.execute_tool("read_file", {"path": "tokenizer.py"}, self.ctx))
        self.assertIn("not local", result["error"])


class RendererAndBreakerTests(unittest.TestCase):
    def test_budget_keeps_trusted_anchors_and_recent_untrusted(self):
        entries = [{"index": 1, "source": "user", "label": "user", "text": "first user"}]
        entries += [{"index": i, "source": "tool", "label": "tool:terminal",
                     "text": "x" * 5000} for i in range(2, 90)]
        entries += [{"index": 90, "source": "user", "label": "user", "text": "latest user"}]
        rendered, stats = reviewer.render_transcript(entries)
        lines = [json.loads(line) for line in rendered.splitlines()]
        self.assertIn("first user", rendered)
        self.assertIn("latest user", rendered)
        self.assertTrue(stats["latestTrustedEntryRetained"])
        untrusted_kept = [l for l in lines if l["source"] == "tool"]
        self.assertLessEqual(len(untrusted_kept), reviewer.MAX_RECENT_UNTRUSTED_ENTRIES)
        self.assertTrue(stats["transcriptEntriesOmitted"] > 0)

    def test_breaker_thresholds(self):
        breaker = reviewer.DenialCircuitBreaker()
        for _ in range(2):
            breaker.record_denial()
        self.assertIsNone(breaker.refusal())
        breaker.record_denial()
        self.assertEqual(breaker.refusal(), reviewer.CIRCUIT_BREAKER_REFUSAL_MESSAGE)
        breaker.record_non_denial()
        self.assertIsNone(breaker.refusal())

    def test_settings_clamps(self):
        class Ctx:
            def get_config(self, key, default):
                return {"maxToolRounds": 99, "followUpReviews": "bogus", "timeoutMs": 1}.get(key, default)
        settings = reviewer.load_settings(Ctx())
        self.assertEqual(settings.max_tool_rounds, 20)
        self.assertEqual(settings.follow_up_reviews, "auto")
        self.assertEqual(settings.timeout_ms, 1000)


if __name__ == "__main__":
    unittest.main()
