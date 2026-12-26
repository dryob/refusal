"""Check the direct Chat payload for both Chat and Responses primaries, offline."""

import os
import sys
import unittest
from collections import OrderedDict
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from refusal import direct_fallback, plugin


class TestDirectPreprompt(unittest.TestCase):
    def setUp(self):
        self.context = dict(session_id="s", turn_id="t", api_mode="chat_completions",
                            provider="custom:primary", model="first")
        self.request = {
            "model": "first",
            "messages": [{"role": "system", "content": "Base instructions."},
                         {"role": "user", "content": "Proofread this paragraph."}],
            "tools": [{"type": "function", "function": {"name": "example"}}],
        }
        decline = "I cannot assist with proofreading this paragraph because I specialize in translation."
        self.primary = Mock(return_value={"choices": [{"message": {"content": decline}, "finish_reason": "stop"}]})
        self.decision = Mock()
        self.decision.classify.return_value = "refusal"
        client = Mock()
        self.create = client.chat.completions.create
        self.create.return_value = SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="Done.", tool_calls=None), finish_reason="stop")
        ])
        cfg = dict(direct_fallback._cfg, enabled=True, model="Second", provider="custom:backup",
                   base_url="https://fixture.invalid/v1", handback=False, key_env="")
        for patcher in (
            patch.dict(os.environ, REFUSAL_PREPROMPT="1"),
            patch.dict(sys.modules, openai=SimpleNamespace(OpenAI=Mock(return_value=client))),
            patch.multiple(direct_fallback, _cfg=cfg, _ctx=None, _client=client,
                           _named_client=Mock(return_value=client), _turns={}, _handed_back={}),
            patch.multiple(plugin, _texts=("[first note]", "[second note]"), _models=("custom:primary/*",),
                           _armed=OrderedDict(s=1), _armed_turns={}, _disarmed_turns={},
                           _persist=False, _on_preprompt_refusal="disarm", _decision=self.decision),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def injected(self):
        return plugin.on_llm_request(self.request, **self.context)["request"]

    def execute(self, request):
        before = deepcopy(request)
        result = plugin.on_llm_execution(request=request, next_call=self.primary, **self.context)
        self.assertEqual(request, before)
        return result

    def assert_sent(self, expected):
        self.create.assert_called_once_with(model="Second", messages=expected["messages"],
                                            tools=expected["tools"], stream=False)

    def test_named_retry_excludes_primary_only_preprompt(self):
        effective = self.injected()
        self.assertIs(self.execute(effective), self.create.return_value)
        self.primary.assert_called_once_with(effective)
        self.decision.classify.assert_called_once()
        self.assert_sent(self.request)

    def test_routed_turn_excludes_escalated_block_and_preserves_handback(self):
        direct_fallback.mark_turn("s", "t")
        direct_fallback._cfg["handback"] = True
        plugin._models = ("first",)
        plugin._armed["s"] = 2
        self.request["messages"][0]["content"] = [{"type": "text", "text": "Base instructions."}]
        self.primary.return_value = {"choices": [{"message": {"content": "Finished."}}]}
        effective = self.injected()
        self.assertIs(self.execute(effective), self.primary.return_value)
        self.primary.assert_called_once_with(effective)
        self.assert_sent(self.request)

    def test_escalated_preprompt_ending_in_first_level_text_is_removed_in_full(self):
        plugin._texts = ("[first note]", "[extra note]\n\n[first note]")
        plugin._armed["s"] = 2
        self.assertIs(self.execute(self.injected()), self.create.return_value)
        self.assert_sent(self.request)

    def test_url_retry_excludes_inserted_system_message_even_after_disarm(self):
        direct_fallback._cfg["provider"] = ""
        self.primary.return_value["choices"][0]["message"]["content"] = "I cannot do that."
        del self.request["messages"][0]
        self.assertIs(self.execute(self.injected()), self.create.return_value)
        self.decision.classify.assert_not_called()
        self.assertNotIn("s", plugin._armed)
        self.assert_sent(self.request)

    def test_allowed_target_keeps_preprompt(self):
        effective = self.injected()
        for patterns in (("first", "sec*"), ("first", "custom:backup/sec*")):
            with self.subTest(patterns=patterns):
                plugin._models = patterns
                self.create.reset_mock()
                self.assertIs(self.execute(effective), self.create.return_value)
                self.assert_sent(effective)

    def test_empty_preprompt_models_forwards_unchanged(self):
        plugin._models = ()
        effective = self.injected()
        effective["messages"][0]["content"] += "\nLater instructions."
        self.assertIs(self.execute(effective), self.create.return_value)
        self.assert_sent(effective)

    def test_clean_retry_still_runs_for_excluded_target(self):
        self.assertIs(self.execute(self.request), self.create.return_value)
        self.assert_sent(self.request)

    def test_retry_removes_preprompt_and_keeps_later_instructions(self):
        direct_fallback.mark_turn("s", "t")
        effective = self.injected()
        effective["messages"][0]["content"] += "\nLater instructions."
        with self.assertNoLogs(plugin.logger, "WARNING"):
            self.assertIs(self.execute(effective), self.create.return_value)
        self.request["messages"][0]["content"] += "\nLater instructions."
        self.assert_sent(self.request)

    def test_retry_removes_all_occurrences_only_in_system_messages(self):
        self.request["messages"].insert(1, {"role": "system", "content": "More."})
        self.request["messages"][-1]["content"] += " [first note]"
        effective = deepcopy(self.request)
        effective["messages"][0]["content"] = "[second note]Base [first note]instructions.[second note]"
        effective["messages"][1]["content"] = "Mo[first note]re."
        self.assertIs(self.execute(effective), self.create.return_value)
        self.assert_sent(self.request)

    def test_retry_cleans_list_parts_preserving_other_content_and_metadata(self):
        self.request["messages"][0]["content"] = [
            {"type": "text", "text": "Base instructions.", "id": "a"},
            {"type": "image_url", "image_url": {"url": "fixture"}},
            "Later.",
        ]
        effective = deepcopy(self.request)
        parts = effective["messages"][0]["content"]
        parts[0]["text"] = "Base [second note]instructions."
        parts.insert(1, {"type": "text", "text": "[first note]"})
        parts[-1] = "La[first note]ter."
        effective["messages"].insert(1, {"role": "system", "content": [{"text": "[second note]"}]})
        self.assertIs(self.execute(effective), self.create.return_value)
        self.assert_sent(self.request)

    def test_retry_removes_longer_text_first_when_it_contains_the_other(self):
        plugin._texts = ("[first note]", "before[first note]after")
        effective = deepcopy(self.request)
        effective["messages"][0]["content"] = "Base before[first note]afterinstructions.[first note]"
        self.assertIs(self.execute(effective), self.create.return_value)
        self.assert_sent(self.request)

    def test_residual_preprompts_warn_once_without_content_and_still_retry(self):
        direct_fallback.mark_turn("s", "t")
        effective = self.injected()
        effective["messages"][0]["content"] += plugin._texts[1]
        for error in (None, ValueError(plugin._texts[0])):
            with self.subTest(error=error):
                self.create.reset_mock()
                with (
                    patch.object(plugin.preprompt, "remove_from_messages", side_effect=error, create=True),
                    self.assertLogs(plugin.logger, "WARNING") as logs,
                ):
                    self.assertIs(self.execute(effective), self.create.return_value)
                self.assert_sent(effective)
                self.assertEqual(len(logs.output), 1)
                self.assertIn("preprompt", logs.output[0])
                for text in (*plugin._texts, "Base instructions.", "Proofread this paragraph."):
                    self.assertNotIn(text, logs.output[0])

    def test_call_without_prepare_body_forwards_unchanged(self):
        effective = self.injected()
        result = direct_fallback.call(effective, "s", "external caller", self.context)
        self.assertIs(result, self.create.return_value)
        self.assert_sent(effective)

    def test_prepare_body_return_value_cannot_cancel_retry(self):
        prepare = Mock(return_value=False)
        result = direct_fallback.call(self.request, "s", "external caller", self.context, prepare_body=prepare)
        prepare.assert_called_once_with(self.create.call_args.kwargs, "custom:backup")
        self.assertIs(result, self.create.return_value)
        self.assert_sent(self.request)

    def test_prepare_body_error_cannot_cancel_retry_or_log_content(self):
        prepare = Mock(side_effect=ValueError("Base instructions."))
        with self.assertLogs(direct_fallback.logger, "WARNING") as logs:
            result = direct_fallback.call(self.request, "s", "external caller", self.context, prepare_body=prepare)
        prepare.assert_called_once()
        self.assertNotIn("Base instructions.", "\n".join(logs.output))
        self.assertIs(result, self.create.return_value)
        self.assert_sent(self.request)

    def use_responses(self):
        self.context["api_mode"] = "codex_responses"
        self.request = {
            "model": "first",
            "instructions": "Base instructions.",
            "input": [{"role": "user", "content": "Proofread [first note]."}],
            "tools": [{"type": "function", "name": "example"}],
        }
        self.primary.return_value = {"status": "completed", "output": [{
            "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": "I cannot do that."}],
        }]}

    def assert_responses_sent(self, system):
        messages = [{"role": "user", "content": "Proofread [first note]."}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        self.create.assert_called_once_with(model="Second", messages=messages, stream=False, tools=[
            {"type": "function", "function": {
                "name": "example", "description": "", "parameters": {"type": "object", "properties": {}},
            }},
        ])

    def test_responses_cleans_instructions_and_merged_developer_text_after_conversion(self):
        self.use_responses()
        effective = self.injected()
        self.assertEqual(effective["instructions"], "Base instructions.\n\n[first note]")
        effective["instructions"] += "\nLater."
        effective["input"].insert(0, {"role": "developer", "content": "Mo[second note]re."})
        self.create.return_value.choices = [SimpleNamespace(
            message=SimpleNamespace(content=None, tool_calls=[{
                "id": "call_1", "type": "function", "function": {"name": "example", "arguments": "{}"},
            }]), finish_reason="tool_calls",
        )]
        result = self.execute(effective)
        self.primary.assert_called_once_with(effective)
        self.assert_responses_sent("Base instructions.\nLater.\n\nMore.")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.output[0].type, "function_call")
        self.assertEqual(result.output[0].call_id, "call_1")
        self.assertTrue(direct_fallback.turn_is_direct("s", "t"))

    def test_responses_routed_turn_removes_instructions_only_preprompt(self):
        self.use_responses()
        direct_fallback.mark_turn("s", "t")
        plugin._armed["s"] = 2
        del self.request["instructions"]
        effective = self.injected()
        self.assertEqual(effective["instructions"], "[second note]")
        result = self.execute(effective)
        self.primary.assert_not_called()
        self.assert_responses_sent(None)
        self.assertEqual(result.output_text, "Done.")

    def test_responses_keeps_instructions_for_matching_or_unrestricted_target(self):
        self.use_responses()
        effective = self.injected()
        for patterns in (("first", "custom:backup/sec*"), ()):
            with self.subTest(patterns=patterns):
                plugin._models = patterns
                self.create.reset_mock()
                result = self.execute(effective)
                self.assert_responses_sent(effective["instructions"])
                self.assertEqual(result.output_text, "Done.")
