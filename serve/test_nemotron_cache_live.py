"""Opt-in integration check against a running Nemotron service; sends three short requests."""
import json
import os
import unittest
import urllib.request
import uuid


BASE = os.environ.get("STRATA_NEMOTRON_CACHE_URL")


@unittest.skipUnless(BASE, "set STRATA_NEMOTRON_CACHE_URL to exercise a running service")
class NemotronCacheMonitorLive(unittest.TestCase):
    def get_metrics(self):
        with urllib.request.urlopen(BASE + "/metrics", timeout=15) as response:
            return json.load(response)["conversation_cache"]

    def chat(self, messages):
        body = {"model": "nemotron-3.5-super", "messages": messages, "temperature": 0, "max_tokens": 8,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as response:
            return json.load(response)

    def test_enabled_budget_checkpoint_slots_and_switch_events(self):
        initial = self.get_metrics()
        self.assertTrue(initial["enabled"])
        self.assertEqual(initial["budget_mib"], 4096)
        self.assertIsNone(initial["slots"])
        self.assertEqual(initial["checkpoint_slots"], 6)
        run_id = uuid.uuid4().hex
        a = [{"role": "system", "content": f"Cache metrics test A {run_id}, answer briefly."},
             {"role": "user", "content": "What comes after 101?"}]
        first = self.chat(a)
        a.append({"role": "assistant", "content": first["choices"][0]["message"]["content"]})
        before_park = self.get_metrics()
        self.chat([{"role": "system", "content": f"Cache metrics test B {run_id}, answer briefly."},
                   {"role": "user", "content": "Name the first month."}])
        parked = self.get_metrics()
        self.assertEqual(parked["parks"], before_park["parks"] + 1)
        self.assertEqual(parked["parked"], before_park["parked"] + 1)
        self.assertEqual(parked["evictions"], before_park["evictions"])
        kv_bytes = ((parked["last_tokens"] * 6984 + 4095) // 4096) * 4096
        self.assertEqual(parked["bytes"] - before_park["bytes"], 2 * 172687360 + kv_bytes)
        a.append({"role": "user", "content": "What comes after 102?"})
        result = self.chat(a)
        restored = self.get_metrics()
        self.assertGreater(result["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertGreater(restored["restores"], parked["restores"])
        self.assertGreaterEqual(restored["bytes"], 0)


if __name__ == "__main__":
    unittest.main()
