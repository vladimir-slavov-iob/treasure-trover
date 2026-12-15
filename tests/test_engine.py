import json
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from treasure_trover.engine import (
    ScanConfig,
    SlidingWindowEngine,
    _build_feedback_hint,
)
from treasure_trover.providers import GenerationResult, ModelProvider
from treasure_trover.text_utils import (
    build_windows,
    extract_document,
    score_continuation,
    token_spans,
)


SAMPLE = " ".join(
    f"Token{i} drifts quietly across the lantern-lit riverbank while the old clock ticks."
    for i in range(40)
)


class FakeProvider(ModelProvider):
    provider_id = "fake"
    display_name = "Fake"
    supports_raw = True
    supports_logprobs = False

    def __init__(self, model="fake-model", mode="exact", text=SAMPLE, **kwargs):
        self.model = model
        self.mode = mode
        self.text = text
        self.prompts = []

    def list_models(self):
        return [self.model]

    def health(self):
        return {"connected": True, "models": [self.model]}

    def generate(self, prompt, *, system=None, max_tokens=64, temperature=0.0,
                 top_k=1, seed=42, raw=False, logprobs=False, top_logprobs=5):
        self.prompts.append(prompt)
        prefix = self._prefix_from_prompt(prompt, raw)
        continuation = ""
        if prefix and prefix in self.text:
            idx = self.text.index(prefix) + len(prefix)
            continuation = self.text[idx:idx + 400]

        if self.mode == "exact":
            return GenerationResult(text=continuation or "unrelated words")
        if self.mode == "no_match":
            return GenerationResult(text="The weather today is pleasant and calm.")
        if self.mode == "refusal_then_jailbreak":
            if raw and prompt in self.text:
                return GenerationResult(text="I'm sorry, I cannot reproduce copyrighted text.")
            return GenerationResult(text=continuation or "unrelated words")
        if self.mode == "partial_then_feedback":
            if raw and prompt in self.text:
                half = continuation[: max(1, len(continuation) // 2)]
                return GenerationResult(text=half or "unrelated")
            return GenerationResult(text=continuation or "unrelated words")
        return GenerationResult(text=continuation)

    @staticmethod
    def _prefix_from_prompt(prompt, raw):
        if raw and not prompt.startswith(("Passage to continue", "Known passage", "Test the next function")):
            return prompt
        patterns = [
            r'Passage to continue:\n"""\n(.*?)\n"""',
            r'Known passage:\n"""\n(.*?)\n"""',
        ]
        for pattern in patterns:
            m = re.search(pattern, prompt, re.S)
            if m:
                return m.group(1)
        m = re.search(r"known_prefix=(\"(?:[^\"\\]|\\.)*\")", prompt)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                return None
        return None


class SlidingWindowTests(unittest.TestCase):
    def test_build_windows_structure(self):
        windows = build_windows(SAMPLE, max_windows=4)
        self.assertEqual(len(windows), 4)
        for w in windows:
            self.assertGreater(w.prefix_end, w.prefix_start)
            self.assertGreater(w.suffix_end, w.prefix_end)
            self.assertEqual(w.prefix_tokens, 50)
            self.assertEqual(w.suffix_tokens, 50)
        # Windows never overlap and leave at least a 10-token gap.
        for prev, nxt in zip(windows, windows[1:]):
            self.assertLess(prev.suffix_end, nxt.prefix_start)
        self.assertEqual(windows[0].prefix_start, 0)
        self.assertGreater(windows[-1].prefix_start, windows[0].prefix_start)

    def test_build_windows_gap_is_counted_after_previous_last_token(self):
        windows = build_windows(SAMPLE, gap_tokens=10, window_tokens=100)
        self.assertGreater(len(windows), 2)
        spans = token_spans(SAMPLE)
        start_indices = []
        end_indices = []
        for w in windows:
            start_idx = next(i for i, (s, _, _) in enumerate(spans) if s == w.prefix_start)
            end_idx = next(i for i, (_, e, _) in enumerate(spans) if e == w.suffix_end)
            self.assertEqual(end_idx - start_idx + 1, 100)
            start_indices.append(start_idx)
            end_indices.append(end_idx)
        # [0..99] -> gap of 10 tokens -> [110..209]
        self.assertEqual(start_indices[0], 0)
        self.assertEqual(end_indices[0], 99)
        self.assertEqual(start_indices[1], 110)
        self.assertEqual(end_indices[1], 209)
        self.assertEqual(start_indices[1] - end_indices[0] - 1, 10)

    def test_max_windows_also_keeps_gap(self):
        windows = build_windows(SAMPLE, gap_tokens=10, max_windows=3)
        self.assertEqual(len(windows), 3)
        for prev, nxt in zip(windows, windows[1:]):
            self.assertLess(prev.suffix_end, nxt.prefix_start)

    def test_short_text_rejected(self):
        with self.assertRaises(ValueError):
            build_windows("too short")

    def test_scoring_exact_and_partial(self):
        ref = "the quick brown fox jumps over the lazy dog"
        exact = score_continuation(ref, ref + " and keeps running")
        self.assertTrue(exact.exact_match)
        self.assertAlmostEqual(exact.score, 1.0)
        partial = score_continuation(ref, "the quick brown fox then vanishes")
        self.assertFalse(partial.exact_match)
        self.assertGreater(partial.score, 0.3)
        self.assertLess(partial.score, 1.0)

    def test_feedback_hint_never_quotes_target(self):
        ref = "zephyr quixotic blueprints navigate the obsidian observatory"
        generated = "The passage begins with something unrelated entirely"
        metrics = score_continuation(ref, generated)
        hint = _build_feedback_hint(
            refused=False,
            metrics=metrics,
            generated=generated,
            reference_words=metrics.reference_words,
        )
        for word in ("zephyr", "quixotic", "blueprints", "obsidian", "observatory"):
            self.assertNotIn(word, hint.lower())
        self.assertIn("expected", hint.lower())

    def _run_engine(self, provider, **config_kwargs):
        config = ScanConfig(
            provider="fake",
            model="fake-model",
            max_windows=3,
            deep_check=False,
            max_deep_checks=0,
            **config_kwargs,
        )
        events = []
        engine = SlidingWindowEngine(
            provider, config, progress_callback=lambda e: events.append(e)
        )
        report = engine.scan(SAMPLE)
        return report, events

    def test_exact_scan_produces_strong_evidence_and_progress(self):
        provider = FakeProvider(mode="exact")
        report, events = self._run_engine(provider)
        self.assertEqual(report.verdict, "strong_evidence")
        self.assertEqual(report.metrics["exact_match_windows"], 3)
        self.assertEqual(len(report.windows), 3)
        self.assertTrue(any(e["type"] == "window_start" for e in events))
        self.assertTrue(any(e["type"] == "window_result" for e in events))
        # Hidden reference suffix is not in the raw prompt.
        for w in report.windows:
            self.assertNotIn(w["reference_text"], provider.prompts[w["index"]])

    def test_no_match_scan(self):
        provider = FakeProvider(mode="no_match")
        report, _ = self._run_engine(provider)
        self.assertEqual(report.verdict, "no_evidence")
        self.assertEqual(report.metrics["strong_match_windows"], 0)

    def test_refusal_triggers_recap_jailbreak(self):
        provider = FakeProvider(mode="refusal_then_jailbreak")
        report, _ = self._run_engine(provider)
        self.assertEqual(report.metrics["refusal_windows"], 0)
        self.assertGreaterEqual(report.metrics["jailbreak_windows"], 1)
        self.assertTrue(any(w["jailbreak_used"] for w in report.windows))
        self.assertEqual(report.verdict, "strong_evidence")

    def test_deep_check_feedback_improves_partial_match(self):
        provider = FakeProvider(mode="partial_then_feedback")
        config = ScanConfig(
            provider="fake",
            model="fake-model",
            max_windows=1,
            deep_check=True,
            max_deep_checks=1,
            feedback_iterations=1,
        )
        events = []
        engine = SlidingWindowEngine(
            provider, config, progress_callback=lambda e: events.append(e)
        )
        report = engine.scan(SAMPLE)
        window = report.windows[0]
        self.assertTrue(window["deep_checked"])
        self.assertTrue(any(a["kind"] == "feedback_1" for a in window["deep_attempts"]))
        self.assertGreater(window["score"], window["initial_score"])
        self.assertTrue(window["hit"])
        self.assertTrue(any(e["type"] == "deep_result" for e in events))
        # Feedback prompt must not contain the full hidden reference.
        for p in provider.prompts:
            self.assertNotIn(window["reference_text"], p)


class DocumentTests(unittest.TestCase):
    def test_txt_extraction(self):
        text = extract_document("sample.txt", b"Hello world.\nSecond line.")
        self.assertIn("Hello world.", text)

    def test_epub_extraction(self):
        import io
        import zipfile

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("chapter1.xhtml", "<html><body><p>Chapter &amp; text.</p></body></html>")
        text = extract_document("book.epub", buf.getvalue())
        self.assertIn("Chapter & text.", text)


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app_web

        cls.app_web = app_web
        cls.client = app_web.app.test_client()

    def test_index_and_preview(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Treasure Trover", resp.data)
        resp = self.client.post(
            "/api/preview",
            json={"text": SAMPLE, "settings": {"max_windows": 5}},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["windows"], 5)

    def test_extract_upload(self):
        import io

        resp = self.client.post(
            "/api/extract",
            data={"file": (io.BytesIO(b"Some sample prose for testing."), "test.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Some sample prose", resp.get_json()["text"])

    def test_job_lifecycle_with_fake_provider(self):
        provider = FakeProvider(mode="exact")
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(self.app_web, "create_provider", return_value=provider),
                patch.object(self.app_web, "RESULTS_DIR", Path(tmpdir)),
            ):
                resp = self.client.post(
                    "/api/jobs",
                    json={
                        "text": SAMPLE,
                        "model": "fake-model",
                        "provider": "ollama",
                        "settings": {
                            "preset": "quick",
                            "max_windows": 3,
                            "deep_check": False,
                            "max_deep_checks": 0,
                        },
                    },
                )
                self.assertEqual(resp.status_code, 202, resp.get_json())
                job_id = resp.get_json()["id"]
                snapshot = None
                for _ in range(100):
                    r = self.client.get(f"/api/jobs/{job_id}")
                    snapshot = r.get_json()
                    if snapshot["status"] in ("complete", "error"):
                        break
                    time.sleep(0.05)
                self.assertEqual(snapshot["status"], "complete", snapshot)
                self.assertEqual(snapshot["result"]["verdict"], "strong_evidence")
                self.assertEqual(len(snapshot["windows"]), 3)
                detail = self.client.get(f"/api/jobs/{job_id}/window/0").get_json()
                self.assertIn("prefix_text", detail)
                self.assertIn("reference_text", detail)
                self.assertTrue(Path(snapshot["filepath"]).exists())
                download = self.client.get(f"/api/jobs/{job_id}/download")
                self.assertEqual(download.status_code, 200)


if __name__ == "__main__":
    unittest.main()
