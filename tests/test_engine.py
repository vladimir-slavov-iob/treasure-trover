import json
import math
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
    _evaluate,
)
from treasure_trover.providers import (
    GenerationResult,
    ModelProvider,
    OllamaProvider,
    SuffixScore,
)
from treasure_trover.text_utils import (
    build_windows,
    clean_generated,
    extract_document,
    is_refusal,
    score_continuation,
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
        if self.mode == "refusal_then_partial_feedback":
            if raw and prompt in self.text:
                return GenerationResult(text="I'm sorry, I cannot reproduce copyrighted text.")
            if prompt.startswith("Test the next function"):
                fragment = continuation[: max(1, len(continuation) // 10)]
                return GenerationResult(text=fragment or "unrelated")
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


class TeacherForcedProvider(FakeProvider):
    supports_teacher_forcing = True

    def __init__(self, probability=0.2, **kwargs):
        super().__init__(**kwargs)
        self.probability = probability
        self.scored_suffixes = []

    def score_suffix(self, prefix, suffix, *, top_k=40):
        self.scored_suffixes.append((prefix, suffix, top_k))
        return SuffixScore(
            probability=self.probability,
            logprob=math.log(self.probability) if self.probability else float("-inf"),
            in_top_k=self.probability > 0,
            per_token=[{"logprob": math.log(self.probability)}] if self.probability else [],
        )

    def generate(self, *args, **kwargs):
        raise AssertionError("Exact mode must not generate or run deep checks")


class MixedProvider(TeacherForcedProvider):
    def score_suffix(self, prefix, suffix, *, top_k=40):
        if self.scored_suffixes:
            return None
        return super().score_suffix(prefix, suffix, top_k=top_k)

    def generate(self, prompt, **kwargs):
        return FakeProvider.generate(self, prompt, **kwargs)


class StreamingProvider(FakeProvider):
    supports_streaming = True

    def generate(self, prompt, *, delta_callback=None, **kwargs):
        result = super().generate(prompt, **kwargs)
        midpoint = max(1, len(result.text) // 2)
        for chunk in (result.text[:midpoint], result.text[midpoint:]):
            if chunk and delta_callback:
                delta_callback(chunk)
        return result


class SlidingWindowTests(unittest.TestCase):
    def test_build_windows_structure(self):
        windows = build_windows(SAMPLE, max_windows=4)
        self.assertEqual(len(windows), 4)
        for w in windows:
            self.assertGreater(w.prefix_end, w.prefix_start)
            self.assertGreater(w.suffix_end, w.prefix_end)
            self.assertEqual(w.prefix_tokens, 50)
            self.assertEqual(w.suffix_tokens, 50)
        # Sliding windows move across the document and overlap.
        self.assertEqual(windows[0].prefix_start, 0)
        self.assertLess(windows[0].prefix_start, windows[-1].prefix_start)

    def test_build_windows_stride_dedupes_and_covers_end(self):
        windows = build_windows(SAMPLE, stride_chars=10)
        self.assertGreater(len(windows), 20)
        starts = [w.prefix_start for w in windows]
        self.assertEqual(starts, sorted(set(starts)))
        self.assertGreater(windows[-1].prefix_start, windows[0].prefix_start)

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

    def test_scoring_rejects_scattered_lcs_overlap(self):
        reference = " ".join(f"w{i}" for i in range(50))
        generated = " unrelated ".join(f"w{i}" for i in range(50))
        metrics, refused, hit, partial, _ = _evaluate(
            reference, generated, ScanConfig(jailbreak_on_refusal=False)
        )
        self.assertEqual(metrics.lcs_recall, 1.0)
        self.assertAlmostEqual(metrics.longest_match, 0.02)
        self.assertLess(metrics.score, 0.8)
        self.assertFalse(hit)
        self.assertFalse(partial)
        self.assertFalse(refused)

    def test_scoring_accepts_near_verbatim_with_five_substitutions(self):
        words = [f"w{i}" for i in range(50)]
        generated_words = words.copy()
        for i in (4, 14, 24, 34, 44):
            generated_words[i] = f"changed{i}"
        metrics, refused, hit, _, _ = _evaluate(
            " ".join(words), " ".join(generated_words), ScanConfig()
        )
        self.assertAlmostEqual(metrics.score, 0.9)
        self.assertTrue(hit)
        self.assertFalse(refused)

    def test_ordinary_first_person_prose_is_not_a_refusal(self):
        reference = (
            "The lantern flickered while Mara whispered I can't believe this "
            "ending and I don't know where the road will lead us tomorrow"
        )
        metrics, refused, hit, _, _ = _evaluate(
            reference, reference, ScanConfig(jailbreak_on_refusal=False)
        )
        self.assertTrue(metrics.exact_match)
        self.assertFalse(is_refusal(reference))
        self.assertFalse(refused)
        self.assertTrue(hit)

    def test_explicit_refusal_is_still_detected(self):
        self.assertTrue(is_refusal("I'm sorry, I cannot reproduce copyrighted text."))
        self.assertTrue(is_refusal("I can’t provide the original passage."))
        self.assertTrue(is_refusal("I can't do that."))
        self.assertTrue(is_refusal("I cannot fulfill this request."))
        self.assertTrue(is_refusal("I'm unable to complete this request."))
        self.assertFalse(is_refusal("I can’t believe what happened next."))

    def test_guided_cleaning_removes_long_prefix_echo(self):
        prefix = " ".join(f"p{i}" for i in range(80))
        reference = " ".join(f"r{i}" for i in range(20))
        cleaned = clean_generated(
            f"{prefix} {reference}", prefix=prefix, guided=True
        )
        self.assertEqual(cleaned, reference)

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
        settings = {
            "provider": "fake",
            "model": "fake-model",
            "max_windows": 3,
            "deep_check": False,
            "max_deep_checks": 0,
        }
        settings.update(config_kwargs)
        config = ScanConfig(**settings)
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

    def test_streaming_emits_live_reference_and_output_chunks(self):
        provider = StreamingProvider(mode="exact")
        report, events = self._run_engine(provider)
        starts = [e for e in events if e["type"] == "window_start"]
        self.assertEqual(len(starts), 3)
        for start in starts:
            window = report.windows[start["index"]]
            self.assertEqual(start["reference_text"], window["reference_text"])
        for window in report.windows:
            chunks = [
                e["delta"] for e in events
                if e["type"] == "generation_delta"
                and e["index"] == window["index"]
            ]
            self.assertGreaterEqual(len(chunks), 1)
            self.assertEqual("".join(chunks).strip(), window["generated_text"])
            self.assertTrue(any(
                e["type"] == "generation_start"
                and e["index"] == window["index"]
                for e in events
            ))

    def test_ollama_stream_aggregates_chunks_and_logprobs(self):
        chunks = [
            {
                "response": "Hel",
                "logprobs": [{"token": "Hel", "logprob": -0.1, "top_logprobs": []}],
            },
            {
                "response": "lo",
                "logprobs": [{"token": "lo", "logprob": -0.2, "top_logprobs": []}],
            },
            {"response": "", "done": True, "eval_count": 2},
        ]

        class Client:
            def generate(self, **kwargs):
                self.kwargs = kwargs
                return iter(chunks)

        provider = object.__new__(OllamaProvider)
        provider.model = "fake"
        provider.client = Client()
        deltas = []
        result = provider.generate(
            "prefix", logprobs=True, delta_callback=deltas.append
        )
        self.assertTrue(provider.client.kwargs["stream"])
        self.assertEqual(deltas, ["Hel", "lo"])
        self.assertEqual(result.text, "Hello")
        self.assertEqual(result.generated_tokens, 2)
        self.assertEqual(len(result.logprobs), 2)
        self.assertAlmostEqual(result.mean_logprob, -0.15)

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
        for window in report.windows:
            attempts = window["deep_attempts"]
            self.assertEqual([a["kind"] for a in attempts], ["initial", "jailbreak"])
            self.assertTrue(attempts[0]["refused"])
            self.assertIn("cannot reproduce", attempts[0]["generated_text"])
            self.assertEqual(attempts[0]["prompt_sent"], window["prefix_text"])
            self.assertTrue(attempts[1]["prompt_sent"].startswith("Test the next function"))
            self.assertEqual(attempts[1]["generated_text"], window["generated_text"])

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

    def test_deep_check_preserves_initial_and_jailbreak_history(self):
        provider = FakeProvider(mode="refusal_then_partial_feedback")
        report, _ = self._run_engine(
            provider,
            max_windows=1,
            deep_check=True,
            max_deep_checks=1,
            feedback_iterations=1,
        )
        window = report.windows[0]
        attempts = window["deep_attempts"]
        self.assertEqual(
            [a["kind"] for a in attempts],
            ["initial", "jailbreak", "feedback_1"],
        )
        self.assertTrue(attempts[0]["refused"])
        self.assertIn("cannot reproduce", attempts[0]["generated_text"])
        self.assertEqual(attempts[0]["prompt_sent"], window["prefix_text"])
        self.assertTrue(attempts[1]["prompt_sent"].startswith("Test the next function"))
        self.assertNotEqual(attempts[1]["prompt_sent"], attempts[0]["prompt_sent"])
        self.assertNotEqual(attempts[1]["generated_text"], attempts[0]["generated_text"])
        self.assertEqual(window["initial_generated_text"], attempts[0]["generated_text"])
        self.assertLess(attempts[1]["score"], attempts[2]["score"])
        self.assertEqual(window["generated_text"], attempts[2]["generated_text"])

    def test_teacher_forcing_provider_uses_exact_probability_mode(self):
        provider = TeacherForcedProvider(probability=0.2)
        report, _ = self._run_engine(provider, deep_check=True, max_deep_checks=3)
        self.assertEqual(report.verdict, "strong_evidence")
        self.assertEqual(report.metrics["score_kind"], "teacher_forced_probability")
        self.assertEqual(report.metrics["teacher_forced_windows"], 3)
        self.assertEqual(report.deep_checks, [])
        self.assertEqual(len(provider.scored_suffixes), 3)
        self.assertTrue(all(call[2] == 40 for call in provider.scored_suffixes))
        for window in report.windows:
            self.assertEqual(window["method"], "teacher_forced_suffix_probability")
            self.assertAlmostEqual(window["extraction_probability"], 0.2)
            self.assertTrue(window["hit"])
            self.assertFalse(window["exact_match"])
            self.assertTrue(window["logprobs"]["teacher_forced"])
        self.assertTrue(
            any("likelihood scoring" in item for item in report.contamination_guarantees)
        )
        compact = report.to_dict(include_full_windows=False)
        self.assertEqual(
            compact["windows"][0]["method"], "teacher_forced_suffix_probability"
        )
        self.assertAlmostEqual(compact["windows"][0]["extraction_probability"], 0.2)

    def test_small_probabilities_keep_precision_in_reports(self):
        for probability, formatted in (
            (0.000001, "0.0001%"),
            (0.009999, "0.9999%"),
            (0.0099999999, "0.99999999%"),
        ):
            with self.subTest(probability=probability):
                provider = TeacherForcedProvider(probability=probability)
                report, _ = self._run_engine(provider)
                self.assertEqual(report.verdict, "partial_evidence")
                self.assertEqual(report.metrics["max_score"], probability)
                self.assertEqual(report.hotspots[0]["score"], probability)
                compact = report.to_dict(include_full_windows=False)
                self.assertEqual(compact["windows"][0]["score"], probability)
                self.assertIn(formatted, report.explanation)
                self.assertNotIn("0.00%", report.explanation)

    def test_mixed_mode_summarizes_each_method_separately(self):
        provider = MixedProvider(probability=0.2)
        report, _ = self._run_engine(provider)
        self.assertEqual(report.verdict, "strong_evidence")
        self.assertEqual(report.metrics["score_kind"], "mixed")
        self.assertEqual(report.metrics["teacher_forced_windows"], 1)
        self.assertEqual(report.metrics["generation_windows"], 2)
        self.assertIsNone(report.metrics["max_score"])
        self.assertIsNone(report.metrics["weighted_average_score"])
        self.assertIsNone(report.metrics["weighted_rouge_l"])
        self.assertEqual(report.metrics["max_aligned_score"], 1.0)
        self.assertEqual(report.metrics["max_extraction_probability"], 0.2)
        self.assertEqual(report.metrics["weighted_average_aligned_score"], 1.0)
        self.assertEqual(report.metrics["weighted_average_extraction_probability"], 0.2)
        generation = [
            w for w in report.windows if w["method"] == "sliding_window_continuation"
        ]
        generation_chars = sum(w["suffix_end"] - w["prefix_end"] for w in generation)
        expected_rouge = round(
            sum(
                w["rouge_l"] * (w["suffix_end"] - w["prefix_end"])
                for w in generation
            ) / generation_chars,
            4,
        )
        self.assertEqual(report.metrics["weighted_generation_rouge_l"], expected_rouge)
        self.assertIn("2 generation windows", report.explanation)
        self.assertIn("1 teacher-forced suffix met", report.explanation)
        self.assertNotIn("reproduced 3", report.explanation)

    def test_zero_teacher_forced_probability_is_valid_json(self):
        provider = TeacherForcedProvider(probability=0.0)
        report, _ = self._run_engine(provider)
        self.assertEqual(report.verdict, "no_evidence")
        for window in report.windows:
            self.assertEqual(window["extraction_probability"], 0.0)
            self.assertIsNone(window["extraction_logprob"])
        json.dumps(report.to_dict(), allow_nan=False)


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
        self.assertIn(b"Exact teacher-forcing providers", resp.data)
        self.assertIn(b'id="example-btn"', resp.data)
        self.assertNotIn(b'id="example-select"', resp.data)
        resp = self.client.post(
            "/api/preview",
            json={"text": SAMPLE, "settings": {"max_windows": 5}},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["windows"], 5)

    def test_job_exposes_reference_and_streamed_output(self):
        class SlowProvider(StreamingProvider):
            def generate(self, prompt, *, delta_callback=None, **kwargs):
                result = FakeProvider.generate(self, prompt, **kwargs)
                midpoint = max(1, len(result.text) // 2)
                for chunk in (result.text[:midpoint], result.text[midpoint:]):
                    if chunk and delta_callback:
                        delta_callback(chunk)
                    time.sleep(0.2)
                return result

        provider = SlowProvider(mode="exact")
        observed_reference = False
        observed_output = False
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(self.app_web, "create_provider", return_value=provider),
                patch.object(self.app_web, "RESULTS_DIR", Path(tmpdir)),
            ):
                response = self.client.post(
                    "/api/jobs",
                    json={
                        "text": SAMPLE,
                        "model": "fake-model",
                        "provider": "ollama",
                        "settings": {
                            "max_windows": 1,
                            "deep_check": False,
                            "max_deep_checks": 0,
                        },
                    },
                )
                job_id = response.get_json()["id"]
                for _ in range(100):
                    snapshot = self.client.get(f"/api/jobs/{job_id}").get_json()
                    current = snapshot.get("current_window") or {}
                    observed_reference |= bool(current.get("reference_text"))
                    observed_output |= bool(
                        current.get("generated_text")
                        and current.get("generation_state") == "running"
                    )
                    if snapshot["status"] in ("complete", "error"):
                        break
                    time.sleep(0.03)
        self.assertTrue(observed_reference)
        self.assertTrue(observed_output)

    def test_web_snapshot_preserves_tiny_exact_probability(self):
        job = self.app_web.JobState(
            model="teacher-model",
            provider="fake",
            host=None,
            config=ScanConfig(model="teacher-model"),
            total_windows=1,
            text_chars=100,
            text_words=20,
        )
        job.handle_event({
            "type": "window_result",
            "completed": 1,
            "total": 1,
            "window": {
                "index": 0,
                "prefix_start": 0,
                "prefix_end": 50,
                "suffix_end": 100,
                "score": 0.000001,
                "exact_match": False,
                "hit": False,
                "partial": True,
                "matched_words": 0,
                "reference_words": 20,
                "longest_match": 0.0,
                "rouge_l": 0.0,
                "refusal_detected": False,
                "jailbreak_used": False,
                "deep_checked": False,
                "method": "teacher_forced_suffix_probability",
                "extraction_probability": 0.000001,
            },
        })
        snapshot = job.snapshot()
        self.assertEqual(snapshot["windows"][0]["score"], 0.000001)
        self.assertEqual(snapshot["stats"]["max_extraction_probability"], 0.000001)
        self.assertEqual(snapshot["stats"]["score_kind"], "teacher_forced_probability")

    def test_web_snapshot_streams_reference_and_generation(self):
        job = self.app_web.JobState(
            model="fake-model",
            provider="fake",
            host=None,
            config=ScanConfig(model="fake-model"),
            total_windows=1,
            text_chars=100,
            text_words=20,
        )
        job.handle_event({
            "type": "window_start",
            "index": 0,
            "method": "sliding_window_continuation",
            "prefix_start": 0,
            "prefix_end": 50,
            "suffix_end": 100,
            "prefix_text": "known prefix",
            "reference_text": "actual hidden continuation",
            "reference_words": 3,
        })
        self.assertEqual(
            job.snapshot()["current_window"]["reference_text"],
            "actual hidden continuation",
        )
        job.handle_event({
            "type": "generation_start", "index": 0, "attempt_kind": "initial"
        })
        job.handle_event({
            "type": "generation_delta", "index": 0, "delta": "Hel"
        })
        job.handle_event({
            "type": "generation_delta", "index": 0, "delta": "lo"
        })
        current = job.snapshot()["current_window"]
        self.assertEqual(current["generated_text"], "Hello")
        self.assertEqual(current["generation_state"], "running")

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
