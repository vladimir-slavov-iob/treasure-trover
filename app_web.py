"""Web application for Treasure Trover.

Run with:  python3 app_web.py
Then open: http://localhost:5000
"""

from __future__ import annotations

import copy
import json
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from flask import Flask, jsonify, render_template, request, send_file

from treasure_trover.engine import CancelledError, ScanConfig, SlidingWindowEngine
from treasure_trover.providers import (
    ProviderError,
    create_provider,
    provider_descriptions,
)
from treasure_trover.text_utils import (
    approx_token_count,
    build_windows,
    extract_document,
    word_count,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB uploads


class JobState:
    """Thread-safe state for one background scan job."""

    def __init__(
        self,
        *,
        model: str,
        provider: str,
        host: Optional[str],
        config: ScanConfig,
        total_windows: int,
        text_chars: int,
        text_words: int,
        filename: Optional[str] = None,
    ):
        self.id = uuid.uuid4().hex
        self.model = model
        self.provider = provider
        self.host = host
        self.config = config
        self.total_windows = total_windows
        self.text_chars = text_chars
        self.text_words = text_words
        self.filename = filename
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()

        self.status = "queued"       # queued | scanning | deep_check | complete | error | cancelled
        self.stage = "queued"
        self.error: Optional[str] = None
        self.created_at = time.time()
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.completed_windows = 0
        self.current_index: Optional[int] = None
        self.current_window: Optional[Dict[str, Any]] = None
        self.windows_compact: Dict[int, Dict[str, Any]] = {}
        self.window_details: Dict[int, Dict[str, Any]] = {}
        self.result: Optional[Dict[str, Any]] = None
        self.filepath: Optional[str] = None
        self.deep_completed = 0
        self.deep_total = 0
        self.eta_seconds: Optional[float] = None

        # Running counters for live stats.
        self._strong = 0
        self._partial = 0
        self._exact = 0
        self._refusals = 0
        self._jailbreaks = 0
        self._deep_checked = 0
        self._max_score = 0.0
        self._weighted_hit_chars = 0
        self._total_suffix_chars = 0

    # -- counters -----------------------------------------------------------
    def _remove_counter(self, old: Optional[Dict[str, Any]]) -> None:
        if not old:
            return
        self._strong -= 1 if old.get("hit") else 0
        self._partial -= 1 if old.get("partial") else 0
        self._exact -= 1 if old.get("exact_match") else 0
        self._refusals -= 1 if old.get("refusal_detected") else 0
        self._jailbreaks -= 1 if old.get("jailbreak_used") else 0
        self._deep_checked -= 1 if old.get("deep_checked") else 0
        length = max(0, int(old.get("suffix_end", 0)) - int(old.get("prefix_end", 0)))
        self._total_suffix_chars -= length
        if old.get("hit"):
            self._weighted_hit_chars -= length

    def _add_counter(self, new: Dict[str, Any]) -> None:
        self._strong += 1 if new.get("hit") else 0
        self._partial += 1 if new.get("partial") else 0
        self._exact += 1 if new.get("exact_match") else 0
        self._refusals += 1 if new.get("refusal_detected") else 0
        self._jailbreaks += 1 if new.get("jailbreak_used") else 0
        self._deep_checked += 1 if new.get("deep_checked") else 0
        length = max(0, int(new.get("suffix_end", 0)) - int(new.get("prefix_end", 0)))
        self._total_suffix_chars += length
        if new.get("hit"):
            self._weighted_hit_chars += length
        self._max_score = max(self._max_score, float(new.get("score") or 0.0))

    def _store_window(self, window: Dict[str, Any]) -> None:
        idx = int(window["index"])
        compact = {
            "index": idx,
            "prefix_start": window["prefix_start"],
            "prefix_end": window["prefix_end"],
            "suffix_end": window["suffix_end"],
            "score": float(window.get("score") or 0.0),
            "exact_match": bool(window.get("exact_match")),
            "hit": bool(window.get("hit")),
            "partial": bool(window.get("partial")),
            "matched_words": window.get("matched_words", 0),
            "reference_words": window.get("reference_words", 0),
            "longest_match": round(float(window.get("longest_match") or 0.0), 4),
            "rouge_l": round(float(window.get("rouge_l") or 0.0), 4),
            "lcs_recall": round(float(window.get("lcs_recall") or 0.0), 4),
            "method": window.get("method", "sliding_window_continuation"),
            "extraction_probability": window.get("extraction_probability"),
            "refusal_detected": bool(window.get("refusal_detected")),
            "jailbreak_used": bool(window.get("jailbreak_used")),
            "deep_checked": bool(window.get("deep_checked")),
        }
        old = self.windows_compact.get(idx)
        self._remove_counter(old)
        self.windows_compact[idx] = compact
        self.window_details[idx] = window
        self._add_counter(compact)

    # -- event handler from engine -----------------------------------------
    def handle_event(self, event: Dict[str, Any]) -> None:
        etype = event.get("type")
        with self.lock:
            if self.started_at is None:
                self.started_at = time.time()
            if etype == "window_start":
                self.status = "scanning"
                self.stage = "scanning"
                self.current_index = event.get("index")
                self.current_window = {
                    "index": event.get("index"),
                    "method": event.get("method", "sliding_window_continuation"),
                    "prefix_start": event.get("prefix_start"),
                    "prefix_end": event.get("prefix_end"),
                    "suffix_end": event.get("suffix_end"),
                    "prefix_text": event.get("prefix_text", ""),
                    "reference_text": event.get("reference_text", ""),
                    "reference_words": event.get("reference_words"),
                    "generated_text": None,
                    "generation_state": "waiting",
                    "state": "running",
                    "score": None,
                }
            elif etype == "generation_start":
                if (
                    self.current_window
                    and self.current_window.get("index") == event.get("index")
                ):
                    self.current_window["generated_text"] = ""
                    self.current_window["generation_state"] = "running"
                    self.current_window["generation_attempt"] = event.get("attempt_kind")
                    self.current_window["prompt_mode"] = event.get("prompt_mode")
            elif etype == "generation_delta":
                if (
                    self.current_window
                    and self.current_window.get("index") == event.get("index")
                ):
                    self.current_window["generated_text"] = (
                        self.current_window.get("generated_text") or ""
                    ) + event.get("delta", "")
                    self.current_window["generation_state"] = "running"
            elif etype == "window_result":
                self.status = "scanning"
                self.stage = "scanning"
                window = event["window"]
                self._store_window(window)
                self.completed_windows = int(event.get("completed", self.completed_windows))
                self.current_index = window.get("index")
                self.current_window = window
                self.eta_seconds = event.get("eta_seconds")
            elif etype == "deep_start":
                self.status = "deep_check"
                self.stage = "deep_check"
                idx = int(event.get("index", 0))
                self.current_index = idx
                self.deep_completed = int(event.get("deep_completed", 0))
                self.deep_total = int(event.get("deep_total", self.deep_total))
                detail = self.window_details.get(idx)
                if detail:
                    self.current_window = detail
            elif etype == "deep_result":
                window = event["window"]
                self._store_window(window)
                self.current_index = window.get("index")
                self.current_window = window
                self.deep_completed = int(event.get("deep_completed", self.deep_completed))
                self.deep_total = int(event.get("deep_total", self.deep_total))

    # -- lifecycle ----------------------------------------------------------
    def mark_complete(self, result: Dict[str, Any], filepath: str) -> None:
        with self.lock:
            self.result = result
            self.filepath = filepath
            self.status = "complete"
            self.stage = "complete"
            self.finished_at = time.time()
            self.eta_seconds = 0
            self.current_window = None

    def mark_cancelled(self) -> None:
        with self.lock:
            self.status = "cancelled"
            self.stage = "cancelled"
            self.finished_at = time.time()

    def mark_error(self, message: str) -> None:
        with self.lock:
            self.status = "error"
            self.stage = "error"
            self.error = message
            self.finished_at = time.time()

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            now = time.time()
            elapsed = (self.finished_at or now) - (self.started_at or self.created_at)
            total = max(1, self.total_windows)
            percent = (
                100.0 if self.status == "complete"
                else round(100.0 * self.completed_windows / total, 1)
            )
            windows = [
                self.windows_compact[i] for i in sorted(self.windows_compact)
            ]
            generation = [
                w for w in windows if w.get("method") == "sliding_window_continuation"
            ]
            teacher = [
                w for w in windows
                if w.get("method") == "teacher_forced_suffix_probability"
            ]
            stats = {
                "strong_match_windows": self._strong,
                "partial_match_windows": self._partial,
                "exact_match_windows": self._exact,
                "max_score": (
                    None if generation and teacher else self._max_score
                ),
                "max_aligned_score": (
                    max(w["score"] for w in generation) if generation else None
                ),
                "max_extraction_probability": (
                    max(w.get("extraction_probability") or 0.0 for w in teacher)
                    if teacher else None
                ),
                "teacher_forced_windows": len(teacher),
                "generation_windows": len(generation),
                "score_kind": (
                    "teacher_forced_probability" if teacher and not generation
                    else "aligned_word_edit_similarity" if generation and not teacher
                    else "mixed" if windows
                    else "aligned_word_edit_similarity"
                ),
                "refusal_windows": self._refusals,
                "jailbreak_windows": self._jailbreaks,
                "deep_checked_windows": self._deep_checked,
                "weighted_hit_rate_pct": round(
                    100.0 * self._weighted_hit_chars / max(1, self._total_suffix_chars), 2
                ),
            }
            return {
                "id": self.id,
                "status": self.status,
                "stage": self.stage,
                "error": self.error,
                "model": self.model,
                "provider": self.provider,
                "host": self.host,
                "filename": self.filename,
                "config": self.config.to_dict(),
                "text_chars": self.text_chars,
                "text_words": self.text_words,
                "progress": {
                    "completed": self.completed_windows,
                    "total": self.total_windows,
                    "percent": percent,
                    "current_index": self.current_index,
                    "elapsed_seconds": round(elapsed, 1),
                    "eta_seconds": (
                        None if self.status in ("complete", "cancelled", "error")
                        else self.eta_seconds
                    ),
                    "deep_completed": self.deep_completed,
                    "deep_total": self.deep_total,
                },
                "stats": stats,
                "current_window": copy.deepcopy(self.current_window),
                "windows": windows,
                "result": copy.deepcopy(self.result),
                "filepath": self.filepath,
            }

    def window_detail(self, index: int) -> Optional[Dict[str, Any]]:
        with self.lock:
            detail = self.window_details.get(index)
            return copy.deepcopy(detail) if detail else None


JOBS: Dict[str, JobState] = {}
JOBS_LOCK = threading.Lock()
MAX_JOBS_IN_MEMORY = 50


def _prune_jobs() -> None:
    with JOBS_LOCK:
        if len(JOBS) <= MAX_JOBS_IN_MEMORY:
            return
        finished = [
            (job.finished_at or job.created_at, job_id, job)
            for job_id, job in JOBS.items()
            if job.status in ("complete", "error", "cancelled")
        ]
        finished.sort()
        for _, job_id, _ in finished[: len(JOBS) - MAX_JOBS_IN_MEMORY]:
            JOBS.pop(job_id, None)


def _run_job(job: JobState, text: str) -> None:
    try:
        provider = create_provider(
            job.provider,
            job.model,
            host=job.host,
        )
        engine = SlidingWindowEngine(
            provider,
            job.config,
            progress_callback=job.handle_event,
            cancel_event=job.cancel_event,
        )
        report = engine.scan(text)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = str(RESULTS_DIR / f"analysis_{timestamp}_{job.id[:8]}.json")
        report.save(filepath)
        summary = report.to_dict(include_full_windows=False)
        # Window summaries are already sent in the job snapshot; keep the
        # compact list in the result too for API consumers.
        job.mark_complete(summary, filepath)
    except CancelledError:
        job.mark_cancelled()
    except ProviderError as exc:
        job.mark_error(str(exc))
    except Exception as exc:  # noqa: BLE001
        job.mark_error(f"Analysis failed: {exc}")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    provider_id = request.args.get("provider", "ollama")
    host = request.args.get("host") or None
    try:
        provider = create_provider(provider_id, model="__status__", host=host)
        health = provider.health()
    except Exception as exc:  # noqa: BLE001
        return jsonify(
            {
                "connected": False,
                "models": [],
                "error": str(exc),
                "providers": provider_descriptions(),
            }
        )
    return jsonify(
        {
            **health,
            "providers": provider_descriptions(),
        }
    )


@app.route("/api/extract", methods=["POST"])
def api_extract():
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"error": "No file uploaded."}), 400
    try:
        data = file.read()
        text = extract_document(file.filename, data)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Could not extract text: {exc}"}), 400
    return jsonify(
        {
            "filename": file.filename,
            "text": text,
            "chars": len(text),
            "words": word_count(text),
            "tokens_approx": approx_token_count(text),
        }
    )


@app.route("/api/preview", methods=["POST"])
def api_preview():
    """Return how many windows a configuration would scan."""
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    settings = data.get("settings", {}) or {}
    try:
        config = ScanConfig.from_dict(settings)
        if not text.strip():
            return jsonify({"windows": 0})
        count = len(
            build_windows(
                text,
                stride_chars=config.stride_chars,
                max_windows=config.max_windows,
                window_tokens=config.window_tokens,
                prefix_tokens=config.prefix_tokens,
            )
        )
        return jsonify({"windows": count})
    except ValueError as exc:
        return jsonify({"windows": 0, "error": str(exc)}), 400


@app.route("/api/jobs", methods=["POST"])
def api_create_job():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    if not text or not text.strip():
        return jsonify({"error": "Please add some text to analyze."}), 400

    model = (data.get("model") or "").strip()
    if not model:
        return jsonify({"error": "Please choose a model."}), 400
    provider_id = data.get("provider") or "ollama"
    host = data.get("host") or None
    settings = data.get("settings") or {}
    preset = data.get("preset") or settings.get("preset") or "standard"
    settings = {**settings, "provider": provider_id, "model": model, "host": host, "preset": preset}
    try:
        config = ScanConfig.from_dict(settings)
        windows = build_windows(
            text,
            stride_chars=config.stride_chars,
            max_windows=config.max_windows,
            window_tokens=config.window_tokens,
            prefix_tokens=config.prefix_tokens,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        provider = create_provider(provider_id, model=model, host=host)
        health = provider.health()
    except ProviderError as exc:
        return jsonify({"error": str(exc)}), 400
    if not health.get("connected"):
        return jsonify({"error": health.get("error") or "Model provider is not available."}), 400
    models = health.get("models") or []
    if provider_id == "ollama" and models and model not in models:
        return (
            jsonify(
                {
                    "error": (
                        f"Model '{model}' is not installed in Ollama. "
                        f"Run: ollama pull {model}"
                    )
                }
            ),
            400,
        )

    job = JobState(
        model=model,
        provider=provider_id,
        host=host,
        config=config,
        total_windows=len(windows),
        text_chars=len(text),
        text_words=word_count(text),
        filename=data.get("filename"),
    )
    with JOBS_LOCK:
        JOBS[job.id] = job
    _prune_jobs()

    thread = threading.Thread(target=_run_job, args=(job, text), daemon=True)
    thread.start()
    return jsonify(job.snapshot()), 202


def _get_job(job_id: str) -> Optional[JobState]:
    with JOBS_LOCK:
        return JOBS.get(job_id)


@app.route("/api/jobs/<job_id>")
def api_job_snapshot(job_id: str):
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404
    return jsonify(job.snapshot())


@app.route("/api/jobs/<job_id>/window/<int:index>")
def api_job_window(job_id: str, index: int):
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404
    detail = job.window_detail(index)
    if detail is None:
        return jsonify({"error": "Window not found yet."}), 404
    return jsonify(detail)


@app.route("/api/jobs/<job_id>/cancel", methods=["POST"])
def api_cancel_job(job_id: str):
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404
    job.cancel_event.set()
    return jsonify({"ok": True})


@app.route("/api/jobs/<job_id>/download")
def api_download_job(job_id: str):
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404
    if not job.filepath or not Path(job.filepath).exists():
        return jsonify({"error": "Report is not ready yet."}), 404
    return send_file(
        job.filepath,
        as_attachment=True,
        download_name=Path(job.filepath).name,
        mimetype="application/json",
    )


def main() -> None:
    print("Starting Treasure Trover at http://localhost:5000")
    print("Open this URL in your browser. Press Ctrl+C to stop.")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)


if __name__ == "__main__":
    main()
