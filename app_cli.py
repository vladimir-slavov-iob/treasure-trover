"""Command-line interface for Treasure Trover."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from treasure_trover.engine import (
    CancelledError,
    ScanConfig,
    SlidingWindowEngine,
    _format_probability,
)
from treasure_trover.providers import ProviderError, create_provider
from treasure_trover.text_utils import (
    approx_token_count,
    build_windows,
    extract_document,
    word_count,
)

PRESETS = {
    "quick": {"max_windows": 40, "stride_chars": 250},
    "standard": {"max_windows": 150, "stride_chars": 250},
    "thorough": {"max_windows": None, "stride_chars": 10},
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Treasure Trover — check whether text was memorized by an LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 app_cli.py -f book.epub -m llama3.1 --preset quick
  python3 app_cli.py "It was the best of times, it was the worst of times" -m qwen2.5
  python3 app_cli.py -f chapter.txt --preset thorough -o results/chapter.json
""",
    )
    parser.add_argument("text", nargs="?", help="Text to analyze (or use -f)")
    parser.add_argument("-f", "--file", help="Read text from a file (.txt, .md, .epub, .docx, .pdf)")
    parser.add_argument("-m", "--model", default="llama3.1", help="Model name (default: llama3.1)")
    parser.add_argument("--host", default=None, help="Ollama host (default: http://localhost:11434)")
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="quick",
        help="Scan preset: quick, standard, or thorough (paper's 10-char stride)",
    )
    parser.add_argument("--stride-chars", type=int, default=None, help="Override sliding stride in characters")
    parser.add_argument("--max-windows", type=int, default=None, help="Override maximum number of windows")
    parser.add_argument("--window-tokens", type=int, default=100, help="Approximate tokens per window (default: 100)")
    parser.add_argument("--prefix-tokens", type=int, default=50, help="Approximate prefix tokens (default: 50)")
    parser.add_argument(
        "--prompt-mode",
        choices=("raw", "guided"),
        default="raw",
        help="raw = paper-faithful prefix continuation; guided = instruction prompt",
    )
    parser.add_argument("--feedback-iterations", type=int, default=1, help="RECAP feedback rounds per deep check")
    parser.add_argument("--max-deep-checks", type=int, default=3, help="Top matches to deep-check")
    parser.add_argument("--no-deep-check", action="store_true", help="Disable RECAP deep checks")
    parser.add_argument("--no-jailbreak", action="store_true", help="Disable refusal jailbreak retry")
    parser.add_argument("--no-logprobs", action="store_true", help="Do not request token log probabilities")
    parser.add_argument("-o", "--output", help="Output JSON path (default: results/analysis_<timestamp>.json)")
    parser.add_argument("--json", action="store_true", help="Print the full JSON report to stdout")
    return parser


def load_input(args) -> str:
    if args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"Error: File not found: {args.file}", file=sys.stderr)
            sys.exit(1)
        try:
            return extract_document(path.name, path.read_bytes())
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    if args.text:
        return args.text
    print("Reading text from stdin (Ctrl+D to finish):", file=sys.stderr)
    text = sys.stdin.read()
    if not text.strip():
        print("Error: No text provided.", file=sys.stderr)
        sys.exit(1)
    return text


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    text = load_input(args)

    preset = PRESETS[args.preset]
    max_windows = args.max_windows if args.max_windows is not None else preset["max_windows"]
    stride_chars = args.stride_chars if args.stride_chars is not None else preset["stride_chars"]

    config = ScanConfig(
        provider="ollama",
        model=args.model,
        host=args.host,
        preset=args.preset,
        window_tokens=args.window_tokens,
        prefix_tokens=args.prefix_tokens,
        stride_chars=stride_chars,
        max_windows=max_windows,
        prompt_mode=args.prompt_mode,
        use_logprobs=not args.no_logprobs,
        deep_check=not args.no_deep_check,
        max_deep_checks=args.max_deep_checks,
        feedback_iterations=args.feedback_iterations,
        jailbreak_on_refusal=not args.no_jailbreak,
    )

    try:
        windows = build_windows(
            text,
            stride_chars=config.stride_chars,
            max_windows=config.max_windows,
            window_tokens=config.window_tokens,
            prefix_tokens=config.prefix_tokens,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        provider = create_provider("ollama", args.model, host=args.host)
        health = provider.health()
    except ProviderError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    if not health.get("connected"):
        print(f"Error: {health.get('error')}", file=sys.stderr)
        sys.exit(1)
    models = health.get("models") or []
    if models and args.model not in models:
        print(f"Error: Model '{args.model}' is not installed in Ollama.", file=sys.stderr)
        print(f"Available models: {', '.join(models)}", file=sys.stderr)
        print(f"Install it with: ollama pull {args.model}", file=sys.stderr)
        sys.exit(1)

    print(f"Model:       {args.model}")
    print(f"Preset:      {args.preset} ({len(windows)} windows)")
    print(f"Text:        {len(text)} chars, {word_count(text)} words, ~{approx_token_count(text)} tokens")
    print(f"Deep check:  {'on' if config.deep_check else 'off'} (max {config.max_deep_checks} windows)")
    print("-" * 64)

    started = time.time()
    last_line_len = 0

    def on_progress(event):
        nonlocal last_line_len
        etype = event.get("type")
        if etype == "window_start":
            idx = int(event.get("index", 0))
            total = int(event.get("total", 0))
            msg = f"[{idx + 1}/{total}] scanning window at characters {event.get('prefix_start')}–{event.get('suffix_end')}…"
            sys.stdout.write("\r" + msg.ljust(last_line_len))
            sys.stdout.flush()
            last_line_len = len(msg)
        elif etype == "window_result":
            w = event["window"]
            msg = (
                f"[{event.get('completed')}/{event.get('total')}] window #{w['index'] + 1}: "
                f"match {w['score']:.0%} ({'EXACT' if w['exact_match'] else 'strong' if w['hit'] else 'partial' if w['partial'] else 'no match'})"
            )
            sys.stdout.write("\r" + msg.ljust(last_line_len))
            sys.stdout.flush()
            last_line_len = len(msg)
            if event.get("completed") == event.get("total"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                last_line_len = 0
        elif etype == "deep_start":
            msg = (
                f"RECAP deep check {int(event.get('deep_completed', 0)) + 1}/"
                f"{event.get('deep_total')}: window #{int(event.get('index', 0)) + 1}…"
            )
            sys.stdout.write("\r" + msg.ljust(last_line_len))
            sys.stdout.flush()
            last_line_len = len(msg)
        elif etype == "deep_result":
            if event.get("deep_completed") == event.get("deep_total"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                last_line_len = 0

    engine = SlidingWindowEngine(provider, config, progress_callback=on_progress)
    try:
        report = engine.scan(text)
    except CancelledError:
        print("\nScan cancelled.", file=sys.stderr)
        sys.exit(130)
    except ProviderError as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.output:
        filepath = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = str(Path("results") / f"analysis_{timestamp}.json")
    report.save(filepath)

    if args.json:
        print(json.dumps(report.to_dict(include_full_windows=True), indent=2, ensure_ascii=False))
        return

    elapsed = time.time() - started
    print()
    print("=" * 64)
    print(f"RESULT: {report.verdict_label}")
    print("=" * 64)
    print(report.explanation)
    print()
    m = report.metrics
    exact_mode = m.get("score_kind") == "teacher_forced_probability"
    mixed_mode = m.get("score_kind") == "mixed"
    if mixed_mode:
        print(f"Strongest aligned match: {m.get('max_aligned_score') or 0.0:.0%}")
        print(f"Highest suffix p_z:       {_format_probability(m.get('max_extraction_probability') or 0.0)}")
    elif exact_mode:
        print(f"Highest suffix p_z:       {_format_probability(m.get('max_score', 0))}")
    else:
        print(f"Strongest aligned match: {m.get('max_score', 0):.0%}")
    print(f"{'High-p_z windows:     ' if exact_mode else 'Strong windows:        '} {m.get('strong_match_windows', 0)} / {m.get('windows_scanned', 0)}")
    if not exact_mode:
        print(f"Exact matches:          {m.get('exact_match_windows', 0)}")
    print(f"{'Partial-p_z windows:  ' if exact_mode else 'Partial windows:       '} {m.get('partial_match_windows', 0)}")
    print(f"Weighted hit rate:      {m.get('weighted_hit_rate_pct', 0):.1f}%")
    print(f"Strong-matched chars:   {m.get('strong_covered_chars_pct', 0):.2f}% of document")
    print(f"Refusals / jailbreaks:  {m.get('refusal_windows', 0)} / {m.get('jailbreak_windows', 0)}")
    if report.hotspots:
        print()
        print("Top memorized regions:")
        for i, h in enumerate(report.hotspots[:10], 1):
            h_exact_mode = h.get("method") == "teacher_forced_suffix_probability"
            score_label = "exact-suffix probability" if h_exact_mode else "aligned match"
            formatted_score = _format_probability(h["score"]) if h_exact_mode else f"{h['score']:.0%}"
            print(
                f"  {i}. [{h['level']}] {formatted_score} {score_label} at chars "
                f"{h['start_char']}–{h['end_char']} ({h['start_pct']}%–{h['end_pct']}% of text), "
                f"window #{h['window_index'] + 1}"
            )
            print(f"     Reference: {h['reference_excerpt'][:140]!r}")
            if not h_exact_mode:
                print(f"     Model:     {h['generated_excerpt'][:140]!r}")
    print()
    print(f"Time elapsed: {elapsed:.1f}s")
    print(f"Report saved to: {filepath}")


if __name__ == "__main__":
    main()
