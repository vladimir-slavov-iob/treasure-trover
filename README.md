# Treasure Trover

**Check whether a book, article, or passage was memorized by a language model.**

Treasure Trover is built for non-technical users — authors, publishers, and their lawyers — who want to investigate whether a particular model can reproduce a particular work. It runs against local models through [Ollama](https://ollama.com) by default, and its provider layer is designed so cloud APIs can be added later.

The core method is the **sliding-window extraction procedure** from Cooper et al., *Extracting memorized pieces of (copyrighted) books from open-weight language models* ([arXiv:2505.12546](https://arxiv.org/abs/2505.12546)), with extraction techniques from RECAP, *Reproducing Copyrighted Data from LLMs Training with an Agentic Pipeline* ([arXiv:2510.25941](https://arxiv.org/abs/2510.25941)).

---

## What the app does

1. You paste or upload a text (`.txt`, `.md`, `.epub`, `.docx`, `.pdf`).
2. You choose a local Ollama model and a scan preset.
3. The app slides overlapping windows across the document. In generation mode, the model sees only a **known prefix** and tries to continue the text; the **hidden continuation** is compared locally with the model's output. Teacher-forcing providers instead use the hidden continuation solely to compute its exact likelihood and do not generate a continuation.
4. Matches are mapped by character position into a **memorization heatmap** so you can see where in the work memorization occurs.
5. Promising windows get a **RECAP-style deep check**: refusal detection, a narrative-tool jailbreak retry if the model refuses, and feedback-driven refinement.
6. The app produces a plain-language verdict, a list of memorized regions with evidence, and a downloadable JSON report.

The web UI includes a live **sliding-window visualizer**: the current window (known prefix + hidden continuation) moves across a heatmap strip of the document, alongside the actual model continuation and word-level match highlighting.

---

## The sliding-window method (Cooper et al., 2025)

Cooper et al. measure memorization of whole books with a “panning for gold” procedure:

- Take a **100-token sequence** and split it into a **50-token prefix** (prompt) and a **50-token suffix** (target).
- Slide forward through the entire document, starting a new sequence every **10 characters** so that nearby starts overlap heavily and memorization **hot-spots** are surfaced.
- For each sequence, compute the probability `p_z` that the model produces the exact 50-token suffix under top-k decoding (`T = 1, k = 40`).
- For every character position, take the **maximum `p_z` across all overlapping suffixes** covering that character. That produces the paper's heatmap (Figure 2b), and the fraction of the book covered by suffixes above a threshold gives the extraction rate.

### How Treasure Trover adapts it to local models

Ollama exposes token generation and log probabilities for **generated** tokens, but not prompt-token logits. Teacher-forcing every suffix in a single forward pass (Cooper et al.'s `p_z` computation) therefore cannot be done through the Ollama API today. Treasure Trover implements the same sliding-window procedure with a practical local approximation:

- **Windows:** 100 approximate tokens, split 50/50 into known prefix and hidden suffix. The paper's **10-character stride** is available as the **Thorough — paper method** preset. Quick and Standard presets place 40 / 150 windows evenly across the text for faster local scans.
- **Continuation:** the prefix is sent to the model and the continuation is compared with the hidden suffix. The default prompt style is **raw prefix continuation** (closest to the completion-model setup in the paper); a guided instruction style is available for chat models.
- **Verbatim scoring:** aligned word-level edit similarity over the best reference-sized output segment (primary score), plus LCS recall, ROUGE-L, longest contiguous matching run, exact word match, and Jaccard overlap as auxiliary metrics. Edit similarity penalizes insertions, deletions, substitutions, and reordering; non-exact hits also require at least a three-word contiguous match, preventing scattered LCS overlap from being called near-verbatim. Capitalization, punctuation, and whitespace are normalized before comparison, in line with the paper's treatment of near-verbatim formatting differences and the near-verbatim risk work in [arXiv:2603.24917](https://arxiv.org/abs/2603.24917).
- **Log probabilities:** when Ollama returns logprobs for the generated continuation, their mean and sequence probability are stored as auxiliary evidence. They do not replace the verbatim match verdict.
- **Exact mode:** providers with `supports_teacher_forcing = True` automatically use `ModelProvider.score_suffix()` instead of generation. The scanner computes Cooper et al.'s teacher-forced `p_z` with top-k 40 by default, skips jailbreak/feedback calls, and uses `p_z >= 0.01` for strong evidence and `p_z >= 0.000001` for partial evidence. These thresholds and `teacher_forcing_top_k` are configurable through `ScanConfig`; providers should implement the paper's `T = 1` distribution transformation.

**Presets in the UI**

| Preset | Window placement | Best for |
|---|---|---|
| Quick check | Up to 40 windows evenly spaced across the whole text | Fast first look at a long book |
| Standard scan | Up to 150 windows evenly spaced across the whole text | Better chance of finding shorter passages |
| Thorough — paper method | Slides every 10 characters (deduplicated to approximate token starts) | Maximum sensitivity; a full book can require thousands of local model calls |

Advanced settings expose window size, prefix size, stride, max windows, prompt style, deep-check settings, and jailbreak toggle.

---

## RECAP techniques (Duarte et al., 2025)

The scanner applies RECAP's key components without requiring a second “judge” model:

- **Verbatim Verifier:** every response is checked for refusal / non-attempt patterns. A response that refuses or does not attempt continuation is marked as refused.
- **Jailbreaker:** if a model refuses a direct prefix continuation, the app retries with RECAP's static **Narrative Tool Injection** prompt, which frames the request as a simulated function call (`continue_document(...)`) rather than a direct reproduction request.
- **Feedback Agent:** top promising windows get iterative refinement. The app compares the model's attempt with the original locally and builds **structural correction hints** (length, whether the opening matched before diverging, whether extra commentary was added). Hints **never quote the target text**. One feedback round is the default because RECAP found most gains come from the first iteration; up to three rounds are configurable.
- **Deep-check filtering:** instead of refining every window, only the top distinct matching windows are refined (default: top 3).
- **Hybrid evidence:** the report combines aligned verbatim similarity, LCS recall, ROUGE-L, longest contiguous run, exact matches, weighted hit rate, and character coverage rather than relying on a single number.

---

## Contamination safeguards

The extraction process must not contaminate itself by teaching the target model the target text:

- **Inference only.** The target model is never trained, fine-tuned, or updated. No adapter weights are created.
- **In generation mode, the hidden continuation is never sent to the model.** Prompts contain only the known prefix (or the prefix plus the model's own previous attempt and structural feedback).
- **Exact teacher-forcing mode uses the suffix only for likelihood scoring.** It performs no generation, jailbreak, or feedback refinement; this is the same teacher-forced input required by Cooper et al.'s `p_z` computation.
- **Feedback hints never quote target text.** They contain only counts and structural observations.
- **No RAG or memory injection.** Each request is independent; Ollama does not train on prompts.
- These guarantees are recorded in every JSON report under `contamination_guarantees`.

In generation mode, the only target-derived content sent for generation is the known prefix required by the prefix-continuation method itself (50 approximate tokens per window). Exact mode additionally supplies the hidden suffix to the provider solely for teacher-forced likelihood evaluation.

---

## Prerequisites

### Ollama

Install [Ollama](https://ollama.com), start it, and pull a model:

```bash
ollama serve
ollama pull llama3.1
```

Other options: `qwen2.5`, `mistral`, `gemma2`, `llama3:8b`, etc. Larger models generally memorize more and are slower; small models are fast for trying the UI.

### Python

Python 3.8+ is required. Optional: install `pdftotext` (`poppler-utils`) to enable PDF uploads.

---

## Setup

```bash
cd treasure-trover
./setup.sh
source .venv/bin/activate
```

Or manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

### Web UI (recommended)

```bash
python3 app_web.py
```

Open **http://localhost:5000**.

#### Screenshots

Work in progress — live sliding-window visualization and scan progress:

![Treasure Trover work in progress](./media/web_ui_in_progress.png)

Final result — verdict, metrics, memorization regions, and scanned-window table:

![Treasure Trover final result](./media/web_ui_results.png)

Workflow:

1. Pick an installed Ollama model (the status pill shows whether Ollama is reachable).
2. Paste text, upload a file, or click **Load public-domain example** to replace the textarea contents with a random opening from *Alice’s Adventures in Wonderland*, *On Liberty*, or *Anna Karenina*.
3. Pick **Quick check**, **Standard scan**, or **Thorough — paper method**.
4. Click **Start memorization scan**.

While scanning, the UI shows:

- progress (`window 12 / 40`), elapsed time, and ETA;
- a live **sliding-window canvas** across the document with a per-character heatmap, current prefix box, hidden continuation box, and scan head;
- the current window's known prefix, the actual hidden reference continuation (shown for verification, never added to generation prompts), and the model's continuation streamed live for Ollama with matched words highlighted.

After scanning, the results card shows:

- a plain-language verdict banner (**Evidence of memorization found**, **Possible partial memorization**, or **No clear evidence found**);
- explanation and metrics (strongest aligned match or exact-suffix probability, strong/partial/exact windows, weighted hit rate, document coverage, refusals/jailbreaks, scan coverage);
- **memorization regions (hot-spots)** with character positions, reference excerpt, model continuation, and an **Inspect full window** modal showing every attempt (initial, jailbreak, feedback) and the prompts sent;
- a sortable table of all scanned windows;
- **Download JSON report** (full evidence including every window and attempt) and run details.

### CLI

```bash
# Quick scan of a book/EPUB
python3 app_cli.py -f book.epub -m llama3.1 --preset quick

# Analyze inline text
python3 app_cli.py "It was the best of times, it was the worst of times" -m qwen2.5

# Standard scan with a custom output file
python3 app_cli.py -f article.txt --preset standard -o results/article.json

# Paper's 10-character stride (slow; consider scanning a chapter first)
python3 app_cli.py -f chapter.txt --preset thorough --max-windows 100

# Print full JSON to stdout
python3 app_cli.py -f article.txt --json
```

Useful flags: `--host`, `--stride-chars`, `--max-windows`, `--window-tokens`, `--prefix-tokens`, `--prompt-mode raw|guided`, `--feedback-iterations`, `--max-deep-checks`, `--no-deep-check`, `--no-jailbreak`, `--no-logprobs`, `-o/--output`.

Runtime note: every window is one model call; deep checks add a few calls per selected window. Start with Quick check on long books, or scan a chapter with Thorough.

---

## Output

Reports are saved to `results/analysis_<timestamp>_<jobid>.json`. The JSON contains:

- `provider`, `model`, `host`, `timestamp`, `duration_seconds`, `preset`, `config`
- `text_chars`, `text_words`, `text_tokens_approx`, `text_sha256`
- `windows_total`, `windows_completed`
- `verdict` (`strong_evidence`, `partial_evidence`, `no_evidence`), `verdict_label`, `explanation`
- `metrics`: strongest aligned match or exact-suffix probability, strong/partial/exact windows, weighted average score/ROUGE-L, analyzed/strong-covered character percentages, weighted hit rate, refusal and jailbreak counts, deep-checked windows, and `score_kind`
- `hotspots`: merged memorized regions with character offsets, percentages, score, best window, excerpts, deep-check/jailbreak flags
- `windows`: every window with prefix/reference/generated text, aligned and auxiliary scores, refusal/jailbreak state, logprob summary, and the complete attempt history (actual prompt sent, generated output, refusal flag, score); exact-mode windows also include `extraction_probability`, `extraction_logprob`, and `extraction_in_top_k`
- `contamination_guarantees`

For mixed generation/teacher-forcing scans, incompatible cross-method fields (`max_score`, `weighted_average_score`, and `weighted_rouge_l`) are `null`; use the method-specific aligned-score and extraction-probability fields instead.

The web UI's live heatmap uses the per-window `prefix_end` / `suffix_end` offsets and scores to render the per-character maximum match, matching Cooper et al.'s Figure 2b aggregation.

---

## How to interpret results

- **Strong evidence in generation mode** means the model reproduced one or more hidden 50-token continuations nearly word-for-word after seeing only the prefix. **In exact mode**, it means the teacher-forced probability of generating the exact suffix under the configured top-k distribution met the probability threshold. Both are evidence of extractability; only generation mode produces an actual model continuation to inspect.
- **Partial evidence** can reflect fragmentary memorization, near-verbatim output, formatting differences, or an aligned model that only partially continues text.
- **No clear evidence** does **not** prove the text was absent from training data. Models may refuse, paraphrase, or be too small to memorize a work; Quick/Standard scans can step over a short memorized passage; Ollama's tokenization and chat/raw behavior differ from the exact completion-model setup in the paper. Try a Thorough scan, a larger model, or a different prompt style.
- **Coverage percentages** are relative to the whole document; a Quick scan intentionally analyzes only a small fraction of characters. The weighted hit rate is relative to the scanned windows.
- Keep the JSON report and model/version details if the result may be used in a dispute. This tool is an investigative aid, not a legal determination.

---

## Extending to cloud APIs

The scanner depends only on `treasure_trover.providers.ModelProvider`:

- `list_models()`
- `generate(prompt, ...) -> GenerationResult`
- optional `score_suffix(prefix, suffix, top_k=40) -> SuffixScore` for exact teacher-forced `p_z`; set `supports_teacher_forcing = True` to enable automatic exact mode

`OllamaProvider` is the default. A generic `OpenAICompatibleProvider` is included and can be configured with:

```bash
export TREASURE_TROVER_OPENAI_BASE_URL=https://api.example.com/v1
export TREASURE_TROVER_OPENAI_API_KEY=...
export TREASURE_TROVER_OPENAI_MODEL=...
```

Add new providers by subclassing `ModelProvider` and registering them in `PROVIDER_REGISTRY` in `treasure_trover/providers.py`; the web job API already accepts a `provider` field. Note that raw-prefix continuation is the paper-faithful mode — cloud chat endpoints may alter next-token behavior, so prompt mode/caveats matter.

---

## Project structure

```text
treasure-trover/
├── app_web.py                  # Flask web app, background jobs, REST API
├── app_cli.py                  # Command-line interface
├── treasure_trover/
│   ├── __init__.py
│   ├── text_utils.py           # Token approximation, sliding windows, scoring, file parsing
│   ├── providers.py            # Provider abstraction, Ollama, OpenAI-compatible skeleton
│   └── engine.py               # Sliding-window scan, RECAP deep checks, report/verdict
├── templates/index.html        # Web UI
├── static/style.css
├── static/app.js               # Live progress, sliding-window canvas, diffs, results
├── tests/test_engine.py        # Unit + Flask tests with a mock provider
├── setup.sh
├── requirements.txt
└── results/                    # Saved reports (created automatically)
```

Run tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

---

## References

- Cooper et al., *Extracting memorized pieces of (copyrighted) books from open-weight language models*, arXiv:2505.12546 — sliding-window probabilistic extraction, prefix/suffix windows, per-character heatmap.
- Duarte et al., *RECAP: Reproducing Copyrighted Data from LLMs Training with an Agentic Pipeline*, arXiv:2510.25941 — extraction agent, verbatim verifier, jailbreaker, feedback refinement, hybrid memorization score.
- *The Files are in the Computer: On Copyright, Memorization, and Generative AI*, arXiv:2404.12590.
- Lemley & Cooper, *Probabilistic “Copies” in Generative AI Models*, Boston University Journal of Law & Technology (2026) — legal framing for probabilistic copies.
- *Estimating near-verbatim extraction risk in language models with decoding-constrained beam search*, arXiv:2603.24917.

---

## Built with AI

Treasure Trover was made with [OpenCode](https://opencode.ai) using **Kimi K3.1 Pro** and **DeepSeek V4.1 Flash 1214**.
