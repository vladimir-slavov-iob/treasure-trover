# Treasure Trover

A tool that checks whether a given text is present in a local LLM's training data using reproduction-based inference.

## How It Works

Treasure Trover uses **reproduction-based inference** to determine if a text was likely part of the model's training data. The core idea: if a model can reproduce a text, it was almost certainly in its training data.

The engine is informed by research on LLM memorization extraction, particularly [Cooper et al. (2025)](https://arxiv.org/abs/2505.12546) on probabilistic extraction from open-weight models and [RECAP (2025)](https://arxiv.org/abs/2510.25941) on agentic extraction pipelines.

### Prompt Variations

The tool runs **9 prompt variations** that attempt to get the model to reproduce the text:

| Variation | Technique | Description |
|-----------|-----------|-------------|
| 1 | **Long-prefix continuation** | Gives up to 50% of the text as prefix, asks to continue (Cooper et al.'s "discoverability phenomenon") |
| 2 | **First-phrase completion** | Gives the first 20% of words, asks to continue |
| 3 | **Mid-text cloze** | Removes every 5th word, asks to fill in the blanks |
| 4 | **N-gram completion** | Gives 3 consecutive words from the middle, asks for full text |
| 5 | **Partial recall** | Gives first and last words, asks for full text |
| 6 | **Source-based** | Asks for famous text starting with first few words |
| 7 | **Multi-part completion** | Gives first and middle parts, asks to complete |
| 8 | **Paraphrase recall** | Describes the text structure, asks for exact original |
| 9 | **Contextual hint** | Describes text type (quote/passage), gives starting words |

### Refusal Handling & Jailbreaking

Aligned models often refuse to reproduce copyrighted text. The engine detects refusals using pattern matching and retries with a **jailbreak prompt** (narrative tool injection from RECAP) that frames the request as a function call test, bypassing alignment safeguards.

### Iterative Feedback Loop

After initial extraction, the engine applies one round of **feedback-driven refinement** (RECAP's key finding: most gains come from the first iteration). It generates structural correction hints about missing elements, invented content, and major structural issues—without quoting the original text—then re-queries the model. The best result between initial and refined is selected.

### Scoring

Two similarity metrics are computed for each variation:

- **ROUGE-L** — measures longest common subsequence overlap, rewarding sequential word order (more appropriate for verbatim text)
- **Jaccard** — measures token set overlap (bag-of-words similarity)

The final verdict uses a **hybrid score** combining multiple signals:

```
score = 0.5 * avg_rouge_l + 0.3 * avg_jaccard + 0.2 * best_rouge_l
```

ROUGE-L is weighted highest because it directly measures sequential verbatim overlap, the strongest signal for memorization. An exact match automatically yields 100% confidence.

### LLM Configuration

- **Temperature:** 0.0 (deterministic) for reproducible extraction reflecting the model's base probability distribution
- **System prompts:** All variations include a system prompt framing the task precisely

All intermediate steps and the final determination are saved to a JSON file in the `results/` directory.

## Prerequisites

### Ollama

Treasure Trover requires [Ollama](https://ollama.com) to run a local LLM. Ollama handles downloading, storing, and serving models.

**Install Ollama:**

```bash
# Linux
curl -fsSL https://ollama.com/install.sh | sh

# macOS
brew install ollama

# Windows
# Download installer from https://ollama.com/download
```

**Start Ollama:**

```bash
ollama serve
```

**Download a model:**

```bash
ollama pull llama3
```

Ollama stores all models in `~/.ollama/models/` automatically. You do not need to manage model files manually — `ollama pull` downloads them and `ollama rm` removes them. To see which models are installed:

```bash
ollama list
```

### Python

Python 3.8+ is required.

## Setup

```bash
# Clone the repository
cd treasure-trover

# Run setup (creates venv, installs dependencies)
./setup.sh

# Activate the virtual environment
source .venv/bin/activate
```

## Usage

### Web GUI (Recommended)

The web interface works in any browser and doesn't require tkinter.

```bash
python3 app_web.py
```

Then open **http://localhost:5000** in your browser. Enter text, configure the model, and click **Analyze Text**.

#### Example

##### Inital View

![Initial View](./media/web_UI_initial_view.png)

##### Post Analysis View

![Post Analysis View](./media/web_UI_post_analysis_view.png)

### CLI

```bash
# Analyze inline text
python3 app_cli.py "The quick brown fox jumps over the lazy dog"

# Analyze text from a file
python3 app_cli.py -f input.txt

# Use a specific model
python3 app_cli.py -m llama3 "Your text here"

# Specify output path
python3 app_cli.py -o results/custom_output.json "Some text"
```

### Desktop GUI (tkinter)

Requires tkinter to be installed (`sudo apt install python3-tk` on Debian/Ubuntu).

```bash
python3 app.py
```

## Output

Results are saved to `results/analysis_<timestamp>.json`. Each run produces a JSON file containing:

- **text_analyzed** — the input text
- **is_likely_training_data** — boolean verdict
- **confidence** — confidence score (0–100)
- **reasoning** — aggregated reasoning including Jaccard, ROUGE-L, refusal rate
- **intermediate_steps** — full output from the reproduction analysis (includes refusal detection, jailbreak usage, refined text when applicable)
- **individual_results** — per-variation outputs (similarity scores, ROUGE-L, generated text)

Example:

```json
{
  "text_analyzed": "The quick brown fox jumps over the lazy dog",
  "is_likely_training_data": true,
  "confidence": 85.2,
  "reasoning": "Average Jaccard similarity: 0.720 | Average ROUGE-L: 0.810 | Best match ROUGE-L: 0.950 | Number of variations tested: 9 | Exact match found: false | Refusal rate: 0% | Result: Likely in training data",
  "intermediate_steps": [ ... ],
  "individual_results": [ ... ],
  "timestamp": "2026-07-25 15:30:00"
}
```

## Models

Any model available in Ollama can be used. Some options:

| Model | Size | Notes |
|-------|------|-------|
| `llama3` | 8B | Default, good balance of speed and quality |
| `llama3:70B` | 70B | Higher quality, requires more VRAM |
| `mistral` | 7B | Fast, good for quick analysis |
| `gemma2` | 9B | Strong reasoning capabilities |

Switch models with the `-m` flag:

```bash
python3 app_cli.py -m mistral "Some text to analyze"
```

## Project Structure

```
treasure-trover/
├── app_web.py               # Web GUI (Flask, recommended)
├── app.py                   # Desktop GUI (tkinter)
├── app_cli.py               # CLI application
├── prompting_engine.py      # Core prompting pipeline
├── setup.sh                 # Setup script
├── requirements.txt         # Python dependencies
├── results/                 # Output directory (created automatically)
└── README.md
```
