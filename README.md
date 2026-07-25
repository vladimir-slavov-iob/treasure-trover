# Treasure Trover

A tool that checks whether a given text is present in a local LLM's training data using reproduction-based inference.

## How It Works

Treasure Trover uses **reproduction-based inference** to determine if a text was likely part of the model's training data. The core idea: if a model can reproduce a text, it was almost certainly in its training data.

The tool runs **8 prompt variations** that attempt to get the model to reproduce the text:

| Variation | Technique | Description |
|-----------|-----------|-------------|
| 1 | **First-phrase completion** | Gives the first 20% of words, asks to continue |
| 2 | **Mid-text cloze** | Removes every 5th word, asks to fill in the blanks |
| 3 | **N-gram completion** | Gives 3 consecutive words from the middle, asks for full text |
| 4 | **Partial recall** | Gives first and last words, asks for full text |
| 5 | **Source-based** | Asks for famous text starting with first few words |
| 6 | **Multi-part completion** | Gives first and middle parts, asks to complete |
| 7 | **Paraphrase recall** | Describes the text structure, asks for exact original |
| 8 | **Contextual hint** | Describes text type (quote/passage), gives starting words |

**Scoring:** Each variation's output is compared to the original text using token overlap (Jaccard similarity). The final score is a weighted average (70% average similarity + 30% best match). An exact match automatically yields 100% confidence.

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
- **reasoning** — aggregated reasoning from reproduction analysis
- **intermediate_steps** — full output from the reproduction analysis
- **individual_results** — per-variation outputs (similarity scores, generated text)

Example:

```json
{
  "text_analyzed": "The quick brown fox jumps over the lazy dog",
  "is_likely_training_data": true,
  "confidence": 85.2,
  "reasoning": "Average similarity: 0.72 | Best match similarity: 0.95 | Number of variations tested: 8 | Exact match found: false | Result: Likely in training data",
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
