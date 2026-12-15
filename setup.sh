#!/bin/bash

# Setup script for Treasure Trover

set -e

echo "Setting up Treasure Trover..."
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is required but not installed."
    echo "Please install Python 3.8 or later."
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Found Python $PYTHON_VERSION"

# Create virtual environment
VENV_DIR="$(dirname "$0")/.venv"
echo ""
echo "Creating virtual environment in $VENV_DIR..."
if [ -d "$VENV_DIR" ]; then
    echo "Virtual environment already exists."
else
    python3 -m venv "$VENV_DIR"
    echo "Virtual environment created."
fi

# Activate venv
source "$VENV_DIR/bin/activate"

# Install Python dependencies
echo ""
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Optional PDF support
if ! command -v pdftotext &> /dev/null; then
    echo ""
    echo "Optional: install poppler-utils to enable PDF uploads (e.g. sudo apt install poppler-utils)."
fi

# Check if Ollama is installed
echo ""
echo "Checking for Ollama..."
if command -v ollama &> /dev/null; then
    echo "Ollama is installed!"

    # Check if Ollama is running
    if curl -s http://localhost:11434/api/tags &> /dev/null; then
        echo "Ollama is running."

        echo ""
        echo "Available models:"
        ollama list

        if ollama list | grep -q "llama3"; then
            echo ""
            echo "Model 'llama3' family is available."
        else
            echo ""
            echo "No 'llama3' model found. Pull one before scanning:"
            echo "  ollama pull llama3.1"
        fi
    else
        echo ""
        echo "Ollama is not running."
        echo "Please start Ollama by running: ollama serve"
    fi
else
    echo ""
    echo "Ollama is not installed."
    echo ""
    echo "To install Ollama:"
    echo "  Linux/Mac: curl -fsSL https://ollama.com/install.sh | sh"
    echo "  Windows: Download from https://ollama.com/download"
    echo ""
    echo "After installing Ollama:"
    echo "  1. Start Ollama: ollama serve"
    echo "  2. Pull a model: ollama pull llama3.1"
fi

echo ""
echo "Setup complete!"
echo ""
echo "To run the application:"
echo "  source .venv/bin/activate"
echo "  python3 app_web.py         # Browser UI: http://localhost:5000"
echo "  python3 app_cli.py --help  # Command-line interface"
echo "  python3 -m unittest discover -s tests -v  # Tests"
