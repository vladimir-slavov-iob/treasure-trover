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

# Install system dependencies (tkinter)
echo ""
echo "Checking for system dependencies..."
if python3 -c "import tkinter" 2>/dev/null; then
    echo "tkinter is available."
    HAS_TKINTER=true
else
    echo "tkinter not found. Attempting to install..."
    HAS_TKINTER=false
    if command -v apt-get &> /dev/null; then
        sudo apt-get install -y python3-tk && HAS_TKINTER=true
    elif command -v yum &> /dev/null; then
        sudo yum install -y python3-tkinter && HAS_TKINTER=true
    elif command -v dnf &> /dev/null; then
        sudo dnf install -y python3-tkinter && HAS_TKINTER=true
    elif command -v pacman &> /dev/null; then
        sudo pacman -S tk && HAS_TKINTER=true
    fi
    
    if [ "$HAS_TKINTER" = false ]; then
        echo "Could not install tkinter. CLI version will be used."
    fi
fi

# Install Python dependencies
echo ""
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Check if Ollama is installed
echo ""
echo "Checking for Ollama..."
if command -v ollama &> /dev/null; then
    echo "Ollama is installed!"
    
    # Check if Ollama is running
    if curl -s http://localhost:11434/api/tags &> /dev/null; then
        echo "Ollama is running."
        
        # Check for available models
        echo ""
        echo "Available models:"
        ollama list
        
        # Check if llama3 is available
        if ollama list | grep -q "llama3"; then
            echo ""
            echo "Model 'llama3' is ready!"
        else
            echo ""
            echo "Model 'llama3' not found. Pulling it now (this may take a few minutes)..."
            ollama pull llama3
        fi
    else
        echo ""
        echo "Ollama is not running."
        echo "Please start Ollama by running: ollama serve"
        echo "Then run this script again."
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
    echo "  2. Pull a model: ollama pull llama3"
    echo "  3. Run this script again to verify setup"
fi

echo ""
echo "Setup complete!"
echo ""
echo "To run the application:"
if [ "$HAS_TKINTER" = true ]; then
    echo "  source .venv/bin/activate"
    echo "  python3 app.py          # GUI version"
fi
echo "  source .venv/bin/activate"
echo "  python3 app_cli.py --help  # CLI version"
