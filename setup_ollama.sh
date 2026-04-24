#!/bin/bash
# Ollama Installation Script
# Laboratory Work 2 - Cyberphysical Systems
# Topic: LLM Inference via Ollama Server

set -e

echo "=========================================="
echo "Ollama Installation Script"
echo "=========================================="

# Detect OS
OS="$(uname -s)"

case "$OS" in
    Darwin)
        echo "Detected macOS..."
        if command -v brew &> /dev/null; then
            echo "Homebrew found. Installing Ollama..."
            brew install ollama
        else
            echo "Homebrew not found. Please install it first:"
            echo "  /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
            exit 1
        fi
        ;;
    Linux)
        echo "Detected Linux..."
        echo "Installing Ollama..."
        curl -fsSL https://ollama.com/install.sh | sh
        ;;
    *)
        echo "Unsupported OS: $OS"
        echo "Please install Ollama manually from https://ollama.com"
        exit 1
        ;;
esac

# Verify installation
echo ""
echo "Verifying installation..."
if command -v ollama &> /dev/null; then
    echo "✓ Ollama installed successfully!"
    ollama --version
else
    echo "✗ Ollama installation failed!"
    exit 1
fi

# Start Ollama server
echo ""
echo "Starting Ollama server..."
ollama serve &
sleep 3

echo ""
echo "=========================================="
echo "Installation complete!"
echo "Next steps:"
echo "  1. Pull a model: ollama pull llama3.2"
echo "  2. Run inference: python src/inference.py"
echo "=========================================="
