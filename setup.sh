#!/bin/bash
# ============================================================================
# Setup Script for HFT World Model Environment
# Optimized for Apple Silicon (M3 Ultra)
# ============================================================================

set -e  # Exit on error

echo "=============================================="
echo "  HFT World Model - Environment Setup"
echo "  Optimized for Apple Silicon (M3 Ultra)"
echo "=============================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo -e "${RED}Error: Conda is not installed!${NC}"
    echo "Please install Miniforge for Apple Silicon:"
    echo "  brew install miniforge"
    echo "  conda init zsh"
    exit 1
fi

ENV_NAME="hft_world_model"

# Check if environment already exists
if conda env list | grep -q "^${ENV_NAME} "; then
    echo -e "${YELLOW}Environment '${ENV_NAME}' already exists.${NC}"
    read -p "Do you want to remove and recreate it? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing environment..."
        conda env remove -n ${ENV_NAME} -y
    else
        echo "Skipping environment creation. Activating existing environment..."
        eval "$(conda shell.bash hook)"
        conda activate ${ENV_NAME}
        echo -e "${GREEN}Environment activated!${NC}"
        exit 0
    fi
fi

echo ""
echo "Creating conda environment: ${ENV_NAME}"
echo ""

# Create environment from yml file if it exists
if [ -f "environment.yml" ]; then
    echo "Using environment.yml..."
    conda env create -f environment.yml
else
    # Manual creation
    echo "Creating environment manually..."

    conda create -n ${ENV_NAME} python=3.11 -y

    eval "$(conda shell.bash hook)"
    conda activate ${ENV_NAME}

    # Install packages
    echo "Installing core packages..."
    conda install -y numpy pandas scipy matplotlib seaborn jupyter ipykernel pyarrow -c conda-forge

    echo "Installing PyTorch with MPS support..."
    pip install torch torchvision torchaudio

    echo "Installing additional packages..."
    pip install polars aiohttp aiofiles requests tqdm
fi

# Activate environment
eval "$(conda shell.bash hook)"
conda activate ${ENV_NAME}

# Verify PyTorch MPS support
echo ""
echo "=============================================="
echo "  Verifying Installation"
echo "=============================================="

python3 << 'EOF'
import sys
print(f"Python: {sys.version}")

import numpy as np
print(f"NumPy: {np.__version__}")

import pandas as pd
print(f"Pandas: {pd.__version__}")

import torch
print(f"PyTorch: {torch.__version__}")
print(f"MPS (Metal) available: {torch.backends.mps.is_available()}")
print(f"MPS built: {torch.backends.mps.is_built()}")

if torch.backends.mps.is_available():
    # Quick test
    x = torch.randn(100, 100, device='mps')
    y = torch.matmul(x, x)
    print("MPS tensor operation: SUCCESS")
else:
    print("WARNING: MPS not available, falling back to CPU")
EOF

echo ""
echo -e "${GREEN}=============================================="
echo "  Setup Complete!"
echo "==============================================${NC}"
echo ""
echo "To activate the environment, run:"
echo "  conda activate ${ENV_NAME}"
echo ""
echo "To run the ETL pipeline:"
echo "  python etl_pipeline.py --help"
echo ""
echo "Example usage:"
echo "  python etl_pipeline.py --start-date 2024-11-01 --end-date 2024-11-30"
echo ""
