#!/bin/bash
# ============================================================================
# HFT Lab Environment Setup
# Optimized for Mac Studio M3 Ultra
# ============================================================================

set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}"
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║           HFT Lab Environment Setup                          ║"
echo "║           Mac Studio M3 Ultra Optimized                      ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

ENV_NAME="hft_lab"

# Check conda
if ! command -v conda &> /dev/null; then
    echo -e "${RED}Error: Conda not found!${NC}"
    echo "Install Miniforge: brew install miniforge && conda init zsh"
    exit 1
fi

# Remove existing environment if requested
if conda env list | grep -q "^${ENV_NAME} "; then
    echo -e "${YELLOW}Environment '${ENV_NAME}' exists.${NC}"
    read -p "Remove and recreate? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        conda env remove -n ${ENV_NAME} -y
    else
        echo "Keeping existing environment."
        exit 0
    fi
fi

# Create environment
echo -e "\n${GREEN}Creating environment...${NC}"
conda env create -f environment_hft_lab.yml

# Activate and verify
eval "$(conda shell.bash hook)"
conda activate ${ENV_NAME}

echo -e "\n${GREEN}Verifying installation...${NC}"

python3 << 'VERIFY'
import sys
print(f"Python: {sys.version}")

import numpy as np
print(f"NumPy: {np.__version__}")

import polars as pl
print(f"Polars: {pl.__version__}")

import torch
print(f"PyTorch: {torch.__version__}")
print(f"MPS Available: {torch.backends.mps.is_available()}")

if torch.backends.mps.is_available():
    x = torch.randn(1000, 1000, device='mps')
    y = x @ x.T
    print(f"MPS Test: ✓ (computed {y.shape} matmul)")

try:
    import kaggle
    print("Kaggle API: ✓")
except:
    print("Kaggle API: ✗ (configure ~/.kaggle/kaggle.json)")

try:
    from binance.um_futures import UMFutures
    print("Binance Connector: ✓")
except:
    print("Binance Connector: ✗")

VERIFY

echo -e "\n${GREEN}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║  Setup Complete!                                             ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo "Activate: conda activate ${ENV_NAME}"
echo ""
echo "Kaggle Setup (if needed):"
echo "  1. Go to kaggle.com → Account → Create API Token"
echo "  2. mv ~/Downloads/kaggle.json ~/.kaggle/"
echo "  3. chmod 600 ~/.kaggle/kaggle.json"
echo ""
