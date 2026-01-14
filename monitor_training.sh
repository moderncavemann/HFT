#!/bin/bash
# Monitor training progress

echo "=== Training Monitor ==="
echo "Current time: $(date)"
echo ""

# Check if process is running
if ps aux | grep -q "[t]rain_genlob.py"; then
    echo "✓ Training process is RUNNING"
else
    echo "✗ Training process is NOT running"
fi
echo ""

# Show recent log entries
echo "=== Recent training logs ==="
tail -15 /Users/guanghaowu/Library/Mobile\ Documents/com~apple~CloudDocs/HFT/HFT/training_continue.log
echo ""

# Check checkpoint directory
echo "=== Recent checkpoints ==="
ls -lht /Users/guanghaowu/Library/Mobile\ Documents/com~apple~CloudDocs/HFT/HFT/checkpoints_v5/ | head -10
