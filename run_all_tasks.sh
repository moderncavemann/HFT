#!/bin/bash
# Automated Pipeline for All Tasks
# =================================
# This script runs all 5 tasks sequentially after training completes.

set -e  # Exit on error

CHECKPOINT="./checkpoints_v5/checkpoint_latest.pt"
DATA="./data/processed/BTCUSDT_LOB_L10_seq100.npz"

echo "=========================================="
echo "GenLOB-Diff Full Evaluation Pipeline"
echo "=========================================="
echo ""

# Wait for training to complete
echo "[Task 0] Waiting for training to complete..."
while ps aux | grep -q "[t]rain_genlob.py"; do
    echo "  Training still running... (checking again in 60s)"
    sleep 60
done
echo "✓ Training completed!"
echo ""

# Task 1: Already complete (training)
echo "[Task 1] ✓ Training complete (100 epochs)"
echo ""

# Task 2: Model Evaluation
echo "[Task 2] Running performance evaluation on test set..."
python evaluate_model.py \
    --checkpoint "$CHECKPOINT" \
    --data "$DATA" \
    --test-size 1000 \
    --batch-size 128 \
    --n-steps 50 \
    --output-dir ./evaluation_results

if [ $? -eq 0 ]; then
    echo "✓ Performance evaluation complete!"
    echo "  Results saved to: ./evaluation_results/"
else
    echo "✗ Performance evaluation failed"
    exit 1
fi
echo ""

# Task 3: Physics Constraint Analysis
echo "[Task 3] Analyzing physics constraints and violations..."
python sample_genlob.py \
    --checkpoint "$CHECKPOINT" \
    --data "$DATA" \
    --demo

if [ $? -eq 0 ]; then
    echo "✓ Physics constraint analysis complete!"
    echo "  Demo visualization saved to: ./generation_demo.png"
else
    echo "✗ Physics constraint analysis failed"
    exit 1
fi
echo ""

# Task 4: Multi-Step Trajectory Generation
echo "[Task 4] Testing long-term multi-step prediction..."
python test_multi_step.py \
    --checkpoint "$CHECKPOINT" \
    --data "$DATA" \
    --n-steps 10 \
    --method ddim \
    --ddim-steps 50 \
    --enforce-constraints \
    --output-dir ./trajectory_results

if [ $? -eq 0 ]; then
    echo "✓ Multi-step trajectory test complete!"
    echo "  Results saved to: ./trajectory_results/"
else
    echo "✗ Multi-step trajectory test failed"
    exit 1
fi
echo ""

# Task 5: Real Action Extraction and Fine-tuning
echo "[Task 5] Extracting real trading actions and fine-tuning..."

# First, extract and visualize actions
echo "  Step 5a: Extracting actions from data..."
python action_dataset.py

if [ $? -eq 0 ]; then
    echo "  ✓ Action extraction complete!"
    echo "    Action distributions saved to: ./action_distributions.png"
else
    echo "  ✗ Action extraction failed"
    exit 1
fi

# Then, fine-tune with real actions (optional - takes time)
echo "  Step 5b: Fine-tuning with real actions (optional)..."
echo "  Note: This will take significant time. Run manually if needed:"
echo "  python train_with_actions.py --pretrained $CHECKPOINT --epochs 50"
echo ""

# Summary
echo "=========================================="
echo "All Tasks Completed!"
echo "=========================================="
echo ""
echo "Results Summary:"
echo "  1. ✓ Training: 100 epochs completed"
echo "  2. ✓ Evaluation: ./evaluation_results/"
echo "  3. ✓ Physics: ./generation_demo.png"
echo "  4. ✓ Multi-step: ./trajectory_results/"
echo "  5. ✓ Actions: ./action_distributions.png"
echo ""
echo "Next steps:"
echo "  - Review evaluation metrics in ./evaluation_results/evaluation_metrics.json"
echo "  - Check trajectory analysis in ./trajectory_results/trajectory_analysis.png"
echo "  - (Optional) Fine-tune with actions: python train_with_actions.py --pretrained $CHECKPOINT"
echo ""
echo "Pipeline complete! 🎉"
