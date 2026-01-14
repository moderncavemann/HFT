#!/usr/bin/env python3
"""
Real Trading Actions Dataset
=============================
Extract and prepare real trading actions from LOB data for
action-conditioned generation.

Action Space:
- direction: {-1: sell, 0: hold, +1: buy}
- size: normalized order size [0, 1]
- aggressiveness: how much to cross spread [0, 1]
- duration: expected holding period (normalized)
- urgency: execution urgency [0, 1]

Author: HFT World Model Project (KDD 2026)
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradingActionExtractor:
    """
    Extract trading actions from LOB state changes.

    Infers actions by analyzing:
    - Price movements (direction)
    - Volume changes (size)
    - Spread dynamics (aggressiveness)
    - Price velocity (urgency)
    """

    def __init__(self, num_levels: int = 10):
        self.num_levels = num_levels

    def extract_direction(
        self,
        prev_state: np.ndarray,
        next_state: np.ndarray
    ) -> float:
        """
        Extract trade direction from mid-price movement.

        Args:
            prev_state: (40, T) previous LOB state
            next_state: (40, T) next LOB state

        Returns:
            direction: -1 (sell), 0 (hold), +1 (buy)
        """
        # Get mid-prices
        prev_ask = prev_state[0, -1]  # Last timestep ask L1
        prev_bid = prev_state[20, -1]  # Last timestep bid L1
        prev_mid = (prev_ask + prev_bid) / 2

        next_ask = next_state[0, 0]  # First timestep ask L1
        next_bid = next_state[20, 0]  # First timestep bid L1
        next_mid = (next_ask + next_bid) / 2

        # Price change
        delta = next_mid - prev_mid

        # Threshold for hold
        threshold = 0.01  # Adjust based on data scale

        if delta > threshold:
            return 1.0  # Buy (price up)
        elif delta < -threshold:
            return -1.0  # Sell (price down)
        else:
            return 0.0  # Hold

    def extract_size(
        self,
        prev_state: np.ndarray,
        next_state: np.ndarray
    ) -> float:
        """
        Extract normalized order size from volume changes.

        Returns:
            size: [0, 1] normalized
        """
        # Volume change at L1
        prev_ask_vol = prev_state[10, -1]
        prev_bid_vol = prev_state[30, -1]

        next_ask_vol = next_state[10, 0]
        next_bid_vol = next_state[30, 0]

        # Total volume change
        vol_change = abs((next_ask_vol + next_bid_vol) - (prev_ask_vol + prev_bid_vol))

        # Normalize by average volume
        avg_vol = (prev_ask_vol + prev_bid_vol) / 2
        if avg_vol > 1e-6:
            normalized_size = np.clip(vol_change / avg_vol, 0, 1)
        else:
            normalized_size = 0.5

        return normalized_size

    def extract_aggressiveness(
        self,
        prev_state: np.ndarray,
        next_state: np.ndarray
    ) -> float:
        """
        Extract aggressiveness from spread crossing behavior.

        Returns:
            aggressiveness: [0, 1] where 0 = passive, 1 = aggressive
        """
        # Previous spread
        prev_spread = prev_state[0, -1] - prev_state[20, -1]

        # Next spread
        next_spread = next_state[0, 0] - next_state[20, 0]

        # Spread compression indicates aggressive trading
        spread_change = prev_spread - next_spread

        if prev_spread > 1e-6:
            aggressiveness = np.clip(spread_change / prev_spread, 0, 1)
        else:
            aggressiveness = 0.5

        return aggressiveness

    def extract_duration(
        self,
        state: np.ndarray
    ) -> float:
        """
        Extract expected duration from price volatility.

        High volatility -> short duration
        Low volatility -> long duration

        Returns:
            duration: [0, 1] normalized (0 = very short, 1 = very long)
        """
        # Calculate price volatility across the state window
        ask_prices = state[0, :]
        volatility = np.std(ask_prices)

        # Inverse relationship: high vol -> low duration
        # Normalize to [0, 1]
        duration = 1.0 / (1.0 + volatility)

        return duration

    def extract_urgency(
        self,
        prev_state: np.ndarray,
        next_state: np.ndarray
    ) -> float:
        """
        Extract execution urgency from price velocity.

        Returns:
            urgency: [0, 1] where 0 = patient, 1 = urgent
        """
        # Price velocity (rate of change)
        prev_mid = (prev_state[0, -1] + prev_state[20, -1]) / 2
        next_mid = (next_state[0, 0] + next_state[20, 0]) / 2

        velocity = abs(next_mid - prev_mid)

        # Normalize to [0, 1]
        urgency = np.clip(velocity * 10, 0, 1)  # Scale factor may need tuning

        return urgency

    def extract_action(
        self,
        prev_state: np.ndarray,
        next_state: np.ndarray
    ) -> np.ndarray:
        """
        Extract full action vector from LOB state transition.

        Args:
            prev_state: (40, T) previous LOB state
            next_state: (40, T) next LOB state

        Returns:
            action: (5,) [direction, size, aggressiveness, duration, urgency]
        """
        direction = self.extract_direction(prev_state, next_state)
        size = self.extract_size(prev_state, next_state)
        aggressiveness = self.extract_aggressiveness(prev_state, next_state)
        duration = self.extract_duration(prev_state)
        urgency = self.extract_urgency(prev_state, next_state)

        action = np.array([direction, size, aggressiveness, duration, urgency], dtype=np.float32)

        return action


class LOBActionDataset(Dataset):
    """
    Dataset that includes real trading actions extracted from LOB data.
    """

    def __init__(
        self,
        data_path: str,
        hist_len: int = 90,
        pred_len: int = 10,
        extract_actions: bool = True
    ):
        logger.info(f"Loading data with actions from {data_path}...")

        # Load data
        raw_data = np.load(data_path)['data']  # (N, 100, 40)
        raw_data = np.transpose(raw_data, (0, 2, 1)).astype(np.float32)  # (N, 40, 100)

        self.hist_len = hist_len
        self.pred_len = pred_len
        self.extract_actions = extract_actions

        # Split into history and target
        self.history = raw_data[:, :, :hist_len]   # (N, 40, 90)
        self.target = raw_data[:, :, hist_len:]    # (N, 40, 10)

        # Extract actions if enabled
        if extract_actions:
            logger.info("Extracting trading actions from LOB transitions...")
            self.action_extractor = TradingActionExtractor()
            self.actions = self._extract_all_actions()
        else:
            self.actions = np.zeros((len(self.history), 5), dtype=np.float32)

        logger.info(f"Dataset loaded: {len(self)} samples")
        logger.info(f"  History shape: {self.history.shape}")
        logger.info(f"  Target shape:  {self.target.shape}")
        logger.info(f"  Actions shape: {self.actions.shape}")

        if extract_actions:
            self._print_action_statistics()

    def _extract_all_actions(self) -> np.ndarray:
        """Extract actions for all transitions."""
        actions = []

        for i in range(len(self.history)):
            prev_state = self.history[i]  # (40, 90)
            next_state = self.target[i]   # (40, 10)

            action = self.action_extractor.extract_action(prev_state, next_state)
            actions.append(action)

        return np.array(actions, dtype=np.float32)

    def _print_action_statistics(self):
        """Print statistics about extracted actions."""
        logger.info("=" * 60)
        logger.info("Action Statistics:")
        logger.info("=" * 60)

        directions = self.actions[:, 0]
        buy_ratio = (directions == 1).mean() * 100
        sell_ratio = (directions == -1).mean() * 100
        hold_ratio = (directions == 0).mean() * 100

        logger.info(f"Direction distribution:")
        logger.info(f"  Buy:  {buy_ratio:.1f}%")
        logger.info(f"  Hold: {hold_ratio:.1f}%")
        logger.info(f"  Sell: {sell_ratio:.1f}%")
        logger.info("")

        for i, name in enumerate(['Direction', 'Size', 'Aggressiveness', 'Duration', 'Urgency']):
            values = self.actions[:, i]
            logger.info(f"{name}:")
            logger.info(f"  Mean: {values.mean():.3f}")
            logger.info(f"  Std:  {values.std():.3f}")
            logger.info(f"  Min:  {values.min():.3f}")
            logger.info(f"  Max:  {values.max():.3f}")

        logger.info("=" * 60)

    def __len__(self) -> int:
        return len(self.history)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        history = torch.from_numpy(self.history[idx])
        target = torch.from_numpy(self.target[idx])
        action = torch.from_numpy(self.actions[idx])

        return {
            'history': history,
            'target': target,
            'action': action
        }


# =============================================================================
# Test / Demo
# =============================================================================

def main():
    """Demo: extract and visualize trading actions."""
    import matplotlib.pyplot as plt

    # Load dataset with action extraction
    dataset = LOBActionDataset(
        data_path='./data/processed/BTCUSDT_LOB_L10_seq100.npz',
        extract_actions=True
    )

    # Visualize action distributions
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    action_names = ['Direction', 'Size', 'Aggressiveness', 'Duration', 'Urgency']

    for i, (ax, name) in enumerate(zip(axes.flat[:5], action_names)):
        values = dataset.actions[:, i]
        ax.hist(values, bins=50, alpha=0.7, edgecolor='black')
        ax.set_xlabel(name)
        ax.set_ylabel('Frequency')
        ax.set_title(f'{name} Distribution')
        ax.grid(True, alpha=0.3)

    # Hide extra subplot
    axes.flat[5].axis('off')

    plt.tight_layout()
    plt.savefig('./action_distributions.png', dpi=150)
    logger.info("Saved: ./action_distributions.png")
    plt.show()

    # Show some examples
    logger.info("\nExample actions:")
    for i in range(5):
        sample = dataset[i]
        action = sample['action'].numpy()
        logger.info(f"Sample {i}: {action}")


if __name__ == '__main__':
    main()
