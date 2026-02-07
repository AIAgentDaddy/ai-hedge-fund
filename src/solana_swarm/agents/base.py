"""
Base agent definitions for the SolanaSwarm trading system.

Each agent in the swarm is a specialized autonomous unit that:
  1. Observes a slice of market state (its "observation space").
  2. Produces a trading signal with confidence and reasoning.
  3. Has an internal reward model that is updated via RL.

Agents communicate through the SwarmCoordinator which aggregates
their signals using a weighted consensus mechanism.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Signal(Enum):
    STRONG_BUY = "strong_buy"
    BUY = "buy"
    HOLD = "hold"
    SELL = "sell"
    STRONG_SELL = "strong_sell"

    @property
    def numeric(self) -> float:
        """Map signals to [-1, 1] for aggregation."""
        return {
            Signal.STRONG_BUY: 1.0,
            Signal.BUY: 0.5,
            Signal.HOLD: 0.0,
            Signal.SELL: -0.5,
            Signal.STRONG_SELL: -1.0,
        }[self]


@dataclass
class AgentSignal:
    """Output produced by each swarm agent per tick."""

    agent_id: str
    agent_type: str
    signal: Signal
    confidence: float            # [0.0, 1.0]
    reasoning: str
    features: Dict[str, float]   # key observations that drove the signal
    timestamp: float = field(default_factory=time.time)

    @property
    def weighted_score(self) -> float:
        """Signal strength weighted by confidence."""
        return self.signal.numeric * self.confidence


@dataclass
class AgentPerformance:
    """Rolling performance tracker for RL reward computation."""

    agent_id: str
    total_signals: int = 0
    correct_signals: int = 0
    cumulative_pnl: float = 0.0
    sharpe_ratio: float = 0.0
    win_rate: float = 0.0
    avg_confidence: float = 0.0
    weight: float = 1.0          # dynamic weight in consensus


class SwarmAgent(ABC):
    """
    Abstract base class for all swarm agents.

    Lifecycle per tick:
        1. observe(state) -> extract features from market state
        2. decide() -> produce AgentSignal
        3. learn(reward) -> update internal model via RL
    """

    def __init__(self, agent_id: str, agent_type: str) -> None:
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.performance = AgentPerformance(agent_id=agent_id)
        self._last_signal: Optional[AgentSignal] = None

    @abstractmethod
    async def observe(self, state: Dict[str, Any]) -> Dict[str, float]:
        """
        Extract relevant features from the global market state.

        Returns a feature dict that will be passed to decide().
        """

    @abstractmethod
    async def decide(self, features: Dict[str, float]) -> AgentSignal:
        """
        Produce a trading signal based on extracted features.

        Must return an AgentSignal with signal, confidence, and reasoning.
        """

    @abstractmethod
    async def learn(self, reward: float) -> None:
        """
        Update internal model based on realized PnL reward.

        This implements the RL feedback loop:
          reward > 0 => reinforce the decision
          reward < 0 => adjust away from the decision
        """

    async def tick(self, state: Dict[str, Any]) -> AgentSignal:
        """Full tick cycle: observe -> decide -> cache."""
        features = await self.observe(state)
        signal = await self.decide(features)
        self._last_signal = signal
        self.performance.total_signals += 1
        return signal
