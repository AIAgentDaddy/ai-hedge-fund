"""
Swarm Intelligence Coordinator.

Implements a weighted consensus mechanism that aggregates signals from
all specialist agents into a single trading decision. The coordinator
also manages the RL feedback loop by distributing realized PnL as
rewards to each agent proportional to their contribution.

Consensus Algorithm:
  1. Collect AgentSignal from each agent.
  2. Compute weighted score: sum(signal.numeric * confidence * agent_weight).
  3. Normalize by total weight to get consensus score in [-1, 1].
  4. Apply confidence gating: only act if |consensus| > threshold.
  5. Map to final SwarmDecision (action + position size).

Weight Adaptation (Meta-RL):
  - Each agent has a dynamic weight based on its rolling Sharpe ratio.
  - After each trade closes, distribute reward and update weights.
  - Agents with negative Sharpe decay toward minimum weight.
  - Prevents herding: if all agents agree too strongly, apply a
    contrarian dampener (overconfidence penalty).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from solana_swarm.agents.base import AgentPerformance, AgentSignal, Signal, SwarmAgent
from solana_swarm.config.settings import SwarmConfig

logger = logging.getLogger(__name__)


@dataclass
class SwarmDecision:
    """Final aggregated trading decision from the swarm."""

    action: str               # "buy" | "sell" | "hold"
    conviction: float         # [0, 1] – strength of consensus
    position_size_pct: float  # suggested position as % of available capital
    consensus_score: float    # raw [-1, 1] consensus
    agent_signals: List[AgentSignal]
    reasoning: str
    timestamp: float = field(default_factory=time.time)

    @property
    def should_execute(self) -> bool:
        """Only execute if conviction meets minimum threshold."""
        return self.action != "hold" and self.conviction >= 0.4


class SwarmCoordinator:
    """
    Orchestrates the swarm of trading agents.

    Architecture:
        ┌──────────────────────────────────────────────────┐
        │                 Market State                      │
        │  (pool_state, wallet, prices, on-chain events)   │
        └──────────────┬───────────────────────────────────┘
                       │ broadcast
          ┌────────────┼────────────┬────────────┐
          ▼            ▼            ▼            ▼
     ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐
     │Liquidity│ │Momentum │ │Volatil. │ │  Arb    │ ...
     │  Agent  │ │  Agent  │ │  Agent  │ │  Agent  │
     └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘
          │           │           │           │
          └─────┬─────┴─────┬─────┘           │
                │           │                 │
                ▼           ▼                 ▼
        ┌──────────────────────────────────────────┐
        │          Weighted Consensus Engine        │
        │  score = Σ(w_i * signal_i * conf_i)      │
        │  apply contrarian dampener if needed      │
        └──────────────────┬───────────────────────┘
                           │
                           ▼
                   ┌──────────────┐
                   │ SwarmDecision │
                   │ action + size │
                   └──────────────┘
    """

    MIN_WEIGHT = 0.1
    MAX_WEIGHT = 3.0
    CONTRARIAN_DAMPENER = 0.7  # reduce conviction when unanimity is suspicious

    def __init__(self, config: SwarmConfig) -> None:
        self._config = config
        self._agents: List[SwarmAgent] = []
        self._weights: Dict[str, float] = {}
        self._decision_log: List[SwarmDecision] = []
        self._pnl_history: List[float] = []

    def register_agent(self, agent: SwarmAgent) -> None:
        """Add an agent to the swarm."""
        self._agents.append(agent)
        self._weights[agent.agent_id] = 1.0
        logger.info("Registered agent: %s (%s)", agent.agent_id, agent.agent_type)

    async def tick(self, state: Dict[str, Any]) -> SwarmDecision:
        """
        Execute one swarm tick cycle.

        Steps:
          1. Fan out state to all agents in parallel.
          2. Collect signals.
          3. Compute weighted consensus.
          4. Apply gating and position sizing.
          5. Return SwarmDecision.
        """
        # 1. Collect signals from all agents
        signals: List[AgentSignal] = []
        for agent in self._agents:
            try:
                sig = await agent.tick(state)
                signals.append(sig)
            except Exception as exc:
                logger.warning("Agent %s failed: %s", agent.agent_id, exc)

        if not signals:
            return SwarmDecision(
                action="hold",
                conviction=0.0,
                position_size_pct=0.0,
                consensus_score=0.0,
                agent_signals=[],
                reasoning="No agent signals received",
            )

        # 2. Weighted consensus
        total_weight = 0.0
        weighted_sum = 0.0
        for sig in signals:
            w = self._weights.get(sig.agent_id, 1.0)
            weighted_sum += sig.weighted_score * w
            total_weight += w * sig.confidence

        consensus = weighted_sum / total_weight if total_weight > 0 else 0.0

        # 3. Contrarian dampener: if all agents agree too strongly,
        #    the signal might be a crowded trade.
        agreement_ratio = sum(
            1 for s in signals if s.signal.numeric * consensus > 0
        ) / len(signals)

        if agreement_ratio > 0.9 and abs(consensus) > 0.7:
            logger.info(
                "Contrarian dampener: %.0f%% agreement, consensus %.2f -> %.2f",
                agreement_ratio * 100, consensus, consensus * self.CONTRARIAN_DAMPENER,
            )
            consensus *= self.CONTRARIAN_DAMPENER

        # 4. Map to action
        threshold = self._config.consensus_threshold
        if consensus > threshold:
            action = "buy"
        elif consensus < -threshold:
            action = "sell"
        else:
            action = "hold"

        conviction = min(1.0, abs(consensus))

        # 5. Position sizing: Kelly-criterion inspired
        #    size = conviction * edge / variance (simplified)
        position_pct = conviction * 0.5  # max 50% of capital per trade

        # Build reasoning summary
        agent_summary = " | ".join(
            f"{s.agent_type}:{s.signal.value}({s.confidence:.0%})"
            for s in signals
        )
        reasoning = (
            f"Consensus={consensus:+.3f} ({action}) "
            f"conviction={conviction:.0%} "
            f"agents=[{agent_summary}]"
        )

        decision = SwarmDecision(
            action=action,
            conviction=conviction,
            position_size_pct=position_pct * 100,
            consensus_score=consensus,
            agent_signals=signals,
            reasoning=reasoning,
        )
        self._decision_log.append(decision)
        return decision

    async def distribute_reward(self, pnl: float) -> None:
        """
        Distribute PnL reward to all agents and update weights.

        Weight update rule (multiplicative):
          w_i *= (1 + lr * reward * contribution_i)

        where contribution_i = sign(agent_signal) * sign(pnl)
        i.e., agents that agreed with the profitable direction get
        weight increases; those that disagreed get decreases.
        """
        self._pnl_history.append(pnl)

        if not self._decision_log:
            return

        last_decision = self._decision_log[-1]
        pnl_sign = 1.0 if pnl > 0 else -1.0

        for sig in last_decision.agent_signals:
            # Contribution: did this agent's signal align with the outcome?
            contribution = sig.signal.numeric * pnl_sign
            lr = 0.05

            old_w = self._weights.get(sig.agent_id, 1.0)
            new_w = old_w * (1.0 + lr * contribution)
            new_w = max(self.MIN_WEIGHT, min(self.MAX_WEIGHT, new_w))
            self._weights[sig.agent_id] = new_w

            # Also update the agent's internal model
            agent = next(
                (a for a in self._agents if a.agent_id == sig.agent_id), None
            )
            if agent:
                await agent.learn(pnl * contribution)

            logger.debug(
                "Weight update: %s  %.2f -> %.2f (contrib=%.2f)",
                sig.agent_id, old_w, new_w, contribution,
            )

    def agent_report(self) -> List[Dict[str, Any]]:
        """Return performance summary for all agents."""
        report = []
        for agent in self._agents:
            report.append({
                "id": agent.agent_id,
                "type": agent.agent_type,
                "weight": self._weights.get(agent.agent_id, 1.0),
                "total_signals": agent.performance.total_signals,
                "win_rate": agent.performance.win_rate,
            })
        return report
