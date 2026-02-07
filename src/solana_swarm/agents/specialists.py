"""
Specialized swarm agents for Meteora DLMM trading.

Each agent focuses on a distinct market signal domain:
  1. LiquidityAgent   - tracks bin liquidity shifts & whale activity
  2. MomentumAgent    - price momentum via bin migration velocity
  3. VolatilityAgent  - dynamic fee spikes & volatility regime detection
  4. SentimentAgent   - on-chain flow analysis & social signals
  5. ArbitrageAgent   - cross-venue price discrepancies

Agents are designed for the 200ms tick loop. Feature extraction must
complete within 20ms to leave budget for consensus + execution.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List

import numpy as np

from solana_swarm.agents.base import AgentSignal, Signal, SwarmAgent


class LiquidityAgent(SwarmAgent):
    """
    Monitors liquidity distribution and whale behavior on Meteora DLMM.

    Key features observed:
      - Liquidity concentration ratio (tight vs. spread)
      - Asymmetry of liquidity above/below active bin
      - Whale deposit/withdrawal events within lookback window
      - Net liquidity flow (TVL delta)

    Trading thesis: Large asymmetric liquidity shifts predict imminent
    price moves. Whales front-run volatility by repositioning bins.
    """

    def __init__(self, agent_id: str = "liquidity_0") -> None:
        super().__init__(agent_id, "liquidity")
        self._prev_concentration: float = 0.0
        self._whale_event_count: int = 0
        # Simple Q-table for RL (state buckets x actions)
        self._q_table: Dict[str, np.ndarray] = {}
        self._lr = 3e-4
        self._epsilon = 0.1

    async def observe(self, state: Dict[str, Any]) -> Dict[str, float]:
        pool = state.get("pool_state")
        shift = state.get("liquidity_shift", {})
        whales = state.get("whale_events", [])

        concentration = pool.concentration_ratio if pool else 0.0
        conc_delta = concentration - self._prev_concentration
        self._prev_concentration = concentration

        return {
            "concentration": concentration,
            "concentration_delta": conc_delta,
            "asymmetry": shift.get("asymmetry", 1.0),
            "net_flow_usd": shift.get("net_flow_usd", 0.0),
            "whale_count_5m": float(len(whales)),
            "active_bin_delta": shift.get("active_bin_delta", 0.0),
        }

    async def decide(self, features: Dict[str, float]) -> AgentSignal:
        """
        Decision logic:
          - High asymmetry (>1.5) + whale activity => SELL (smart money exiting upside)
          - Low asymmetry (<0.7) + whale activity => BUY (accumulation below)
          - Concentration spike + no whale => HOLD (normal rebalancing)
        """
        asym = features["asymmetry"]
        whales = features["whale_count_5m"]
        flow = features["net_flow_usd"]
        conc_delta = features["concentration_delta"]

        # Score computation
        score = 0.0

        if asym > 1.5 and whales > 0:
            score -= 0.4  # bearish: liquidity stacking above = sell wall
        elif asym < 0.7 and whales > 0:
            score += 0.4  # bullish: accumulation below active bin

        if flow > 10_000:
            score += 0.2  # net inflow is bullish
        elif flow < -10_000:
            score -= 0.2  # net outflow is bearish

        if abs(conc_delta) > 0.1:
            score *= 1.2  # amplify signal during rapid concentration changes

        # Map score to signal
        if score > 0.5:
            signal = Signal.STRONG_BUY
        elif score > 0.15:
            signal = Signal.BUY
        elif score < -0.5:
            signal = Signal.STRONG_SELL
        elif score < -0.15:
            signal = Signal.SELL
        else:
            signal = Signal.HOLD

        confidence = min(1.0, abs(score) + 0.1 * whales)

        return AgentSignal(
            agent_id=self.agent_id,
            agent_type=self.agent_type,
            signal=signal,
            confidence=confidence,
            reasoning=(
                f"Asym={asym:.2f} whales={int(whales)} "
                f"flow=${flow:,.0f} conc_d={conc_delta:+.3f}"
            ),
            features=features,
        )

    async def learn(self, reward: float) -> None:
        """Tabular Q-learning update on discretized state."""
        if self._last_signal is None:
            return
        # Discretize key features into state bucket
        f = self._last_signal.features
        bucket = f"a{int(f['asymmetry']*10)}_w{int(f['whale_count_5m'])}"
        action_idx = [s for s in Signal].index(self._last_signal.signal)

        if bucket not in self._q_table:
            self._q_table[bucket] = np.zeros(5)

        old_q = self._q_table[bucket][action_idx]
        self._q_table[bucket][action_idx] = old_q + self._lr * (reward - old_q)


class MomentumAgent(SwarmAgent):
    """
    Tracks price momentum via active bin migration velocity.

    Features:
      - Bin migration velocity (bins/sec EMA)
      - Price change over [1s, 5s, 30s, 5m] windows
      - Acceleration (change in velocity)
      - Volume-weighted price trend

    Trading thesis: Sustained bin migration in one direction signals
    a trend. Acceleration indicates trend strengthening.
    """

    def __init__(self, agent_id: str = "momentum_0") -> None:
        super().__init__(agent_id, "momentum")
        self._price_history: List[tuple[float, float]] = []  # (timestamp, price)
        self._velocity_history: List[float] = []
        self._weights = np.random.randn(6) * 0.01  # linear model weights

    async def observe(self, state: Dict[str, Any]) -> Dict[str, float]:
        pool = state.get("pool_state")
        if pool is None:
            return {"velocity": 0, "ret_1s": 0, "ret_5s": 0, "ret_30s": 0, "ret_5m": 0, "acceleration": 0}

        now = time.time()
        price = pool.active_price
        self._price_history.append((now, price))

        # Trim to 5 minutes
        cutoff = now - 300
        self._price_history = [(t, p) for t, p in self._price_history if t >= cutoff]

        def ret_over(seconds: float) -> float:
            target_t = now - seconds
            candidates = [(t, p) for t, p in self._price_history if t <= target_t]
            if not candidates:
                return 0.0
            _, old_price = max(candidates, key=lambda x: x[0])
            return (price - old_price) / old_price if old_price > 0 else 0.0

        velocity = state.get("bin_velocity", 0.0)
        self._velocity_history.append(velocity)
        if len(self._velocity_history) > 100:
            self._velocity_history = self._velocity_history[-100:]

        accel = 0.0
        if len(self._velocity_history) >= 2:
            accel = self._velocity_history[-1] - self._velocity_history[-2]

        return {
            "velocity": velocity,
            "ret_1s": ret_over(1.0),
            "ret_5s": ret_over(5.0),
            "ret_30s": ret_over(30.0),
            "ret_5m": ret_over(300.0),
            "acceleration": accel,
        }

    async def decide(self, features: Dict[str, float]) -> AgentSignal:
        # Linear combination of features -> score
        feat_vec = np.array([
            features["velocity"],
            features["ret_1s"] * 100,
            features["ret_5s"] * 100,
            features["ret_30s"] * 100,
            features["ret_5m"] * 100,
            features["acceleration"],
        ])

        score = float(np.dot(self._weights, feat_vec))
        score = max(-1.0, min(1.0, score))  # clamp

        # Also use heuristic momentum rules
        if features["ret_5s"] > 0.005 and features["acceleration"] > 0:
            score = max(score, 0.4)
        elif features["ret_5s"] < -0.005 and features["acceleration"] < 0:
            score = min(score, -0.4)

        if score > 0.6:
            signal = Signal.STRONG_BUY
        elif score > 0.2:
            signal = Signal.BUY
        elif score < -0.6:
            signal = Signal.STRONG_SELL
        elif score < -0.2:
            signal = Signal.SELL
        else:
            signal = Signal.HOLD

        confidence = min(1.0, abs(score))

        return AgentSignal(
            agent_id=self.agent_id,
            agent_type=self.agent_type,
            signal=signal,
            confidence=confidence,
            reasoning=(
                f"vel={features['velocity']:.3f} "
                f"ret_5s={features['ret_5s']*100:+.2f}% "
                f"accel={features['acceleration']:+.4f}"
            ),
            features=features,
        )

    async def learn(self, reward: float) -> None:
        """Policy gradient update on linear weights."""
        if self._last_signal is None:
            return
        feat_vec = np.array([
            self._last_signal.features["velocity"],
            self._last_signal.features["ret_1s"] * 100,
            self._last_signal.features["ret_5s"] * 100,
            self._last_signal.features["ret_30s"] * 100,
            self._last_signal.features["ret_5m"] * 100,
            self._last_signal.features["acceleration"],
        ])
        # REINFORCE-style update
        self._weights += 3e-4 * reward * feat_vec * self._last_signal.signal.numeric


class VolatilityAgent(SwarmAgent):
    """
    Detects volatility regime shifts using Meteora dynamic fees.

    Features:
      - Current dynamic fee rate vs. historical average
      - Realized volatility (std of returns) over [1m, 5m, 15m]
      - Fee spike detection (> 2 sigma above mean)
      - Bollinger Band width as volatility proxy

    Trading thesis: Fee spikes precede large moves. Low volatility
    compression followed by fee expansion = breakout imminent.
    """

    def __init__(self, agent_id: str = "volatility_0") -> None:
        super().__init__(agent_id, "volatility")
        self._fee_history: List[float] = []
        self._return_history: List[float] = []

    async def observe(self, state: Dict[str, Any]) -> Dict[str, float]:
        pool = state.get("pool_state")
        if pool is None:
            return {
                "current_fee_bps": 0, "fee_z_score": 0,
                "realized_vol_1m": 0, "realized_vol_5m": 0,
                "bb_width": 0, "vol_regime": 0,
            }

        # Extract fee from active bin
        active_bin = pool.bins.get(pool.active_bin_id)
        fee = active_bin.fee_rate_bps if active_bin else 0.0
        self._fee_history.append(fee)
        if len(self._fee_history) > 500:
            self._fee_history = self._fee_history[-500:]

        fee_mean = np.mean(self._fee_history) if self._fee_history else 0
        fee_std = np.std(self._fee_history) if len(self._fee_history) > 1 else 1
        fee_z = (fee - fee_mean) / fee_std if fee_std > 0 else 0

        # Realized vol from price returns
        price = pool.active_price
        if self._return_history:
            last_price = self._return_history[-1]
            ret = (price - last_price) / last_price if last_price > 0 else 0
        else:
            ret = 0
        self._return_history.append(price)
        if len(self._return_history) > 500:
            self._return_history = self._return_history[-500:]

        returns = []
        for i in range(1, min(len(self._return_history), 300)):
            p0 = self._return_history[-(i + 1)]
            p1 = self._return_history[-i]
            if p0 > 0:
                returns.append((p1 - p0) / p0)

        vol_1m = float(np.std(returns[:30]) * math.sqrt(30)) if len(returns) >= 30 else 0
        vol_5m = float(np.std(returns[:150]) * math.sqrt(150)) if len(returns) >= 150 else 0

        # Bollinger width proxy
        if len(returns) >= 20:
            bb_width = float(np.std(returns[-20:])) * 2
        else:
            bb_width = 0

        # Regime: 0 = low vol, 1 = normal, 2 = high vol
        vol_regime = 0 if vol_1m < 0.001 else (2 if vol_1m > 0.01 else 1)

        return {
            "current_fee_bps": fee,
            "fee_z_score": float(fee_z),
            "realized_vol_1m": vol_1m,
            "realized_vol_5m": vol_5m,
            "bb_width": bb_width,
            "vol_regime": float(vol_regime),
        }

    async def decide(self, features: Dict[str, float]) -> AgentSignal:
        fee_z = features["fee_z_score"]
        vol_regime = features["vol_regime"]
        bb_width = features["bb_width"]

        # Fee spike = imminent move, reduce exposure
        if fee_z > 2.0:
            signal = Signal.SELL
            confidence = min(1.0, fee_z / 3.0)
            reasoning = f"Fee spike z={fee_z:.1f} – reducing exposure"
        elif vol_regime == 0 and bb_width < 0.001:
            # Compression = breakout setup, but direction unknown -> hold
            signal = Signal.HOLD
            confidence = 0.4
            reasoning = "Vol compression detected – breakout pending"
        elif vol_regime == 2:
            signal = Signal.SELL
            confidence = 0.6
            reasoning = f"High vol regime – risk-off"
        else:
            signal = Signal.HOLD
            confidence = 0.3
            reasoning = "Normal volatility regime"

        return AgentSignal(
            agent_id=self.agent_id,
            agent_type=self.agent_type,
            signal=signal,
            confidence=confidence,
            reasoning=reasoning,
            features=features,
        )

    async def learn(self, reward: float) -> None:
        pass  # Volatility agent uses rule-based logic; RL not applied here


class SentimentAgent(SwarmAgent):
    """
    On-chain flow and social sentiment analysis.

    Features:
      - Net buy/sell volume ratio over recent slots
      - Unique wallet count interacting with pool
      - Large transaction count (> $10k)
      - Social signal score (from external feed if available)

    Trading thesis: Surge in unique wallets + net buy pressure signals
    retail FOMO; large txn dominance signals institutional flow.
    """

    def __init__(self, agent_id: str = "sentiment_0") -> None:
        super().__init__(agent_id, "sentiment")

    async def observe(self, state: Dict[str, Any]) -> Dict[str, float]:
        return {
            "net_buy_ratio": state.get("net_buy_ratio", 0.5),
            "unique_wallets_5m": state.get("unique_wallets_5m", 0),
            "large_txn_count": state.get("large_txn_count", 0),
            "social_score": state.get("social_score", 0.0),
        }

    async def decide(self, features: Dict[str, float]) -> AgentSignal:
        buy_ratio = features["net_buy_ratio"]
        wallets = features["unique_wallets_5m"]

        if buy_ratio > 0.65 and wallets > 50:
            signal = Signal.BUY
            confidence = min(1.0, buy_ratio)
            reasoning = f"Strong buy pressure: ratio={buy_ratio:.2f} wallets={int(wallets)}"
        elif buy_ratio < 0.35:
            signal = Signal.SELL
            confidence = min(1.0, 1.0 - buy_ratio)
            reasoning = f"Sell pressure: ratio={buy_ratio:.2f}"
        else:
            signal = Signal.HOLD
            confidence = 0.3
            reasoning = "Neutral flow"

        return AgentSignal(
            agent_id=self.agent_id,
            agent_type=self.agent_type,
            signal=signal,
            confidence=confidence,
            reasoning=reasoning,
            features=features,
        )

    async def learn(self, reward: float) -> None:
        pass


class ArbitrageAgent(SwarmAgent):
    """
    Cross-venue arbitrage detection.

    Compares Meteora DLMM price against:
      - Jupiter aggregator mid-price
      - Raydium CLMM price
      - Orca Whirlpool price

    Signals when price divergence exceeds transaction cost (fees + slippage).
    """

    def __init__(self, agent_id: str = "arb_0") -> None:
        super().__init__(agent_id, "arbitrage")
        self._cost_floor_bps = 15  # min cost to execute arb (fees + slippage)

    async def observe(self, state: Dict[str, Any]) -> Dict[str, float]:
        meteora_price = state.get("meteora_price", 0)
        jupiter_price = state.get("jupiter_price", 0)
        raydium_price = state.get("raydium_price", 0)

        m = meteora_price if meteora_price > 0 else 1
        return {
            "meteora_price": meteora_price,
            "jupiter_spread_bps": ((jupiter_price - m) / m * 10_000) if jupiter_price > 0 else 0,
            "raydium_spread_bps": ((raydium_price - m) / m * 10_000) if raydium_price > 0 else 0,
            "max_spread_bps": max(
                abs((jupiter_price - m) / m * 10_000) if jupiter_price > 0 else 0,
                abs((raydium_price - m) / m * 10_000) if raydium_price > 0 else 0,
            ),
        }

    async def decide(self, features: Dict[str, float]) -> AgentSignal:
        max_spread = features["max_spread_bps"]
        jup_spread = features["jupiter_spread_bps"]

        if max_spread > self._cost_floor_bps:
            # Arb opportunity exists
            if jup_spread > self._cost_floor_bps:
                signal = Signal.SELL  # Meteora overpriced, sell here buy Jupiter
            elif jup_spread < -self._cost_floor_bps:
                signal = Signal.BUY  # Meteora underpriced, buy here sell Jupiter
            else:
                signal = Signal.HOLD
            confidence = min(1.0, max_spread / 50)
            reasoning = f"Arb spread={max_spread:.1f}bps (floor={self._cost_floor_bps})"
        else:
            signal = Signal.HOLD
            confidence = 0.1
            reasoning = f"No arb: spread={max_spread:.1f}bps < floor"

        return AgentSignal(
            agent_id=self.agent_id,
            agent_type=self.agent_type,
            signal=signal,
            confidence=confidence,
            reasoning=reasoning,
            features=features,
        )

    async def learn(self, reward: float) -> None:
        # Adjust cost floor based on realized execution costs
        if reward < 0:
            self._cost_floor_bps = min(50, self._cost_floor_bps + 1)
        elif reward > 0 and self._cost_floor_bps > 5:
            self._cost_floor_bps -= 1
