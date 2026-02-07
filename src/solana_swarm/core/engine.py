"""
SolanaSwarm Engine – Main orchestration loop.

This is the heartbeat of the system. It runs a tight async loop at
TARGET_TICK_INTERVAL_MS (200ms default), coordinating:

  1. Data ingestion from Solana RPC + Meteora DLMM
  2. State snapshot assembly
  3. Swarm agent tick (observe -> decide -> consensus)
  4. Execution pipeline (if decision.should_execute)
  5. Dashboard state push
  6. RL reward distribution (on trade close)

Latency budget per tick (200ms total):
  ┌────────────────────────────────┬───────┐
  │ Phase                          │  ms   │
  ├────────────────────────────────┼───────┤
  │ RPC fetch (pool + wallet)      │  60   │
  │ Feature extraction (agents)    │  20   │
  │ Consensus computation          │   5   │
  │ Execution decision             │   5   │
  │ Dashboard render push          │  10   │
  │ Headroom / GC                  │ 100   │
  └────────────────────────────────┴───────┘
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from solana_swarm.agents.specialists import (
    ArbitrageAgent,
    LiquidityAgent,
    MomentumAgent,
    SentimentAgent,
    VolatilityAgent,
)
from solana_swarm.agents.swarm_coordinator import SwarmCoordinator, SwarmDecision
from solana_swarm.config.settings import SwarmConfig, TARGET_TICK_INTERVAL_MS
from solana_swarm.dashboard.terminal_ui import DashboardState, TerminalDashboard
from solana_swarm.integrations.meteora_dlmm import MeteoraClient, PoolState
from solana_swarm.integrations.rpc_manager import RPCManager
from solana_swarm.integrations.wallet import WalletAdapter
from solana_swarm.math.performance import (
    bin_migration_velocity,
    compute_impermanent_loss,
    compute_roi,
    forecast_slippage,
    liquidity_score,
)

logger = logging.getLogger(__name__)


class SwarmEngine:
    """
    Main engine that ties all subsystems together.

    Usage:
        config = SwarmConfig(wallet_pubkey="...", rpc_pool=[...])
        engine = SwarmEngine(config, pool_address="...")
        await engine.start()    # blocks until stopped
        await engine.stop()
    """

    def __init__(
        self,
        config: SwarmConfig,
        pool_address: str,
        bin_step: int = 1,
        headless: bool = False,
    ) -> None:
        self._config = config
        self._pool_address = pool_address
        self._headless = headless
        self._running = False
        self._tick_count = 0

        # Subsystems
        self._rpc = RPCManager(config)
        self._meteora = MeteoraClient(pool_address, bin_step)
        self._wallet = WalletAdapter(config.wallet_pubkey)
        self._coordinator = SwarmCoordinator(config)
        self._dashboard = TerminalDashboard(config.dashboard_refresh_ms)

        # State tracking
        self._prev_pool_state: Optional[PoolState] = None
        self._bin_history: List[tuple[float, int]] = []
        self._tx_feed: List[str] = []
        self._open_position: Optional[Dict[str, Any]] = None

    def _register_agents(self) -> None:
        """Initialize and register all swarm agents."""
        agents = [
            LiquidityAgent("liquidity_0"),
            MomentumAgent("momentum_0"),
            VolatilityAgent("volatility_0"),
            SentimentAgent("sentiment_0"),
            ArbitrageAgent("arb_0"),
        ]
        for agent in agents:
            self._coordinator.register_agent(agent)

    async def start(self) -> None:
        """Initialize all subsystems and enter the main tick loop."""
        logger.info("SolanaSwarm engine starting...")

        # 1. Initialize RPC connections
        await self._rpc.initialize()

        # 2. Register agents
        self._register_agents()

        # 3. Initial data fetch
        await self._wallet.refresh()
        pool_state = await self._meteora.fetch_pool_state()
        await self._meteora.fetch_bins_around_active(radius=35)

        self._prev_pool_state = pool_state
        self._running = True

        logger.info(
            "Engine initialized. Pool: %s  Bin step: %d  Active bin: %d",
            self._pool_address[:12],
            self._meteora.bin_step,
            pool_state.active_bin_id,
        )

        # 4. Launch dashboard + tick loop concurrently
        tasks = [self._tick_loop()]
        if not self._headless:
            tasks.append(self._dashboard.run())

        await asyncio.gather(*tasks)

    async def _tick_loop(self) -> None:
        """
        Main tick loop. Runs every TARGET_TICK_INTERVAL_MS.

        Each tick:
          a. Fetch latest pool state
          b. Compute derived analytics
          c. Run swarm consensus
          d. Execute if warranted
          e. Push state to dashboard
        """
        interval = TARGET_TICK_INTERVAL_MS / 1000.0

        while self._running:
            tick_start = time.monotonic()
            self._tick_count += 1

            try:
                await self._tick()
            except Exception as exc:
                logger.error("Tick %d failed: %s", self._tick_count, exc, exc_info=True)

            # Precise sleep to maintain tick rate
            elapsed = time.monotonic() - tick_start
            sleep_time = max(0, interval - elapsed)
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)

            if self._tick_count % 100 == 0:
                logger.info(
                    "Tick %d  elapsed=%.1fms  sleep=%.1fms",
                    self._tick_count,
                    elapsed * 1000,
                    sleep_time * 1000,
                )

    async def _tick(self) -> None:
        """Single tick execution."""
        now = time.time()

        # --- a. Fetch latest state ---
        pool_state = await self._meteora.fetch_pool_state()
        await self._meteora.fetch_bins_around_active(radius=20)

        # Refresh wallet every 10 ticks (~2 seconds)
        if self._tick_count % 10 == 0:
            await self._wallet.refresh()

        # --- b. Compute derived analytics ---
        shift = {}
        if self._prev_pool_state:
            shift = self._meteora.detect_liquidity_shift(
                self._prev_pool_state, pool_state
            )

        self._bin_history.append((now, pool_state.active_bin_id))
        if len(self._bin_history) > 1000:
            self._bin_history = self._bin_history[-1000:]

        velocity = bin_migration_velocity(self._bin_history)
        whale_events = self._meteora.recent_whale_events(lookback_s=300)
        liq_score = liquidity_score(pool_state, trade_size_usd=1000)

        # --- c. Assemble state for agents ---
        agent_state: Dict[str, Any] = {
            "pool_state": pool_state,
            "liquidity_shift": shift,
            "whale_events": whale_events,
            "bin_velocity": velocity,
            "liquidity_score": liq_score,
            "meteora_price": pool_state.active_price,
            "jupiter_price": 0,  # placeholder: integrate Jupiter price API
            "raydium_price": 0,  # placeholder: integrate Raydium price API
            "net_buy_ratio": 0.5,  # placeholder: compute from tx stream
            "unique_wallets_5m": 0,
            "large_txn_count": 0,
            "social_score": 0.0,
        }

        # --- d. Swarm consensus ---
        decision = await self._coordinator.tick(agent_state)

        # --- e. Execution logic ---
        if decision.should_execute:
            await self._handle_execution(decision, pool_state)

        # --- f. Push to dashboard ---
        il_result = None
        roi_result = None
        if self._open_position:
            il_result = compute_impermanent_loss(
                entry_price=self._open_position.get("entry_price", pool_state.active_price),
                current_price=pool_state.active_price,
                entry_amount_x=self._open_position.get("amount_x", 0),
                entry_amount_y=self._open_position.get("amount_y", 0),
                current_amount_x=self._open_position.get("amount_x", 0),
                current_amount_y=self._open_position.get("amount_y", 0),
                fees_earned_usd=self._open_position.get("fees", 0),
            )
            hours = (now - self._open_position.get("open_time", now)) / 3600
            if hours > 0:
                roi_result = compute_roi(
                    initial_value_usd=self._open_position.get("initial_usd", 0),
                    current_value_usd=il_result.pool_value_usd if il_result else 0,
                    fees_earned_usd=self._open_position.get("fees", 0),
                    il_usd=il_result.il_usd if il_result else 0,
                    holding_period_hours=hours,
                )

        rpc = self._rpc.best_endpoint()
        probe = self._rpc._probes.get(rpc.url)

        dash_state = DashboardState(
            wallet=self._wallet.state,
            pool=pool_state,
            decision=decision,
            il=il_result,
            roi=roi_result,
            rpc_label=rpc.label,
            rpc_latency_ms=probe.p50 if probe else 0,
            tx_feed=self._tx_feed[-15:],
            agent_weights={
                a.agent_id: self._coordinator._weights.get(a.agent_id, 1.0)
                for a in self._coordinator._agents
            },
        )
        self._dashboard.update(dash_state)

        self._prev_pool_state = pool_state

    async def _handle_execution(
        self, decision: SwarmDecision, pool: PoolState
    ) -> None:
        """
        Handle trade execution based on swarm decision.

        In simulation mode, logs the trade. In live mode, constructs
        and submits a Solana transaction via Jupiter/Meteora.
        """
        slippage = forecast_slippage(pool, 1000.0, is_buy=(decision.action == "buy"))

        ts = time.strftime("%H:%M:%S")
        msg = (
            f"{ts} {decision.action.upper()} "
            f"conviction={decision.conviction:.0%} "
            f"size={decision.position_size_pct:.0f}% "
            f"slippage={slippage.slippage_bps:.1f}bps "
            f"bins={slippage.bins_traversed}"
        )
        self._tx_feed.append(msg)
        logger.info("EXECUTION: %s", msg)

        # In production: construct and submit Solana transaction
        # tx = build_swap_transaction(...)
        # sig = await self._wallet.sign_and_send(tx)

    async def stop(self) -> None:
        """Gracefully shut down all subsystems."""
        logger.info("SolanaSwarm engine stopping...")
        self._running = False
        self._dashboard.stop()
        await self._rpc.shutdown()
        logger.info("Engine stopped after %d ticks", self._tick_count)
