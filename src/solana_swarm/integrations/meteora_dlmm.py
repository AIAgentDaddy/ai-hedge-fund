"""
Meteora DLMM (Dynamic Liquidity Market Maker) integration.

This module models the Meteora DLMM bin-based AMM structure and provides
real-time tracking of:
  - Active bin ID and price
  - Liquidity distribution across bins
  - Fee accumulation per bin
  - Whale deposit / withdrawal detection

Reference: https://docs.meteora.ag/liquidity-primitives/dlmm

DLMM Key Concepts:
  - Liquidity is distributed across discrete price *bins* (not a continuous
    curve like Uniswap v3 ticks).
  - Each bin has a unique `bin_id` that maps to a price via:
        price(bin_id) = (1 + bin_step / 10_000) ^ (bin_id - offset)
  - Only the *active bin* contains both tokens; bins below are 100% token-Y,
    bins above are 100% token-X.
  - Fees are variable and spike during volatility (dynamic fee model).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class PoolType(Enum):
    VOLATILE = "volatile"
    STABLE = "stable"


@dataclass
class BinState:
    """Snapshot of a single DLMM bin."""

    bin_id: int
    price: float                  # derived price at this bin
    liquidity_x: float = 0.0     # token-X reserves (e.g. SOL)
    liquidity_y: float = 0.0     # token-Y reserves (e.g. USDC)
    total_liquidity_usd: float = 0.0
    fee_rate_bps: float = 0.0    # current dynamic fee for this bin
    supply: float = 0.0          # LP share supply

    @property
    def is_empty(self) -> bool:
        return self.liquidity_x == 0 and self.liquidity_y == 0


@dataclass
class PoolState:
    """Full state of a Meteora DLMM pool at a point in time."""

    pool_address: str
    token_x_mint: str
    token_y_mint: str
    token_x_symbol: str = ""
    token_y_symbol: str = ""
    pool_type: PoolType = PoolType.VOLATILE
    bin_step: int = 1             # basis-point width per bin
    active_bin_id: int = 0
    active_price: float = 0.0
    bins: Dict[int, BinState] = field(default_factory=dict)
    total_tvl_usd: float = 0.0
    volume_24h_usd: float = 0.0
    fees_24h_usd: float = 0.0
    timestamp: float = field(default_factory=time.time)

    # --- Derived analytics ---

    @property
    def liquidity_depth_around_active(self) -> Dict[str, float]:
        """
        Measure liquidity in USD within +-N bins of the active bin.

        Returns dict like:
            {"-5": 12340.0, "-4": 9800.0, ..., "0": 55000.0, ..., "+5": 8700.0}
        """
        depth: Dict[str, float] = {}
        for offset in range(-10, 11):
            bid = self.active_bin_id + offset
            b = self.bins.get(bid)
            key = f"{offset:+d}"
            depth[key] = b.total_liquidity_usd if b else 0.0
        return depth

    @property
    def concentration_ratio(self) -> float:
        """
        Fraction of total TVL held within +-5 bins of the active bin.

        High concentration (>0.7) = tight liquidity = low slippage for small
        trades but vulnerable to rapid bin migration.
        """
        if self.total_tvl_usd == 0:
            return 0.0
        near = sum(
            b.total_liquidity_usd
            for bid, b in self.bins.items()
            if abs(bid - self.active_bin_id) <= 5
        )
        return near / self.total_tvl_usd


@dataclass
class LiquidityEvent:
    """Represents a detected liquidity add/remove event."""

    pool_address: str
    event_type: str              # "add" | "remove"
    bin_ids: List[int]
    amount_x: float
    amount_y: float
    total_usd: float
    wallet: str
    slot: int
    timestamp: float
    is_whale: bool = False       # flagged if > $50k single-sided


class MeteoraClient:
    """
    High-level client for Meteora DLMM pool interaction.

    Responsibilities:
      1. Deserialize on-chain pool/bin account data into PoolState.
      2. Compute bin prices from bin_step and active_bin_id.
      3. Stream liquidity events and classify whale activity.
      4. Provide inputs for the slippage & IL math engines.
    """

    # Bin price formula constants
    _OFFSET = 8388608  # 2^23 – Meteora bin ID offset for signed range

    def __init__(self, pool_address: str, bin_step: int = 1) -> None:
        self.pool_address = pool_address
        self.bin_step = bin_step
        self._state: Optional[PoolState] = None
        self._event_log: List[LiquidityEvent] = []

    # ------------------------------------------------------------------
    # Price derivation
    # ------------------------------------------------------------------

    def bin_id_to_price(self, bin_id: int) -> float:
        """
        Convert a bin ID to its corresponding price.

        Formula (from Meteora docs):
            price = (1 + bin_step / 10_000) ^ (bin_id - OFFSET)

        For a bin_step of 100 (1%), moving 1 bin changes price by 1%.
        """
        base = 1.0 + self.bin_step / 10_000
        exponent = bin_id - self._OFFSET
        return math.pow(base, exponent)

    def price_to_bin_id(self, price: float) -> int:
        """Inverse: find the closest bin ID for a given price."""
        if price <= 0:
            raise ValueError("Price must be positive")
        base = 1.0 + self.bin_step / 10_000
        exponent = math.log(price) / math.log(base)
        return round(exponent) + self._OFFSET

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    async def fetch_pool_state(self) -> PoolState:
        """
        Fetch and deserialize the full pool state from on-chain data.

        Production implementation:
            1. getAccountInfo(pool_address) -> raw bytes
            2. Deserialize using Meteora IDL (Anchor)
            3. For each bin in the active range, fetch bin account data
            4. Compute derived fields (prices, TVL, concentration)
        """
        # Stub: in production, call RPC and decode Anchor accounts
        state = PoolState(
            pool_address=self.pool_address,
            token_x_mint="So11111111111111111111111111111111111111112",  # wSOL
            token_y_mint="EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",  # USDC
            token_x_symbol="SOL",
            token_y_symbol="USDC",
            bin_step=self.bin_step,
            active_bin_id=self._OFFSET,  # price = 1.0 at offset
            active_price=self.bin_id_to_price(self._OFFSET),
        )
        self._state = state
        return state

    async def fetch_bins_around_active(
        self, radius: int = 35
    ) -> Dict[int, BinState]:
        """
        Fetch bin states within `radius` of the active bin.

        Optimized to batch getMultipleAccounts for up to 100 bin
        accounts per RPC call (Solana limit).
        """
        if self._state is None:
            await self.fetch_pool_state()

        bins: Dict[int, BinState] = {}
        active = self._state.active_bin_id  # type: ignore[union-attr]

        for offset in range(-radius, radius + 1):
            bid = active + offset
            price = self.bin_id_to_price(bid)
            bins[bid] = BinState(
                bin_id=bid,
                price=price,
                # In production: populated from deserialized on-chain data
            )

        self._state.bins = bins  # type: ignore[union-attr]
        return bins

    # ------------------------------------------------------------------
    # Whale detection
    # ------------------------------------------------------------------

    WHALE_THRESHOLD_USD = 50_000.0

    def classify_event(self, event: LiquidityEvent) -> LiquidityEvent:
        """
        Classify a liquidity event as whale activity if:
          - Single deposit/withdrawal > WHALE_THRESHOLD_USD
          - Concentrated in <= 3 bins (sniper positioning)
        """
        if event.total_usd >= self.WHALE_THRESHOLD_USD:
            event.is_whale = True
        elif event.total_usd >= self.WHALE_THRESHOLD_USD * 0.5 and len(event.bin_ids) <= 3:
            event.is_whale = True  # concentrated position = sniper
        self._event_log.append(event)
        return event

    def recent_whale_events(self, lookback_s: float = 300.0) -> List[LiquidityEvent]:
        """Return whale events from the last `lookback_s` seconds."""
        cutoff = time.time() - lookback_s
        return [e for e in self._event_log if e.is_whale and e.timestamp >= cutoff]

    # ------------------------------------------------------------------
    # Liquidity shift detection
    # ------------------------------------------------------------------

    def detect_liquidity_shift(
        self, prev_state: PoolState, curr_state: PoolState
    ) -> Dict[str, float]:
        """
        Compare two snapshots and quantify how liquidity has migrated.

        Returns:
            {
                "net_flow_usd": delta TVL,
                "active_bin_delta": how many bins the active bin moved,
                "concentration_delta": change in concentration ratio,
                "asymmetry": ratio of liquidity above vs below active bin
            }
        """
        active_delta = curr_state.active_bin_id - prev_state.active_bin_id

        above = sum(
            b.total_liquidity_usd
            for bid, b in curr_state.bins.items()
            if bid > curr_state.active_bin_id
        )
        below = sum(
            b.total_liquidity_usd
            for bid, b in curr_state.bins.items()
            if bid < curr_state.active_bin_id
        )
        asymmetry = above / below if below > 0 else float("inf")

        return {
            "net_flow_usd": curr_state.total_tvl_usd - prev_state.total_tvl_usd,
            "active_bin_delta": float(active_delta),
            "concentration_delta": curr_state.concentration_ratio - prev_state.concentration_ratio,
            "asymmetry": asymmetry,
        }
