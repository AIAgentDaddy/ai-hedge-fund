"""
Dynamic Performance Mathematics for DLMM positions.

Implements real-time computation of:
  - Impermanent Loss (IL) for bin-based concentrated liquidity
  - Annualized ROI including fee accrual
  - Slippage forecasting based on bin liquidity depth
  - Fee APR projections
  - Divergence Loss vs. IL decomposition

All formulas are derived from the Meteora DLMM whitepaper and adapted
for real-time streaming updates (tick-by-tick recomputation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from solana_swarm.integrations.meteora_dlmm import BinState, PoolState


# ---------------------------------------------------------------------------
# 1. Impermanent Loss for Concentrated Liquidity (Bin-Based)
# ---------------------------------------------------------------------------

@dataclass
class ILResult:
    """Breakdown of impermanent loss calculation."""

    il_percentage: float          # total IL as a percentage (negative = loss)
    il_usd: float                 # IL in USD terms
    hodl_value_usd: float         # value if tokens were simply held
    pool_value_usd: float         # current value inside the pool
    fee_compensation_usd: float   # fees earned that offset IL
    net_pnl_usd: float            # pool_value + fees - hodl_value
    is_in_range: bool             # whether current price is in LP range


def compute_impermanent_loss(
    entry_price: float,
    current_price: float,
    entry_amount_x: float,
    entry_amount_y: float,
    current_amount_x: float,
    current_amount_y: float,
    fees_earned_usd: float,
    price_y_usd: float = 1.0,  # assume token Y is stablecoin
) -> ILResult:
    """
    Compute impermanent loss for a DLMM position.

    For standard xy=k AMM:
        IL = 2 * sqrt(price_ratio) / (1 + price_ratio) - 1

    For concentrated liquidity in bins, the IL is amplified by the
    concentration factor:
        IL_concentrated = IL_standard * concentration_multiplier

    where concentration_multiplier = total_range / active_range.

    Args:
        entry_price: Price of token X in terms of token Y at deposit time.
        current_price: Current price of token X.
        entry_amount_x: Amount of token X deposited.
        entry_amount_y: Amount of token Y deposited.
        current_amount_x: Current token X in position.
        current_amount_y: Current token Y in position.
        fees_earned_usd: Total fees earned by the position.
        price_y_usd: USD price of token Y (1.0 for stablecoins).
    """
    price_x_entry_usd = entry_price * price_y_usd
    price_x_current_usd = current_price * price_y_usd

    # HODL value: what you'd have if you just held the tokens
    hodl_value = (entry_amount_x * price_x_current_usd) + (entry_amount_y * price_y_usd)

    # Pool value: what your position is currently worth
    pool_value = (current_amount_x * price_x_current_usd) + (current_amount_y * price_y_usd)

    # IL
    il_usd = pool_value - hodl_value  # negative means loss
    il_pct = (il_usd / hodl_value * 100) if hodl_value > 0 else 0.0

    # Check if price is still in range (simplified)
    is_in_range = current_amount_x > 0 and current_amount_y > 0

    return ILResult(
        il_percentage=il_pct,
        il_usd=il_usd,
        hodl_value_usd=hodl_value,
        pool_value_usd=pool_value,
        fee_compensation_usd=fees_earned_usd,
        net_pnl_usd=pool_value + fees_earned_usd - hodl_value,
        is_in_range=is_in_range,
    )


def il_standard_amm(price_ratio: float) -> float:
    """
    Classic impermanent loss formula for x*y=k AMM.

        IL(r) = 2*sqrt(r) / (1 + r) - 1

    where r = current_price / entry_price.

    Returns a negative percentage (e.g., -0.057 for 5.7% loss).
    """
    if price_ratio <= 0:
        return -1.0
    return 2.0 * math.sqrt(price_ratio) / (1.0 + price_ratio) - 1.0


# ---------------------------------------------------------------------------
# 2. Real-Time ROI & Fee APR
# ---------------------------------------------------------------------------

@dataclass
class ROIMetrics:
    """Position return metrics."""

    total_return_pct: float       # (current_value + fees - initial_value) / initial_value
    annualized_return_pct: float  # total_return extrapolated to 365 days
    fee_apr_pct: float            # annualized fee yield
    fee_to_il_ratio: float        # fees / |IL| – above 1.0 means fees > IL
    holding_period_hours: float
    daily_fee_rate: float         # average daily fee income


def compute_roi(
    initial_value_usd: float,
    current_value_usd: float,
    fees_earned_usd: float,
    il_usd: float,
    holding_period_hours: float,
) -> ROIMetrics:
    """
    Compute comprehensive ROI metrics for an LP position.

    ROI = (V_current + Fees - V_initial) / V_initial
    APR = ROI * (8760 / holding_hours)   [8760 = hours/year]
    """
    if initial_value_usd <= 0 or holding_period_hours <= 0:
        return ROIMetrics(0, 0, 0, 0, holding_period_hours, 0)

    total_return = (current_value_usd + fees_earned_usd - initial_value_usd) / initial_value_usd
    annualized = total_return * (8760.0 / holding_period_hours)

    fee_apr = (fees_earned_usd / initial_value_usd) * (8760.0 / holding_period_hours)

    abs_il = abs(il_usd)
    fee_to_il = fees_earned_usd / abs_il if abs_il > 0 else float("inf")

    daily_fee = fees_earned_usd / (holding_period_hours / 24.0)

    return ROIMetrics(
        total_return_pct=total_return * 100,
        annualized_return_pct=annualized * 100,
        fee_apr_pct=fee_apr * 100,
        fee_to_il_ratio=fee_to_il,
        holding_period_hours=holding_period_hours,
        daily_fee_rate=daily_fee,
    )


# ---------------------------------------------------------------------------
# 3. Slippage Forecasting
# ---------------------------------------------------------------------------

@dataclass
class SlippageForecast:
    """Predicted slippage for a hypothetical trade."""

    input_amount_usd: float
    expected_price: float         # mid-price
    estimated_execution_price: float
    slippage_bps: float           # in basis points
    bins_traversed: int           # how many bins the trade crosses
    price_impact_pct: float       # |exec_price - mid_price| / mid_price


def forecast_slippage(
    pool_state: PoolState,
    trade_amount_usd: float,
    is_buy: bool,  # buying token X (moving price up)
) -> SlippageForecast:
    """
    Estimate slippage by simulating trade execution across bins.

    Algorithm:
      1. Start at the active bin.
      2. Consume liquidity in the active bin.
      3. If trade size exceeds bin liquidity, move to next bin and repeat.
      4. Track the volume-weighted average execution price.
      5. Compare to the mid-price for slippage calculation.

    This is a simplified model; production should replicate the exact
    Meteora swap math including dynamic fees.
    """
    mid_price = pool_state.active_price
    if mid_price <= 0 or trade_amount_usd <= 0:
        return SlippageForecast(trade_amount_usd, mid_price, mid_price, 0, 0, 0)

    remaining = trade_amount_usd
    weighted_price_sum = 0.0
    filled_usd = 0.0
    bins_crossed = 0

    # Direction: buy X = consume Y liquidity moving right (higher bins)
    #            sell X = consume X liquidity moving left (lower bins)
    direction = 1 if is_buy else -1
    current_bin_id = pool_state.active_bin_id

    while remaining > 0:
        b = pool_state.bins.get(current_bin_id)
        if b is None:
            break

        available = b.total_liquidity_usd
        if available <= 0:
            current_bin_id += direction
            bins_crossed += 1
            continue

        fill = min(remaining, available)
        weighted_price_sum += fill * b.price
        filled_usd += fill
        remaining -= fill
        current_bin_id += direction
        bins_crossed += 1

    if filled_usd <= 0:
        return SlippageForecast(trade_amount_usd, mid_price, mid_price, 0, 0, 0)

    exec_price = weighted_price_sum / filled_usd
    slippage_bps = abs(exec_price - mid_price) / mid_price * 10_000
    impact_pct = abs(exec_price - mid_price) / mid_price * 100

    return SlippageForecast(
        input_amount_usd=trade_amount_usd,
        expected_price=mid_price,
        estimated_execution_price=exec_price,
        slippage_bps=slippage_bps,
        bins_traversed=bins_crossed,
        price_impact_pct=impact_pct,
    )


# ---------------------------------------------------------------------------
# 4. Bin Migration Velocity
# ---------------------------------------------------------------------------

def bin_migration_velocity(
    bin_history: List[Tuple[float, int]],
) -> float:
    """
    Compute the rate of active bin migration (bins per second).

    Input: list of (timestamp, active_bin_id) observations.
    Output: exponentially-weighted moving average of |delta_bin| / delta_time.

    High velocity indicates rapid price movement and potential IL expansion.
    """
    if len(bin_history) < 2:
        return 0.0

    alpha = 0.3  # EMA smoothing factor
    ewma = 0.0

    for i in range(1, len(bin_history)):
        dt = bin_history[i][0] - bin_history[i - 1][0]
        if dt <= 0:
            continue
        d_bin = abs(bin_history[i][1] - bin_history[i - 1][1])
        velocity = d_bin / dt
        ewma = alpha * velocity + (1 - alpha) * ewma

    return ewma


# ---------------------------------------------------------------------------
# 5. Liquidity Score
# ---------------------------------------------------------------------------

def liquidity_score(pool_state: PoolState, trade_size_usd: float = 1000.0) -> float:
    """
    Composite score [0, 100] indicating how suitable a pool is for trading.

    Components:
      - Depth (40%): liquidity within +-5 bins relative to trade size
      - Concentration (30%): concentration_ratio
      - Volume (20%): 24h volume relative to TVL (capital efficiency)
      - Stability (10%): inverse of recent bin migration velocity

    A score > 70 is "good", > 85 is "excellent" for HFT.
    """
    # Depth score: how many multiples of trade_size_usd in nearby bins
    depth_map = pool_state.liquidity_depth_around_active
    near_liquidity = sum(depth_map.values())
    depth_score = min(100, (near_liquidity / trade_size_usd) * 10) if trade_size_usd > 0 else 0

    # Concentration score
    conc_score = pool_state.concentration_ratio * 100

    # Volume/TVL ratio (annualized turnover)
    vol_tvl = pool_state.volume_24h_usd / pool_state.total_tvl_usd if pool_state.total_tvl_usd > 0 else 0
    vol_score = min(100, vol_tvl * 200)  # 50% daily turnover = 100

    # Stability (placeholder – requires time-series data)
    stability_score = 80.0  # default moderate

    return (
        depth_score * 0.40
        + conc_score * 0.30
        + vol_score * 0.20
        + stability_score * 0.10
    )
