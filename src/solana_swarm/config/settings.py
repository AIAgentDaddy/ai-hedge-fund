"""
SolanaSwarm configuration constants and runtime settings.

Tuned for sub-200ms tick-to-trade latency on Solana mainnet.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import List


# ---------------------------------------------------------------------------
# RPC Endpoint Selection Strategy
# ---------------------------------------------------------------------------
# Latency tiers (measured via ICMP + getSlot round-trip):
#   Tier-0  <  50 ms  - co-located / bare-metal validators
#   Tier-1  <  80 ms  - premium RPC (Helius, Triton, QuickNode)
#   Tier-2  < 150 ms  - standard RPC
#   Tier-3  > 150 ms  - public endpoints (rate-limited, unreliable)
#
# The engine rotates through Tier-0/1 nodes with sticky sessions keyed on
# recent blockhash to avoid fork divergence during rapid-fire txn bursts.
# ---------------------------------------------------------------------------


class RPCTier(Enum):
    TIER_0 = 0  # Co-located
    TIER_1 = 1  # Premium
    TIER_2 = 2  # Standard
    TIER_3 = 3  # Public fallback


@dataclass(frozen=True)
class RPCEndpoint:
    url: str
    tier: RPCTier
    ws_url: str | None = None
    label: str = ""
    max_rps: int = 50  # requests per second cap


# Default RPC pool – users override via .env or CLI flags.
DEFAULT_RPC_POOL: List[RPCEndpoint] = [
    RPCEndpoint(
        url=os.getenv("SOLANA_RPC_URL", "https://api.mainnet-beta.solana.com"),
        tier=RPCTier.TIER_3,
        ws_url=os.getenv("SOLANA_WS_URL", "wss://api.mainnet-beta.solana.com"),
        label="solana-public",
        max_rps=10,
    ),
]

# Meteora DLMM program addresses
METEORA_DLMM_PROGRAM_ID = "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo"
METEORA_VAULT_PROGRAM_ID = "24Uqj9JCLxUeoC3hGfh5W3s9FM9uCHDS2SG3LYwBpyTi"

# Tick & slot timing
SOLANA_SLOT_DURATION_MS = 400
TARGET_TICK_INTERVAL_MS = 200  # 2x per slot for micro-structure capture
BLOCKHASH_STALENESS_SLOTS = 150  # ~60 s – recompute recent blockhash

# Position & risk limits
MAX_POSITION_SIZE_SOL = float(os.getenv("MAX_POSITION_SOL", "10.0"))
MAX_OPEN_POSITIONS = int(os.getenv("MAX_OPEN_POSITIONS", "5"))
STOP_LOSS_BPS = int(os.getenv("STOP_LOSS_BPS", "150"))  # 1.5 %
TAKE_PROFIT_BPS = int(os.getenv("TAKE_PROFIT_BPS", "300"))  # 3.0 %

# Swarm agent tuning
SWARM_AGENT_COUNT = int(os.getenv("SWARM_AGENT_COUNT", "5"))
SWARM_CONSENSUS_THRESHOLD = float(os.getenv("SWARM_CONSENSUS", "0.6"))
RL_LEARNING_RATE = float(os.getenv("RL_LR", "3e-4"))
RL_GAMMA = float(os.getenv("RL_GAMMA", "0.99"))
RL_REPLAY_BUFFER_SIZE = int(os.getenv("RL_BUFFER", "100000"))

# Dashboard refresh
DASHBOARD_REFRESH_MS = int(os.getenv("DASH_REFRESH_MS", "500"))


@dataclass
class SwarmConfig:
    """Aggregated runtime config – built once at startup."""

    rpc_pool: List[RPCEndpoint] = field(default_factory=lambda: list(DEFAULT_RPC_POOL))
    wallet_pubkey: str = ""
    max_position_sol: float = MAX_POSITION_SIZE_SOL
    max_open_positions: int = MAX_OPEN_POSITIONS
    stop_loss_bps: int = STOP_LOSS_BPS
    take_profit_bps: int = TAKE_PROFIT_BPS
    agent_count: int = SWARM_AGENT_COUNT
    consensus_threshold: float = SWARM_CONSENSUS_THRESHOLD
    dashboard_refresh_ms: int = DASHBOARD_REFRESH_MS

    def active_rpc(self) -> RPCEndpoint:
        """Return highest-priority (lowest tier ordinal) endpoint."""
        return min(self.rpc_pool, key=lambda e: e.tier.value)
