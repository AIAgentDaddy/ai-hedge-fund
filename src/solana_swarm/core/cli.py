"""
SolanaSwarm CLI entry point.

Usage:
    python -m solana_swarm --pool <POOL_ADDRESS> [--wallet <PUBKEY>] [--headless]

    # Example with a Meteora DLMM SOL/USDC pool:
    python -m solana_swarm \
        --pool LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo \
        --wallet 7xKxYour...PubKey3Fp2 \
        --bin-step 10 \
        --rpc https://rpc.helius.xyz/?api-key=YOUR_KEY

    # Headless mode (no dashboard, logs only):
    python -m solana_swarm --pool ... --headless
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from solana_swarm.config.settings import RPCEndpoint, RPCTier, SwarmConfig
from solana_swarm.core.engine import SwarmEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="solana_swarm",
        description="SolanaSwarm: AI-driven HFT terminal for Meteora DLMM",
    )
    parser.add_argument(
        "--pool",
        required=True,
        help="Meteora DLMM pool address to trade on",
    )
    parser.add_argument(
        "--wallet",
        default="",
        help="Solana wallet pubkey for portfolio tracking",
    )
    parser.add_argument(
        "--bin-step",
        type=int,
        default=10,
        help="Bin step of the DLMM pool (default: 10 = 0.1%%)",
    )
    parser.add_argument(
        "--rpc",
        default=None,
        help="Primary RPC endpoint URL (overrides SOLANA_RPC_URL env var)",
    )
    parser.add_argument(
        "--rpc-ws",
        default=None,
        help="WebSocket RPC URL (overrides SOLANA_WS_URL env var)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the terminal dashboard (logging only)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )
    parser.add_argument(
        "--max-position",
        type=float,
        default=10.0,
        help="Maximum position size in SOL",
    )
    parser.add_argument(
        "--consensus-threshold",
        type=float,
        default=0.6,
        help="Minimum consensus score to trigger a trade (0-1)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Build config
    config = SwarmConfig(
        wallet_pubkey=args.wallet,
        max_position_sol=args.max_position,
        consensus_threshold=args.consensus_threshold,
    )

    if args.rpc:
        config.rpc_pool = [
            RPCEndpoint(
                url=args.rpc,
                tier=RPCTier.TIER_1,
                ws_url=args.rpc_ws,
                label="custom",
                max_rps=50,
            ),
        ]

    engine = SwarmEngine(
        config=config,
        pool_address=args.pool,
        bin_step=args.bin_step,
        headless=args.headless,
    )

    try:
        asyncio.run(engine.start())
    except KeyboardInterrupt:
        logging.info("Interrupted by user")
        asyncio.run(engine.stop())
        sys.exit(0)


if __name__ == "__main__":
    main()
