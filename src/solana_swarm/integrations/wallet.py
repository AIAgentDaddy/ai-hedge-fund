"""
Solana wallet adapter for portfolio tracking and transaction signing.

Supports read-only mode (pubkey only) for dashboarding, and full signing
mode when a keypair or hardware wallet is connected.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TokenBalance:
    mint: str
    symbol: str
    amount: float           # raw token amount (UI decimals applied)
    decimals: int
    usd_value: float = 0.0


@dataclass
class WalletState:
    """Snapshot of a Solana wallet's holdings."""

    pubkey: str
    sol_balance: float = 0.0
    sol_usd_price: float = 0.0
    token_balances: Dict[str, TokenBalance] = field(default_factory=dict)
    total_value_usd: float = 0.0
    last_updated: float = field(default_factory=time.time)

    @property
    def sol_value_usd(self) -> float:
        return self.sol_balance * self.sol_usd_price


@dataclass
class TransactionRecord:
    """Parsed transaction for the live feed."""

    signature: str
    slot: int
    block_time: int
    fee_lamports: int
    instruction_type: str     # "swap" | "add_liquidity" | "remove_liquidity" | "transfer"
    token_in: Optional[str] = None
    token_out: Optional[str] = None
    amount_in: float = 0.0
    amount_out: float = 0.0
    pool_address: Optional[str] = None
    pnl_usd: Optional[float] = None


class WalletAdapter:
    """
    Connects to a Solana wallet for balance tracking and tx history.

    Usage:
        adapter = WalletAdapter(pubkey="YOUR_PUBKEY")
        await adapter.refresh()
        print(adapter.state.total_value_usd)
    """

    def __init__(self, pubkey: str) -> None:
        self.pubkey = pubkey
        self.state = WalletState(pubkey=pubkey)
        self._tx_history: List[TransactionRecord] = []

    async def refresh(self) -> WalletState:
        """
        Fetch current balances via getBalance + getTokenAccountsByOwner.

        Production implementation:
            1. getBalance(pubkey) -> SOL balance
            2. getTokenAccountsByOwner(pubkey, {programId: TOKEN_PROGRAM})
            3. Parse each SPL token account for mint, amount, decimals
            4. Price lookup via Jupiter aggregator price API
        """
        # Stub: production fetches from RPC
        self.state.last_updated = time.time()
        logger.info("Wallet refresh: %s", self.pubkey[:12])
        return self.state

    async def fetch_recent_transactions(
        self, limit: int = 20
    ) -> List[TransactionRecord]:
        """
        Fetch and parse recent transactions for the wallet.

        Uses getSignaturesForAddress + getTransaction for each signature.
        Transactions are parsed to extract:
          - Swap events (Jupiter, Meteora, Raydium)
          - Liquidity add/remove events
          - Plain SOL/SPL transfers
        """
        # Stub: production parses raw txn data
        logger.info("Fetching %d recent txns for %s", limit, self.pubkey[:12])
        return self._tx_history

    async def sign_and_send(self, transaction_bytes: bytes) -> str:
        """
        Sign a transaction and submit it to the network.

        In read-only mode, raises PermissionError.
        In full mode, uses the connected keypair or hardware wallet.

        Returns the transaction signature.
        """
        raise PermissionError(
            "Wallet is in read-only mode. Connect a keypair for signing."
        )
