"""
Solana RPC connection manager with latency-aware routing.

Design goals:
  1. Maintain a ranked pool of RPC endpoints sorted by measured latency.
  2. Sticky-session affinity: once a blockhash is fetched from node N, all
     subsequent txn submissions for that blockhash go through N to avoid
     submitting against a minority fork.
  3. Automatic failover: if a node exceeds p95 latency or returns errors,
     demote it and promote the next candidate.
  4. WebSocket subscription multiplexing for slot / account / log streams.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from solana_swarm.config.settings import RPCEndpoint, RPCTier, SwarmConfig

logger = logging.getLogger(__name__)


@dataclass
class LatencyProbe:
    """Rolling window of RTT measurements for one endpoint."""

    window_size: int = 50
    samples: List[float] = field(default_factory=list)

    def record(self, rtt_ms: float) -> None:
        self.samples.append(rtt_ms)
        if len(self.samples) > self.window_size:
            self.samples = self.samples[-self.window_size:]

    @property
    def p50(self) -> float:
        if not self.samples:
            return float("inf")
        s = sorted(self.samples)
        return s[len(s) // 2]

    @property
    def p95(self) -> float:
        if not self.samples:
            return float("inf")
        s = sorted(self.samples)
        idx = int(len(s) * 0.95)
        return s[min(idx, len(s) - 1)]


class RPCManager:
    """
    Manages a pool of Solana RPC endpoints with latency-based routing.

    Lifecycle:
        mgr = RPCManager(config)
        await mgr.initialize()          # probe all endpoints
        client = mgr.best_client()      # get lowest-latency connection
        await mgr.shutdown()
    """

    def __init__(self, config: SwarmConfig) -> None:
        self._config = config
        self._probes: Dict[str, LatencyProbe] = {}
        self._ranked: List[RPCEndpoint] = []
        self._sticky_blockhash: Optional[str] = None
        self._sticky_endpoint: Optional[RPCEndpoint] = None
        self._ws_subscriptions: Dict[str, Any] = {}
        self._running = False

        for ep in config.rpc_pool:
            self._probes[ep.url] = LatencyProbe()

    async def initialize(self) -> None:
        """Probe every endpoint and build the ranked list."""
        self._running = True
        results: List[tuple[RPCEndpoint, float]] = []

        for ep in self._config.rpc_pool:
            rtt = await self._probe_endpoint(ep)
            self._probes[ep.url].record(rtt)
            results.append((ep, rtt))
            logger.info("RPC probe  %-30s  RTT=%.1f ms  tier=%s", ep.label, rtt, ep.tier.name)

        results.sort(key=lambda r: (r[0].tier.value, r[1]))
        self._ranked = [r[0] for r in results]
        logger.info("RPC ranking established: %s", [e.label for e in self._ranked])

    async def _probe_endpoint(self, ep: RPCEndpoint) -> float:
        """
        Measure round-trip time to a single endpoint via getSlot.

        Returns RTT in milliseconds. On failure returns a large penalty value
        so the endpoint sinks to the bottom of the ranking.
        """
        try:
            # Use aiohttp or solana-py async client in production.
            # Stub: simulate probe with timing.
            t0 = time.monotonic()
            # In production:
            #   async with aiohttp.ClientSession() as session:
            #       payload = {"jsonrpc":"2.0","id":1,"method":"getSlot"}
            #       async with session.post(ep.url, json=payload) as resp:
            #           await resp.json()
            await asyncio.sleep(0.01)  # placeholder
            rtt = (time.monotonic() - t0) * 1000
            return rtt
        except Exception as exc:
            logger.warning("Probe failed for %s: %s", ep.label, exc)
            return 9999.0

    def best_endpoint(self) -> RPCEndpoint:
        """Return the current best-ranked endpoint."""
        if not self._ranked:
            return self._config.active_rpc()
        return self._ranked[0]

    def bind_blockhash(self, blockhash: str, endpoint: RPCEndpoint) -> None:
        """Pin subsequent txn submissions to the node that served this blockhash."""
        self._sticky_blockhash = blockhash
        self._sticky_endpoint = endpoint
        logger.debug("Sticky session: blockhash=%s -> %s", blockhash[:12], endpoint.label)

    def endpoint_for_submit(self) -> RPCEndpoint:
        """Get the endpoint to use for transaction submission."""
        if self._sticky_endpoint is not None:
            return self._sticky_endpoint
        return self.best_endpoint()

    async def subscribe_slots(self, callback: Callable[[int], Any]) -> None:
        """
        Open a WebSocket subscription for new slots.

        Each new slot fires `callback(slot_number)` which drives the
        main tick loop.
        """
        ep = self.best_endpoint()
        if not ep.ws_url:
            logger.warning("No WebSocket URL for %s – falling back to polling", ep.label)
            return

        logger.info("Subscribing to slot updates via %s", ep.ws_url)
        # Production: use websockets library
        # async with websockets.connect(ep.ws_url) as ws:
        #     await ws.send(json.dumps({
        #         "jsonrpc": "2.0", "id": 1,
        #         "method": "slotSubscribe"
        #     }))
        #     while self._running:
        #         msg = json.loads(await ws.recv())
        #         slot = msg["params"]["result"]["slot"]
        #         await callback(slot)

    async def subscribe_account(
        self, pubkey: str, callback: Callable[[dict], Any]
    ) -> None:
        """Subscribe to account data changes (e.g. Meteora pool state)."""
        ep = self.best_endpoint()
        logger.info("Account subscription: %s via %s", pubkey[:12], ep.label)
        # Production: accountSubscribe over WS

    async def shutdown(self) -> None:
        """Gracefully close all connections and subscriptions."""
        self._running = False
        for sub_id, sub in self._ws_subscriptions.items():
            logger.info("Closing subscription %s", sub_id)
        self._ws_subscriptions.clear()
