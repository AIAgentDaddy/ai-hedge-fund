"""
SolanaSwarm Terminal Dashboard – Command Center UI.

Layout (Rich-based terminal UI):

┌─────────────────────────────────────────────────────────────────────┐
│  SOLANA SWARM v0.1.0                          [RPC: Helius 42ms]   │
│  Wallet: 7xKx...3Fp2    SOL: 12.45 ($2,986)  Total: $14,230      │
├──────────────────────────────┬──────────────────────────────────────┤
│  PORTFOLIO HEALTH            │  ACTIVE BINS HEATMAP                │
│  ┌──────────────────────┐    │  ···▓▓▓▓████▓▓▓···                  │
│  │ PnL: +$234 (+1.6%)   │   │  Bin 8388600─8388616                │
│  │ IL:  -$45 (-0.3%)    │   │  Active: 8388608  Price: $148.23    │
│  │ Fees: +$89           │   │  Concentration: 72%                 │
│  │ Net:  +$278          │   │  Asymmetry: 1.12                    │
│  │ Sharpe: 2.1          │   │                                     │
│  └──────────────────────┘    │                                     │
├──────────────────────────────┼──────────────────────────────────────┤
│  SWARM CONSENSUS             │  LIVE TRANSACTION FEED              │
│  ┌──────────────────────┐    │  12:34:05 BUY  0.5 SOL @ $148.20   │
│  │ Decision: BUY 0.65   │   │  12:33:58 SELL 0.2 SOL @ $148.35   │
│  │ Liquidity: BUY  0.7  │   │  12:33:41 HOLD (low conviction)    │
│  │ Momentum:  BUY  0.5  │   │  12:33:22 BUY  0.3 SOL @ $148.10   │
│  │ Volatility:HOLD 0.3  │   │  12:33:05 🐋 WHALE +$125k bin 608  │
│  │ Sentiment: BUY  0.4  │   │                                     │
│  │ Arb:       HOLD 0.1  │   │                                     │
│  └──────────────────────┘    │                                     │
├──────────────────────────────┴──────────────────────────────────────┤
│  CONTROLS: [P]ause  [R]efresh  [S]ettings  [Q]uit                 │
└─────────────────────────────────────────────────────────────────────┘

Implemented with Rich library for cross-platform terminal rendering
with live updates at configurable refresh rates.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rich.align import Align
from rich.columns import Columns
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from solana_swarm.agents.base import AgentSignal, Signal
from solana_swarm.agents.swarm_coordinator import SwarmDecision
from solana_swarm.integrations.meteora_dlmm import PoolState
from solana_swarm.integrations.wallet import WalletState
from solana_swarm.math.performance import ILResult, ROIMetrics


@dataclass
class DashboardState:
    """Aggregated state for a single dashboard render frame."""

    wallet: Optional[WalletState] = None
    pool: Optional[PoolState] = None
    decision: Optional[SwarmDecision] = None
    il: Optional[ILResult] = None
    roi: Optional[ROIMetrics] = None
    rpc_label: str = ""
    rpc_latency_ms: float = 0.0
    tx_feed: List[str] = field(default_factory=list)
    agent_weights: Dict[str, float] = field(default_factory=dict)


class TerminalDashboard:
    """
    Rich-based terminal UI for the SolanaSwarm trading terminal.

    Renders a multi-zone layout with live-updating panels.
    """

    def __init__(self, refresh_ms: int = 500) -> None:
        self._console = Console()
        self._refresh_interval = refresh_ms / 1000.0
        self._state = DashboardState()
        self._running = False
        self._live: Optional[Live] = None

    def update(self, state: DashboardState) -> None:
        """Push a new state snapshot for the next render cycle."""
        self._state = state

    # ------------------------------------------------------------------
    # Panel renderers
    # ------------------------------------------------------------------

    def _render_header(self) -> Panel:
        s = self._state
        wallet_short = s.wallet.pubkey[:4] + "..." + s.wallet.pubkey[-4:] if s.wallet else "N/A"
        sol_bal = f"{s.wallet.sol_balance:.2f}" if s.wallet else "0.00"
        sol_usd = f"${s.wallet.sol_value_usd:,.0f}" if s.wallet else "$0"
        total_usd = f"${s.wallet.total_value_usd:,.0f}" if s.wallet else "$0"
        rpc_info = f"[RPC: {s.rpc_label} {s.rpc_latency_ms:.0f}ms]"

        header = Text.assemble(
            ("SOLANA SWARM", "bold cyan"),
            " v0.1.0    ",
            f"Wallet: {wallet_short}    ",
            f"SOL: {sol_bal} ({sol_usd})    ",
            f"Total: {total_usd}    ",
            (rpc_info, "green" if s.rpc_latency_ms < 100 else "yellow"),
        )
        return Panel(header, style="bold white on dark_blue")

    def _render_portfolio(self) -> Panel:
        s = self._state
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("metric", style="cyan", width=12)
        table.add_column("value", style="white", width=20)

        if s.il:
            pnl_color = "green" if s.il.net_pnl_usd >= 0 else "red"
            table.add_row("PnL", f"[{pnl_color}]${s.il.net_pnl_usd:+,.2f}[/]")
            table.add_row("IL", f"[red]${s.il.il_usd:+,.2f} ({s.il.il_percentage:+.1f}%)[/]")
            table.add_row("Fees", f"[green]+${s.il.fee_compensation_usd:,.2f}[/]")
            table.add_row("HODL Value", f"${s.il.hodl_value_usd:,.2f}")
            table.add_row("Pool Value", f"${s.il.pool_value_usd:,.2f}")
            table.add_row("In Range", "[green]YES[/]" if s.il.is_in_range else "[red]NO[/]")

        if s.roi:
            table.add_row("ROI", f"{s.roi.total_return_pct:+.2f}%")
            table.add_row("APR", f"{s.roi.annualized_return_pct:+.1f}%")
            table.add_row("Fee APR", f"{s.roi.fee_apr_pct:.1f}%")
            table.add_row("Fee/IL", f"{s.roi.fee_to_il_ratio:.2f}x")
            table.add_row("Sharpe", f"{s.roi.daily_fee_rate:.2f}")

        return Panel(table, title="PORTFOLIO HEALTH", border_style="cyan")

    def _render_bins_heatmap(self) -> Panel:
        s = self._state
        if not s.pool or not s.pool.bins:
            return Panel("No pool data", title="ACTIVE BINS", border_style="magenta")

        depth = s.pool.liquidity_depth_around_active
        max_liq = max(depth.values()) if depth.values() else 1

        # Render a text-based heatmap
        heatmap_chars = []
        for offset in range(-10, 11):
            key = f"{offset:+d}"
            liq = depth.get(key, 0)
            ratio = liq / max_liq if max_liq > 0 else 0

            if ratio > 0.8:
                char = "[bold white on red]#[/]"
            elif ratio > 0.5:
                char = "[bold yellow]@[/]"
            elif ratio > 0.2:
                char = "[green]o[/]"
            elif ratio > 0:
                char = "[dim].[/]"
            else:
                char = " "

            if offset == 0:
                char = "[bold white on blue]X[/]"  # active bin marker

            heatmap_chars.append(char)

        heatmap_line = "".join(heatmap_chars)

        info = Text.assemble(
            heatmap_line, "\n",
            f"Active Bin: {s.pool.active_bin_id}  ",
            f"Price: ${s.pool.active_price:,.4f}\n",
            f"Concentration: {s.pool.concentration_ratio:.0%}  ",
            f"TVL: ${s.pool.total_tvl_usd:,.0f}\n",
            f"Vol 24h: ${s.pool.volume_24h_usd:,.0f}  ",
            f"Fees 24h: ${s.pool.fees_24h_usd:,.0f}",
        )

        return Panel(info, title="ACTIVE BINS HEATMAP", border_style="magenta")

    def _render_swarm(self) -> Panel:
        s = self._state
        table = Table(show_header=True, box=None, padding=(0, 1))
        table.add_column("Agent", style="cyan", width=12)
        table.add_column("Signal", width=10)
        table.add_column("Conf", width=6)
        table.add_column("Wt", width=5)

        if s.decision:
            for sig in s.decision.agent_signals:
                sig_color = {
                    Signal.STRONG_BUY: "bold green",
                    Signal.BUY: "green",
                    Signal.HOLD: "yellow",
                    Signal.SELL: "red",
                    Signal.STRONG_SELL: "bold red",
                }.get(sig.signal, "white")

                wt = s.agent_weights.get(sig.agent_id, 1.0)
                table.add_row(
                    sig.agent_type,
                    f"[{sig_color}]{sig.signal.value}[/]",
                    f"{sig.confidence:.0%}",
                    f"{wt:.1f}",
                )

            # Consensus line
            d = s.decision
            dec_color = "green" if d.action == "buy" else ("red" if d.action == "sell" else "yellow")
            table.add_row("", "", "", "")
            table.add_row(
                "[bold]CONSENSUS[/]",
                f"[bold {dec_color}]{d.action.upper()}[/]",
                f"{d.conviction:.0%}",
                f"{d.consensus_score:+.2f}",
            )

        return Panel(table, title="SWARM CONSENSUS", border_style="green")

    def _render_tx_feed(self) -> Panel:
        s = self._state
        lines = s.tx_feed[-10:] if s.tx_feed else ["No transactions yet"]
        feed_text = "\n".join(lines)
        return Panel(feed_text, title="LIVE TRANSACTION FEED", border_style="yellow")

    def _render_controls(self) -> Panel:
        controls = Text.assemble(
            ("[P]", "bold cyan"), "ause  ",
            ("[R]", "bold cyan"), "efresh  ",
            ("[S]", "bold cyan"), "ettings  ",
            ("[Q]", "bold cyan"), "uit",
        )
        return Panel(Align.center(controls), style="dim")

    # ------------------------------------------------------------------
    # Layout composition
    # ------------------------------------------------------------------

    def render(self) -> Layout:
        """Compose the full dashboard layout."""
        layout = Layout()

        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body", ratio=1),
            Layout(name="footer", size=3),
        )

        layout["body"].split_row(
            Layout(name="left", ratio=1),
            Layout(name="right", ratio=1),
        )

        layout["left"].split_column(
            Layout(name="portfolio", ratio=1),
            Layout(name="swarm", ratio=1),
        )

        layout["right"].split_column(
            Layout(name="bins", ratio=1),
            Layout(name="txfeed", ratio=1),
        )

        layout["header"].update(self._render_header())
        layout["portfolio"].update(self._render_portfolio())
        layout["swarm"].update(self._render_swarm())
        layout["bins"].update(self._render_bins_heatmap())
        layout["txfeed"].update(self._render_tx_feed())
        layout["footer"].update(self._render_controls())

        return layout

    async def run(self) -> None:
        """Start the live dashboard render loop."""
        self._running = True
        with Live(
            self.render(),
            console=self._console,
            refresh_per_second=int(1 / self._refresh_interval),
            screen=True,
        ) as live:
            self._live = live
            while self._running:
                live.update(self.render())
                await asyncio.sleep(self._refresh_interval)

    def stop(self) -> None:
        """Stop the render loop."""
        self._running = False
