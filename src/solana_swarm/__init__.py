"""
SolanaSwarm: Hedge-fund grade HFT terminal for Solana/Meteora DLMM.

Architecture:
  integrations/  - Solana RPC, Meteora DLMM, wallet adapters
  math/          - Performance analytics (IL, ROI, slippage forecasting)
  agents/        - RL + Swarm intelligence trading agents
  dashboard/     - Terminal UI command center
  core/          - Orchestration, event bus, state management
  config/        - Runtime configuration and constants
"""

__version__ = "0.1.0"
