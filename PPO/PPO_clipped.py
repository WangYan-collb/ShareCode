"""Backward-compatible import wrapper.

The active implementation is `ppo_beta_transformer.py`.
"""

try:
    from .ppo_beta_transformer import ActorCritic, PPO, RolloutBuffer, device
except ImportError:
    from ppo_beta_transformer import ActorCritic, PPO, RolloutBuffer, device

__all__ = ["ActorCritic", "PPO", "RolloutBuffer", "device"]
