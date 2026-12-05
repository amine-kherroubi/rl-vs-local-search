"""Pairwise actor-critic policy for position-choosing Masked PPO."""

import math
from functools import partial

import torch
from sb3_contrib.common.maskable.distributions import (
    MaskableCategorical,
    MaskableDistribution,
)
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.type_aliases import Schedule
from torch import nn

from tsp_rl.position_env import build_action_table


class _PairwiseExtractor(nn.Module):
    """Encode tour-ordered nodes and score (operator, first, second) pairs."""

    def __init__(self, max_size: int, node_dim: int = 32, pair_dim: int = 16):
        super().__init__()
        self.max_size = max_size
        self.latent_dim_pi = 1
        self.latent_dim_vf = node_dim
        op_ids, firsts, seconds = build_action_table(max_size)
        self.register_buffer("op_ids", torch.as_tensor(op_ids, dtype=torch.long))
        self.register_buffer("firsts", torch.as_tensor(firsts, dtype=torch.long))
        self.register_buffer("seconds", torch.as_tensor(seconds, dtype=torch.long))
        self.op_slices: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        for op in range(3):
            mask = op_ids == op
            self.register_buffer(
                f"first_{op}", torch.as_tensor(firsts[mask], dtype=torch.long)
            )
            self.register_buffer(
                f"second_{op}", torch.as_tensor(seconds[mask], dtype=torch.long)
            )

        # Per-node input: 5 tour-node features + 3 episode globals.
        self.node_encoder = nn.Sequential(
            nn.Linear(8, node_dim),
            nn.Tanh(),
            nn.Linear(node_dim, node_dim),
            nn.Tanh(),
        )
        self.context_refine = nn.Sequential(
            nn.Linear(2 * node_dim, node_dim),
            nn.Tanh(),
        )
        self.query_heads = nn.ModuleList(
            [nn.Linear(node_dim, pair_dim) for _ in range(3)]
        )
        self.key_heads = nn.ModuleList(
            [nn.Linear(node_dim, pair_dim) for _ in range(3)]
        )
        self.op_bias = nn.Parameter(torch.zeros(3))
        self.dist_weight = nn.Parameter(torch.zeros(3))
        self.value_mlp = nn.Sequential(
            nn.Linear(node_dim, node_dim),
            nn.Tanh(),
        )
        self.scale = math.sqrt(pair_dim)

    def _encode(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = features.shape[0]
        nodes = features[:, : 5 * self.max_size].view(batch, self.max_size, 5)
        globals_vec = features[:, 5 * self.max_size :]
        valid = nodes[:, :, 4:5]
        expanded = torch.cat(
            [nodes, globals_vec.unsqueeze(1).expand(-1, self.max_size, -1)], dim=-1
        )
        hidden = self.node_encoder(expanded) * valid
        denom = valid.sum(dim=1).clamp(min=1.0)
        pooled = hidden.sum(dim=1) / denom
        refined = (
            self.context_refine(
                torch.cat([hidden, pooled.unsqueeze(1).expand_as(hidden)], dim=-1)
            )
            * valid
        )
        return refined, nodes[:, :, :2], pooled

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        """Compute action logits for all canonical (operator, first, second) actions."""
        refined, coords, _ = self._encode(features)
        pairwise_dist = torch.cdist(coords, coords, p=2.0)
        logits_parts = []
        for op in range(3):
            q = self.query_heads[op](refined)
            k = self.key_heads[op](refined)
            matrix = (
                torch.einsum("bik,bjk->bij", q, k) / self.scale
                + self.op_bias[op]
                + self.dist_weight[op] * pairwise_dist
            )
            idx_first = getattr(self, f"first_{op}")
            idx_second = getattr(self, f"second_{op}")
            logits_parts.append(matrix[:, idx_first, idx_second])
        return torch.cat(logits_parts, dim=1)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        """Compute critic latent vector from pooled node representations."""
        _, _, pooled = self._encode(features)
        return self.value_mlp(pooled)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (action_logits, critic_latent) for SB3 ActorCritic flow."""
        return self.forward_actor(features), self.forward_critic(features)


class PairwisePositionPolicy(MaskableActorCriticPolicy):
    """Maskable policy scoring candidate (operator, i, j) moves via node pairs."""

    def _build_mlp_extractor(self) -> None:
        obs_dim = self.observation_space.shape[0]
        if (obs_dim - 3) % 5 != 0:
            raise ValueError(f"Unexpected observation size: {obs_dim}")
        max_size = (obs_dim - 3) // 5
        self.mlp_extractor = _PairwiseExtractor(max_size)

    def _build(self, lr_schedule: Schedule) -> None:
        self._build_mlp_extractor()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        if self.ortho_init:
            for module, gain in (
                (self.features_extractor, math.sqrt(2)),
                (self.mlp_extractor, math.sqrt(2)),
                (self.value_net, 1.0),
            ):
                module.apply(partial(self.init_weights, gain=gain))
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    def _get_action_dist_from_latent(
        self, latent_pi: torch.Tensor
    ) -> MaskableDistribution:
        if not torch.isfinite(latent_pi).all():
            raise ValueError("Policy produced non-finite action logits")
        # 4850-way float32 softmax can drift slightly beyond PyTorch's 1e-6 Simplex check.
        self.action_dist.distribution = MaskableCategorical(
            logits=latent_pi.view(-1, self.action_dist.action_dim),
            validate_args=False,
        )
        return self.action_dist
