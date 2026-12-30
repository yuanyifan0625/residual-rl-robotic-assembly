"""Build the six rlkit networks on the device selected by the entry point."""

from copy import deepcopy

import torch
from rlkit.torch import pytorch_util as ptu
from rlkit.torch.networks import ConcatMlp, TanhMlpPolicy
from rlkit.torch.td3.td3 import TD3Trainer


def make_actor(state_dim, action_dim, hidden_sizes):
    return TanhMlpPolicy(hidden_sizes=hidden_sizes, input_size=state_dim,
                         output_size=action_dim).to(ptu.device)


def make_trainer(state_dim, action_dim, hidden_sizes, **options):
    """Each critic scores a state and residual. Targets start as independent copies."""
    policy = make_actor(state_dim, action_dim, hidden_sizes)
    q1, q2 = [
        ConcatMlp(hidden_sizes=hidden_sizes, input_size=state_dim + action_dim,
                  output_size=1).to(ptu.device)
        for _ in range(2)
    ]
    trainer = TD3Trainer(
        policy=policy, qf1=q1, qf2=q2,
        target_policy=deepcopy(policy), target_qf1=deepcopy(q1), target_qf2=deepcopy(q2),
        **options,
    )
    return trainer


@torch.no_grad()
def predict(pi, state):
    inputs = torch.as_tensor(state, device=ptu.device).unsqueeze(0)
    action = pi(inputs)[0]
    assert action.device == ptu.device and torch.isfinite(action).all()
    return action.cpu().numpy()
