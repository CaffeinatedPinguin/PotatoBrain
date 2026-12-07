"""Actor-critic RL over the GRU policy (PyTorch, train image only)."""

from __future__ import annotations

import numpy as np
import torch

from training import init, model

HIDDEN = model.HIDDEN
INPUTS = 6
OUTPUTS = 4

class ActorCritic(torch.nn.Module):
    """The policy GRU plus a zero-initialised ``Linear(hidden, 1)`` value head."""

    def __init__(self, weights: dict) -> None:
        super().__init__()
        self.net = model.from_weights(weights)
        self.value = torch.nn.Linear(self.net.gru.hidden_size, 1)
        torch.nn.init.zeros_(self.value.weight)
        torch.nn.init.zeros_(self.value.bias)

    def policy_weights(self) -> dict:
        return model.to_weights(self.net)

def make_net(seed: int, inputs: int = INPUTS, outputs: int = OUTPUTS,
             hidden: int = HIDDEN) -> ActorCritic:
    """Actor-critic from ``init_weights(seed, inputs, outputs, hidden)``."""
    return ActorCritic(init.init_weights(seed, inputs, outputs, hidden))

def _tensor(x) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32))

def _forward(net: ActorCritic, x: torch.Tensor):
    """One GRU step per tick for the whole batch; logits and values ``(T, B, *)``."""
    ticks, batch, _ = x.shape
    hidden = torch.zeros(1, batch, net.net.gru.hidden_size, dtype=x.dtype)
    logits, values = [], []
    for tick in range(ticks):
        output, hidden = net.net.gru(x[tick : tick + 1], hidden)
        logits.append(net.net.linear(output[0]))
        values.append(net.value(output[0]).squeeze(-1))
    return torch.stack(logits), torch.stack(values)

def _sequence(net: ActorCritic, x: torch.Tensor):
    """The same values from one call over the whole sequence, for updates and evaluation.

    Observations are already recorded there, so no per-tick loop is needed; it would only
    overstate the cost of learning. ``rollout`` keeps stepping tick by tick, like a closed loop.
    """
    output, _ = net.net.gru(x)
    return net.net.linear(output), net.value(output).squeeze(-1)

def rollout(net: ActorCritic, x, generator: torch.Generator | None = None) -> np.ndarray:
    """Sample one action per tick and episode without gradients; ``(T, B)`` int64."""
    net.eval()
    with torch.no_grad():
        logits, _ = _forward(net, _tensor(x))
        probs = torch.softmax(logits, dim=-1).reshape(-1, OUTPUTS)
        actions = torch.multinomial(probs, 1, generator=generator).reshape(logits.shape[:2])
    return actions.numpy().astype(np.int64)

def greedy(net: ActorCritic, x) -> tuple[np.ndarray, float]:
    """Argmax actions ``(T, B)`` and the mean entropy of the same forward pass."""
    net.eval()
    with torch.no_grad():
        logits, _ = _sequence(net, _tensor(x))
        log_probs = torch.log_softmax(logits, dim=-1)
        mean_entropy = float(-(log_probs.exp() * log_probs).sum(-1).mean())
    return logits.argmax(-1).numpy().astype(np.int64), mean_entropy

def returns(rewards, ticks: int, gamma: float = 0.99) -> torch.Tensor:
    """Discounted returns ``(ticks, B)``: ``gamma ** (ticks - 1 - tick) * r``.

    ``rewards`` may be ``(B,)`` or ``(ticks, B)``; a one-dimensional batch broadcasts over ticks.
    """
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    discounts = torch.tensor(
        [gamma ** (ticks - 1 - tick) for tick in range(ticks)], dtype=torch.float32
    ).unsqueeze(1)
    return discounts * rewards


def update(net, optimizer, x, actions, rewards, gamma=0.99, entropy=0.01, value_coef=0.5):
    """One actor-critic step; returns ``(loss, mean entropy)``.

    The reward arrives at the end, so every tick's return is ``G_t = gamma ** (T-1-t) * r``.
    """
    net.train()
    inputs = _tensor(x)
    actions = torch.as_tensor(np.ascontiguousarray(actions, dtype=np.int64))
    rewards = torch.as_tensor(np.ascontiguousarray(rewards, dtype=np.float32))
    ticks = inputs.shape[0]
    discounted = returns(rewards, ticks, gamma)
    logits, values = _sequence(net, inputs)
    log_probs = torch.log_softmax(logits, dim=-1)
    chosen = log_probs.gather(2, actions.unsqueeze(-1)).squeeze(-1)
    policy_loss = -(chosen * (discounted - values).detach()).mean()
    value_loss = ((values - discounted) ** 2).mean()
    mean_entropy = -(log_probs.exp() * log_probs).sum(-1).mean()
    loss = policy_loss + value_coef * value_loss - entropy * mean_entropy
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item()), float(mean_entropy.item())
