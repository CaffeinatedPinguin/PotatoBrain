"""PyTorch candidate trainer: the same interface as ``training.numpy_trainer``."""

from __future__ import annotations

import numpy as np
import torch

from training import model


class Trainer:
    """``training.model`` plus ``torch.optim.Adam``; loss is taken on the last tick."""

    def __init__(self, weights: dict, lr: float) -> None:
        self._net = model.from_weights(weights)
        self._net.train()
        self._optimizer = torch.optim.Adam(self._net.parameters(), lr=lr)

    def update(self, x, targets) -> float:
        inputs = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        target = torch.from_numpy(np.ascontiguousarray(targets, dtype=np.int64))
        logits, _ = self._net(inputs)
        loss = torch.nn.functional.cross_entropy(logits[-1], target)
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()
        return float(loss.item())

    def logits(self, x) -> np.ndarray:
        inputs = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        with torch.no_grad():
            logits, _ = self._net(inputs)
        return logits[-1].numpy()

    def weights(self) -> dict:
        return model.to_weights(self._net)
