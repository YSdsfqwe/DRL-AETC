"""
utils.py
========

Utility functions for the DRL‑AETC project.  These helpers simplify
common tasks such as converting adjacency matrices to PyTorch tensors,
generating communication graphs, computing metrics and saving/loading
datasets.  They are not strictly necessary but encapsulate repeated
code used in the training and evaluation scripts.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


def adjacency_to_torch(adj: np.ndarray) -> torch.Tensor:
    """Convert a NumPy adjacency matrix to a PyTorch tensor.

    The returned tensor has shape ``(1, N, N)`` and dtype float32.
    A batch dimension of 1 is added for compatibility with batched
    graph operations in the models.
    """
    return torch.from_numpy(adj).unsqueeze(0).float()


def state_to_torch(state: np.ndarray) -> torch.Tensor:
    """Convert a NumPy state array to a PyTorch tensor.

    Assumes ``state`` has shape ``(N, max_state_dim)`` and converts it
    to a batched tensor of shape ``(1, N, max_state_dim)``.
    """
    return torch.from_numpy(state).unsqueeze(0).float()


def actions_to_numpy(actions: torch.Tensor) -> np.ndarray:
    """Convert a PyTorch action tensor to a NumPy array.

    Assumes ``actions`` has shape ``(1, N, max_control_dim)`` and
    returns an array of shape ``(N, max_control_dim)``.
    """
    return actions.squeeze(0).detach().cpu().numpy().copy()


def compute_metrics(metrics_list: list) -> dict:
    """Aggregate a list of per‑step metric dictionaries.

    Parameters
    ----------
    metrics_list: list of dict
        Each entry corresponds to one time step and contains keys such
        as ``"ce"``, ``"comm"``, and ``"energy"``.

    Returns
    -------
    dict
        Dictionary with the mean values of each metric over all steps.
    """
    agg = {}
    if not metrics_list:
        return agg
    keys = metrics_list[0].keys()
    for k in keys:
        agg[k] = float(np.mean([m[k] for m in metrics_list]))
    return agg


__all__ = [
    "adjacency_to_torch",
    "state_to_torch",
    "actions_to_numpy",
    "compute_metrics",
]