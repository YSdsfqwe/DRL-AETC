"""
baselines.py
============

This module contains a collection of simple baseline policies for
multi‑robot consensus control.  These baselines serve as reference
algorithms against which the DRL‑AETC framework can be compared.  They
are intentionally simplistic so that their behaviour is easy to
interpret and implement.

Policies provided include:

* **PeriodicPolicy** – Always communicates and updates control at every
  time step.  The control law uses proportional feedback relative to
  the global mean state.
* **StaticEventTriggerPolicy** – Uses a fixed trigger threshold to
  decide whether a robot communicates.  It employs the same
  proportional control law as the periodic policy.
* **DynamicEventTriggerPolicy** – Adjusts the trigger threshold
  dynamically based on the current consensus error of each agent.  A
  larger error leads to a lower threshold (more likely to trigger).
* **MADDPGPolicy** – A placeholder multi‑agent DDPG policy without
  event triggering.  It always communicates and relies on a simple
  neural network controller; the network weights are not trained in
  this example.  This implementation serves as a scaffold for
  integrating more sophisticated RL baselines if desired.

Each policy exposes a single method ``act`` that produces binary
triggers and continuous control actions given the current environment
state.  The return signature matches that expected by the training and
evaluation scripts.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


class BasePolicy:
    """Abstract base class for baseline policies."""

    def __init__(self, state_dims: List[int], control_dims: List[int]) -> None:
        self.state_dims = state_dims
        self.control_dims = control_dims
        self.num_agents = len(state_dims)

    def act(
        self,
        state: np.ndarray,
        last_comm_state: np.ndarray,
        prev_action: np.ndarray,
        step_num: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute triggers and control actions.

        Must be overridden by subclasses.
        """
        raise NotImplementedError


class PeriodicPolicy(BasePolicy):
    """Always trigger communication and apply proportional consensus control."""

    def __init__(self, state_dims: List[int], control_dims: List[int], k: float = 1.0) -> None:
        super().__init__(state_dims, control_dims)
        self.k = k

    def act(
        self,
        state: np.ndarray,
        last_comm_state: np.ndarray,
        prev_action: np.ndarray,
        step_num: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Always trigger for every agent
        triggers = np.ones(self.num_agents, dtype=np.float32)
        # Compute global mean state for consensus error
        mean_state = np.zeros_like(state)
        # For each dimension use only those agents that have that dimension
        for i in range(self.num_agents):
            dim = self.state_dims[i]
            mean_state[i, :dim] = state[i, :dim]
        # Compute per‑dimension mean across all agents that share that dimension
        for d in range(np.max(self.state_dims)):
            # Find agents with at least (d+1) dimensions
            idx = [i for i, dim in enumerate(self.state_dims) if dim > d]
            if idx:
                mean_val = np.mean(state[idx, d])
                mean_state[idx, d] = mean_val
        # Proportional control input: u = −k * (x − mean_x)
        actions = np.zeros((self.num_agents, np.max(self.control_dims)), dtype=np.float32)
        for i in range(self.num_agents):
            dim = self.state_dims[i]
            ctrl_dim = self.control_dims[i]
            error = state[i, :dim] - mean_state[i, :dim]
            u = -self.k * error
            # Pad to max control dimension
            actions[i, :ctrl_dim] = u
            if ctrl_dim < actions.shape[1]:
                actions[i, ctrl_dim :] = 0.0
        return triggers, actions


class StaticEventTriggerPolicy(BasePolicy):
    """Event‑triggered policy with a constant threshold."""

    def __init__(
        self,
        state_dims: List[int],
        control_dims: List[int],
        sigma: float = 0.1,
        k: float = 1.0,
    ) -> None:
        super().__init__(state_dims, control_dims)
        self.sigma = sigma
        self.k = k

    def act(
        self,
        state: np.ndarray,
        last_comm_state: np.ndarray,
        prev_action: np.ndarray,
        step_num: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        triggers = np.zeros(self.num_agents, dtype=np.float32)
        actions = np.zeros((self.num_agents, np.max(self.control_dims)), dtype=np.float32)
        # Compute global mean state as in periodic policy
        mean_state = np.zeros_like(state)
        for i in range(self.num_agents):
            dim = self.state_dims[i]
            mean_state[i, :dim] = state[i, :dim]
        for d in range(np.max(self.state_dims)):
            idx = [i for i, dim in enumerate(self.state_dims) if dim > d]
            if idx:
                mean_val = np.mean(state[idx, d])
                mean_state[idx, d] = mean_val
        # For each agent decide whether to trigger based on state error
        for i in range(self.num_agents):
            dim = self.state_dims[i]
            ctrl_dim = self.control_dims[i]
            # Compute relative error between current and last communicated state
            err = np.linalg.norm(
                state[i, :dim] - last_comm_state[i, :dim], ord=2
            )
            norm = np.linalg.norm(state[i, :dim], ord=2) + 1e-8
            if err / norm >= self.sigma:
                triggers[i] = 1.0
            # Control law (if triggered) uses current state; otherwise reuse prev_action
            if triggers[i] >= 0.5:
                error = state[i, :dim] - mean_state[i, :dim]
                u = -self.k * error
                actions[i, :ctrl_dim] = u
            else:
                actions[i, :ctrl_dim] = prev_action[i, :ctrl_dim]
            if ctrl_dim < actions.shape[1]:
                actions[i, ctrl_dim :] = 0.0
        return triggers, actions


class DynamicEventTriggerPolicy(BasePolicy):
    """Event‑triggered policy with a dynamic threshold based on error magnitude."""

    def __init__(
        self,
        state_dims: List[int],
        control_dims: List[int],
        base_sigma: float = 0.05,
        max_sigma: float = 0.5,
        k: float = 1.0,
    ) -> None:
        super().__init__(state_dims, control_dims)
        self.base_sigma = base_sigma
        self.max_sigma = max_sigma
        self.k = k

    def act(
        self,
        state: np.ndarray,
        last_comm_state: np.ndarray,
        prev_action: np.ndarray,
        step_num: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        triggers = np.zeros(self.num_agents, dtype=np.float32)
        actions = np.zeros((self.num_agents, np.max(self.control_dims)), dtype=np.float32)
        # Compute global mean state
        mean_state = np.zeros_like(state)
        for i in range(self.num_agents):
            dim = self.state_dims[i]
            mean_state[i, :dim] = state[i, :dim]
        for d in range(np.max(self.state_dims)):
            idx = [i for i, dim in enumerate(self.state_dims) if dim > d]
            if idx:
                mean_val = np.mean(state[idx, d])
                mean_state[idx, d] = mean_val
        # For each agent compute dynamic threshold and decide trigger
        for i in range(self.num_agents):
            dim = self.state_dims[i]
            ctrl_dim = self.control_dims[i]
            err = np.linalg.norm(state[i, :dim] - last_comm_state[i, :dim], ord=2)
            norm = np.linalg.norm(state[i, :dim], ord=2) + 1e-8
            # Scale threshold inversely with relative error: larger error -> smaller threshold
            rel_err = err / norm
            sigma = self.base_sigma + (1 - rel_err) * (self.max_sigma - self.base_sigma)
            sigma = np.clip(sigma, self.base_sigma, self.max_sigma)
            if rel_err >= sigma:
                triggers[i] = 1.0
            # Compute control
            if triggers[i] >= 0.5:
                error = state[i, :dim] - mean_state[i, :dim]
                u = -self.k * error
                actions[i, :ctrl_dim] = u
            else:
                actions[i, :ctrl_dim] = prev_action[i, :ctrl_dim]
            if ctrl_dim < actions.shape[1]:
                actions[i, ctrl_dim :] = 0.0
        return triggers, actions


class MADDPGPolicy(BasePolicy):
    """Simplified MADDPG policy skeleton.

    This baseline uses a fixed random linear controller to produce
    control actions for each agent and communicates at every step.  In
    practice MADDPG involves learning neural network policies for
    continuous control, but implementing a full multi‑agent RL
    algorithm is beyond the scope of this repository.  This class
    serves as a placeholder that can be replaced by a proper
    implementation if desired.
    """

    def __init__(self, state_dims: List[int], control_dims: List[int], seed: int = 0) -> None:
        super().__init__(state_dims, control_dims)
        rng = np.random.default_rng(seed)
        # Create random linear weights for each agent mapping state to control
        self.weights: List[np.ndarray] = []
        for dim, ctrl_dim in zip(state_dims, control_dims):
            w = rng.normal(loc=0.0, scale=0.5, size=(ctrl_dim, dim))
            self.weights.append(w.astype(np.float32))

    def act(
        self,
        state: np.ndarray,
        last_comm_state: np.ndarray,
        prev_action: np.ndarray,
        step_num: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        triggers = np.ones(self.num_agents, dtype=np.float32)
        actions = np.zeros((self.num_agents, np.max(self.control_dims)), dtype=np.float32)
        for i in range(self.num_agents):
            dim = self.state_dims[i]
            ctrl_dim = self.control_dims[i]
            u = self.weights[i] @ state[i, :dim]
            # Clip control to [-1, 1]
            u = np.clip(u, -1.0, 1.0)
            actions[i, :ctrl_dim] = u
            if ctrl_dim < actions.shape[1]:
                actions[i, ctrl_dim :] = 0.0
        return triggers, actions


__all__ = [
    "BasePolicy",
    "PeriodicPolicy",
    "StaticEventTriggerPolicy",
    "DynamicEventTriggerPolicy",
    "MADDPGPolicy",
]