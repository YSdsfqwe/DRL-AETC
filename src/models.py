"""
models.py
=========

This module defines neural network architectures used in the DRL‑AETC
framework.  The core components include:

* **Heterogeneous Encoder**: Projects the states of agents of different
  types into a common latent space using type‑specific multilayer
  perceptrons and aggregates local information via graph convolution
  layers.  Although the original paper employs a graph attention
  mechanism, we implement a simpler GraphSAGE‑style aggregator for
  clarity and efficiency.  This design can easily be extended to true
  graph attention with multiple heads.
* **ActorNetwork**: Outputs both adaptive event‑trigger thresholds and
  control actions for each agent based on the latent representations
  computed by the encoder.  The network predicts a continuous
  triggering adjustment in [0,1] and a bounded control vector per
  agent.
* **CriticNetwork**: Estimates a global state‑action value (Q‑value) for
  a batch of joint states and actions.  It is used during training
  to compute the actor and critic losses following the DDPG
  algorithm.

These networks are implemented in PyTorch and designed to operate on
batched inputs for efficiency.
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphLayer(nn.Module):
    """Simple GraphSAGE‑style layer for aggregating neighbour features.

    Given input node features ``z`` of shape ``(B, N, D)`` and an
    adjacency matrix ``adj`` of shape ``(B, N, N)``, this layer
    computes updated features for each node by combining its own
    representation with the mean of its neighbours' representations.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.self_fc = nn.Linear(in_dim, out_dim)
        self.neigh_fc = nn.Linear(in_dim, out_dim)
        self.activation = nn.ELU()

    def forward(self, z: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # z: (B, N, D_in)
        # adj: (B, N, N)
        # Compute neighbour aggregate: mean over neighbours (including self)
        deg = adj.sum(dim=-1, keepdim=True) + 1e-8
        neigh_agg = torch.bmm(adj, z) / deg  # (B, N, D_in)
        h = self.self_fc(z) + self.neigh_fc(neigh_agg)
        return self.activation(h)


class HeteroEncoder(nn.Module):
    """Encode heterogeneous agent states into a shared latent space.

    Each agent type has its own embedding network to map its raw state
    vector to a latent representation of dimension ``latent_dim``.  A
    stack of graph layers then propagates information between
    neighbouring agents according to the communication graph.

    Parameters
    ----------
    agent_types: List[str]
        List of agent type names of length ``N`` for each agent in the
        environment.
    state_dims: List[int]
        List of state dimensions per agent corresponding to
        ``agent_types``.
    latent_dim: int, optional
        Dimension of the latent space for each agent.  Default is 128.
    num_layers: int, optional
        Number of graph layers to use after the initial embedding.
        Default is 3.
    """

    def __init__(
        self,
        agent_types: List[str],
        state_dims: List[int],
        latent_dim: int = 128,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        assert len(agent_types) == len(state_dims)
        self.num_agents = len(agent_types)
        self.latent_dim = latent_dim
        self.agent_types = agent_types
        self.state_dims = state_dims
        # Build type‑specific embedding networks.  We lazily initialise
        # networks for each unique type.
        unique_types = sorted(set(agent_types))
        self.embedders: nn.ModuleDict = nn.ModuleDict()
        for t in unique_types:
            # Determine the maximum input dimension among agents of this type
            # (useful if multiple agents share the same type but perhaps
            # have different state dimensionalities; here they are fixed).
            max_dim = max(
                [dim for at, dim in zip(agent_types, state_dims) if at == t]
            )
            self.embedders[t] = nn.Sequential(
                nn.Linear(max_dim, latent_dim),
                nn.ReLU(),
                nn.Linear(latent_dim, latent_dim),
                nn.ReLU(),
            )
        # Graph layers
        self.gnn_layers = nn.ModuleList([
            GraphLayer(latent_dim, latent_dim) for _ in range(num_layers)
        ])

    def forward(self, state: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Compute latent representations for all agents.

        Parameters
        ----------
        state: torch.Tensor
            Batched state tensor of shape ``(B, N, max_state_dim)``.  Only
            the first ``state_dims[i]`` entries of ``state[:, i, :]`` are
            used for agent ``i``.
        adj: torch.Tensor
            Batched adjacency matrix of shape ``(B, N, N)``.  Entries
            should be 1 for connected pairs and 0 otherwise.  Diagonal
            entries may be 1 to include self‑connections.

        Returns
        -------
        z: torch.Tensor
            Latent representations of shape ``(B, N, latent_dim)``.
        """
        batch_size = state.size(0)
        # Build initial latent tensor per agent by applying type‑specific
        # embedder to its state vector.  Each agent's state slice may
        # have fewer entries than ``max_state_dim``; extra entries are
        # assumed to be zeros.
        latent_list: List[torch.Tensor] = []
        for i, (agent_type, dim) in enumerate(zip(self.agent_types, self.state_dims)):
            s_i = state[:, i, :dim]  # (B, dim)
            # Pad to the expected input dimension of the embedder if
            # necessary.  The embedder was initialised with the maximum
            # dimension among all agents of this type.
            expected_dim = self.embedders[agent_type][0].in_features
            if dim < expected_dim:
                pad = expected_dim - dim
                s_i = F.pad(s_i, (0, pad))
            latent_i = self.embedders[agent_type](s_i)  # (B, latent_dim)
            latent_list.append(latent_i)
        # Stack along the agent dimension to obtain shape (B, N, latent_dim)
        z = torch.stack(latent_list, dim=1)
        # Propagate through graph layers
        for layer in self.gnn_layers:
            z = layer(z, adj)
        return z


class ActorNetwork(nn.Module):
    """Actor network outputting event triggers and control actions.

    The actor network operates on the latent representations produced by
    ``HeteroEncoder`` and the current adjacency matrix.  For each agent
    it computes a continuous trigger adjustment ``delta`` in [0,1] and
    a control vector of dimension ``max_control_dim``.  These outputs
    are later interpreted by the training loop to produce binary
    communication triggers and actual control commands.

    Parameters
    ----------
    latent_dim: int
        Dimension of each agent's latent representation.
    num_agents: int
        Number of agents in the environment.
    max_control_dim: int
        Maximum dimension of control input across all agents.  Control
        vectors for agents with smaller control dimensionality will
        ignore the excess entries.
    hidden_dim: int, optional
        Size of the hidden layer in the actor.  Default is 128.
    """

    def __init__(
        self,
        latent_dim: int,
        num_agents: int,
        max_control_dim: int,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_agents = num_agents
        self.max_control_dim = max_control_dim
        # Shared feedforward network applied to each agent's features
        input_dim = 2 * latent_dim  # latent + neighbour aggregate
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        # Separate heads for trigger adjustment and control output
        self.trigger_head = nn.Linear(hidden_dim, 1)
        self.control_head = nn.Linear(hidden_dim, max_control_dim)

    def forward(self, z: torch.Tensor, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute trigger adjustments and control actions for each agent.

        Parameters
        ----------
        z: torch.Tensor
            Latent node features of shape ``(B, N, latent_dim)``.
        adj: torch.Tensor
            Adjacency matrix of shape ``(B, N, N)``.

        Returns
        -------
        delta: torch.Tensor
            Continuous trigger adjustment values in [0,1] for each
            agent, shape ``(B, N)``.
        control: torch.Tensor
            Bounded control vectors for each agent, shape
            ``(B, N, max_control_dim)``.  Values lie in the range
            [-1,1] due to the ``tanh`` activation.
        """
        # Compute neighbour mean features
        deg = adj.sum(dim=-1, keepdim=True) + 1e-8
        neigh = torch.bmm(adj, z) / deg  # (B, N, latent_dim)
        # Concatenate self and neighbour features
        x = torch.cat([z, neigh], dim=-1)  # (B, N, 2*latent_dim)
        # Shared MLP
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        # Trigger adjustment in [0,1]
        delta = torch.sigmoid(self.trigger_head(h)).squeeze(-1)  # (B, N)
        # Control output in [-1,1]
        control = torch.tanh(self.control_head(h))  # (B, N, max_control_dim)
        return delta, control


class CriticNetwork(nn.Module):
    """Critic network estimating joint state–action values.

    The critic takes as input the concatenation of all agents' latent
    features and all control actions and outputs a scalar Q‑value per
    batch.  It is used in conjunction with the actor during training
    following the DDPG algorithm.

    Parameters
    ----------
    latent_dim: int
        Dimension of each agent's latent representation.
    num_agents: int
        Number of agents in the environment.
    max_control_dim: int
        Maximum control dimension across all agents.
    hidden_dim: int, optional
        Width of the hidden layers.  Default is 256.
    """

    def __init__(
        self,
        latent_dim: int,
        num_agents: int,
        max_control_dim: int,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        input_dim = num_agents * (latent_dim + max_control_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, z: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        """Evaluate the Q‑value of a batch of joint states and actions.

        Parameters
        ----------
        z: torch.Tensor
            Latent features of shape ``(B, N, latent_dim)``.
        control: torch.Tensor
            Control actions of shape ``(B, N, max_control_dim)``.

        Returns
        -------
        q: torch.Tensor
            Estimated Q‑values of shape ``(B,)``.
        """
        batch_size = z.size(0)
        x = torch.cat([z.view(batch_size, -1), control.view(batch_size, -1)], dim=-1)
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        q = self.fc3(h)
        return q.squeeze(-1)


__all__ = [
    "GraphLayer",
    "HeteroEncoder",
    "ActorNetwork",
    "CriticNetwork",
]