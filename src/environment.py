"""
environment.py
================

This module defines a simplified heterogeneous multi‑robot simulation environment
used for training and evaluating the DRL‑AETC framework.  The environment
implements three experimental scenarios based on the description from the
original paper: scenarios A, B and C with different robot populations,
communication topologies and task objectives.  The goal of each episode is
for all robots to reach consensus on a common state while minimising
communication and control effort.  Although this environment abstracts away
physical dynamics, it captures the essential ingredients required to test
learning‑based event triggering and control algorithms.

Key features:

* Heterogeneous agent types (UGV, UAV and Arm) with different state
  dimensions.
* Configurable communication topologies: ring, random connected and
  time‑varying graphs.
* Continuous‑time state update using simple linear dynamics with additive
  noise.
* Reward computation based on consensus error, communication cost and
  control energy.

The environment is intentionally kept lightweight and self‑contained so
that it can run quickly on a CPU without requiring PyBullet or other
simulation engines.  Users may extend or replace this environment with
more realistic physics if desired.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import networkx as nx


@dataclass
class AgentSpec:
    """Specification for a single robot type.

    Attributes
    ----------
    name: str
        Human‑readable identifier of the robot type (e.g., "UGV").
    state_dim: int
        Dimension of the state vector for this robot type.
    control_dim: int
        Dimension of the control input for this robot type.  By default
        equal to `state_dim` since the simple dynamics implemented here
        integrate control directly into the state.
    """
    name: str
    state_dim: int
    control_dim: int


class HeteroMultiRobotEnv:
    """Heterogeneous multi‑robot consensus environment.

    This class maintains the internal state of all robots, updates
    the states according to simple dynamics, computes reward signals
    and handles the construction of communication graphs.

    Parameters
    ----------
    scenario: str
        One of ``{"A", "B", "C"}`` specifying the experimental scenario.
    max_steps: int, optional
        Maximum number of steps per episode.  Default is 100 (which
        corresponds to 100 seconds at 1 Hz simulation frequency).
    dt: float, optional
        Simulation time step in seconds.  Default is 1.0.  You may
        decrease ``dt`` to obtain smoother trajectories at the cost of
        increased computational load.
    noise_std: float, optional
        Standard deviation of additive Gaussian noise applied to the
        state update.  Default is 0.0 (noise‑free dynamics).
    seed: Optional[int], optional
        Random seed for reproducible initialisation.  If provided the
        environment and graph generation are deterministic.
    """

    # Mapping from scenario letter to (number of agents, type distribution,
    # communication topology, task description).  The topology entry
    # specifies how the initial communication graph is generated.  For
    # scenario C the graph is regenerated at every step.
    SCENARIOS: Dict[str, Tuple[int, Dict[str, int], str]] = {
        "A": (6, {"UGV": 2, "UAV": 2, "Arm": 2}, "ring"),
        "B": (12, {"UGV": 4, "UAV": 4, "Arm": 4}, "random"),
        "C": (20, {"UGV": 8, "UAV": 6, "Arm": 6}, "timevarying"),
    }

    # Define agent specifications: state and control dimensions per type.
    AGENT_SPECS: Dict[str, AgentSpec] = {
        "UGV": AgentSpec(name="UGV", state_dim=5, control_dim=5),
        "UAV": AgentSpec(name="UAV", state_dim=12, control_dim=12),
        "Arm": AgentSpec(name="Arm", state_dim=12, control_dim=12),
    }

    def __init__(
        self,
        scenario: str = "A",
        max_steps: int = 100,
        dt: float = 1.0,
        noise_std: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        assert scenario in self.SCENARIOS, f"Unknown scenario '{scenario}'"
        self.scenario = scenario
        self.max_steps = max_steps
        self.dt = dt
        self.noise_std = noise_std
        self.step_count: int = 0
        self.rng = np.random.default_rng(seed)

        # Determine agent population based on scenario definition.
        num_agents, type_distribution, topology = self.SCENARIOS[scenario]
        self.topology_type = topology
        self.agent_types: List[str] = []
        for t, count in type_distribution.items():
            self.agent_types.extend([t] * count)
        assert len(self.agent_types) == num_agents

        # Precompute state and control dimensions per agent.
        self.state_dims: List[int] = [self.AGENT_SPECS[t].state_dim for t in self.agent_types]
        self.control_dims: List[int] = [self.AGENT_SPECS[t].control_dim for t in self.agent_types]
        self.max_state_dim: int = max(self.state_dims)
        self.max_control_dim: int = max(self.control_dims)
        self.num_agents: int = num_agents

        # Build initial communication graph and adjacency matrix.
        self.graph: nx.Graph = self._generate_graph()
        self.adjacency: np.ndarray = self._graph_to_adjacency(self.graph)

        # Initialise state and previous communicated state placeholders.
        self.state: np.ndarray = np.zeros((self.num_agents, self.max_state_dim), dtype=np.float32)
        self.last_comm_state: np.ndarray = np.zeros_like(self.state)
        # Keep track of the previous control actions for each agent when no communication occurs.
        self.prev_action: np.ndarray = np.zeros((self.num_agents, self.max_control_dim), dtype=np.float32)

    # ---------------------------------------------------------------------
    # Environment initialisation and graph generation
    # ---------------------------------------------------------------------
    def _generate_graph(self) -> nx.Graph:
        """Generate an undirected graph for the specified scenario."""
        g = nx.Graph()
        g.add_nodes_from(range(self.num_agents))
        topo_type = self.topology_type
        if topo_type == "ring":
            # Connect nodes in a ring: i‑i+1 mod N.
            for i in range(self.num_agents):
                g.add_edge(i, (i + 1) % self.num_agents)
        elif topo_type == "random":
            # Generate a random connected graph by progressively connecting
            # nodes until the graph is connected.  Start from an empty
            # graph and randomly add edges.
            while not nx.is_connected(g):
                i, j = self.rng.integers(0, self.num_agents, size=2)
                if i != j:
                    g.add_edge(int(i), int(j))
        elif topo_type == "timevarying":
            # For time‑varying graphs we defer generation until reset and
            # subsequent calls to ``update_graph``.
            # Start with a random connected graph as initial.
            while not nx.is_connected(g):
                i, j = self.rng.integers(0, self.num_agents, size=2)
                if i != j:
                    g.add_edge(int(i), int(j))
        else:
            raise ValueError(f"Unsupported topology type: {topo_type}")
        return g

    def _graph_to_adjacency(self, g: nx.Graph) -> np.ndarray:
        """Convert a NetworkX graph to a dense adjacency matrix.

        Returns
        -------
        adj: np.ndarray
            Binary adjacency matrix of shape (num_agents, num_agents).
        """
        adj = np.zeros((self.num_agents, self.num_agents), dtype=np.float32)
        for i, j in g.edges():
            adj[i, j] = 1.0
            adj[j, i] = 1.0
        # Add self connections for convenience (can be ignored later).
        np.fill_diagonal(adj, 1.0)
        return adj

    def update_graph(self) -> None:
        """Update the communication graph for time‑varying topologies."""
        if self.topology_type != "timevarying":
            return
        # For scenario C we regenerate a random connected graph at each step.
        g = nx.Graph()
        g.add_nodes_from(range(self.num_agents))
        # Ensure connectivity by connecting a random spanning tree first.
        nodes = list(range(self.num_agents))
        self.rng.shuffle(nodes)
        for i in range(len(nodes) - 1):
            g.add_edge(nodes[i], nodes[i + 1])
        # Add a few extra random edges for variability.
        num_extra_edges = max(1, self.num_agents // 5)
        for _ in range(num_extra_edges):
            i, j = self.rng.integers(0, self.num_agents, size=2)
            if i != j:
                g.add_edge(int(i), int(j))
        self.graph = g
        self.adjacency = self._graph_to_adjacency(g)

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def reset(self) -> np.ndarray:
        """Reset the environment to an initial state.

        Returns
        -------
        state: np.ndarray
            Current state of all agents, padded to the maximum state
            dimension (shape: ``(num_agents, max_state_dim)``).
        """
        self.step_count = 0
        # Random initial positions centred around zero with small spread
        for i, dim in enumerate(self.state_dims):
            self.state[i, :dim] = self.rng.normal(loc=0.0, scale=0.5, size=dim)
            # Zero out extra dimensions
            if dim < self.max_state_dim:
                self.state[i, dim:] = 0.0
        # Last communicated state initially equals current state
        self.last_comm_state = self.state.copy()
        # Reset previous control actions to zero
        self.prev_action.fill(0.0)
        # Regenerate communication graph for time‑varying scenario
        if self.topology_type == "timevarying":
            self.update_graph()
        return self.state.copy()

    def step(
        self,
        actions: np.ndarray,
        triggers: np.ndarray,
    ) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        """Advance the environment by one time step.

        Parameters
        ----------
        actions: np.ndarray
            Control inputs for all agents with shape
            ``(num_agents, max_control_dim)``.  Only the first
            ``control_dim[i]`` entries of each row are used.
        triggers: np.ndarray
            Binary array of shape ``(num_agents,)`` indicating whether
            agent ``i`` triggers communication at this step.  A value of
            1 means the agent broadcasts its current state and updates its
            stored "last communicated state".  A value of 0 means the
            agent continues using the stored state and previous action for
            computing control updates.

        Returns
        -------
        next_state: np.ndarray
            Updated state of all agents (shape ``(num_agents,
            max_state_dim)``).
        reward: float
            Scalar reward computed as negative cost including consensus
            error, communication penalty and control energy.
        done: bool
            Flag indicating whether the episode has terminated.
        info: Dict[str, float]
            Dictionary containing per‑step statistics such as consensus
            error (``"ce"``), communication count (``"comm"``) and
            control energy (``"energy"``).  These are useful for
            monitoring training progress.
        """
        assert actions.shape == (self.num_agents, self.max_control_dim)
        assert triggers.shape == (self.num_agents,)
        # Clip actions to a reasonable range to avoid numerical explosion
        clipped_actions = np.clip(actions, -1.0, 1.0)
        # Update previous communicated state and previous action
        for i in range(self.num_agents):
            if triggers[i] >= 0.5:  # treat any value >= 0.5 as a trigger
                # Update communicated state and store current action
                self.last_comm_state[i, : self.state_dims[i]] = self.state[
                    i, : self.state_dims[i]
                ]
                self.prev_action[i, : self.control_dims[i]] = clipped_actions[
                    i, : self.control_dims[i]
                ]
            else:
                # If no trigger, reuse last communicated state for state
                # difference computations and keep previous action unchanged.
                pass
        # Simulate simple linear dynamics: x_{t+1} = x_t + dt * u + noise
        for i in range(self.num_agents):
            dim = self.state_dims[i]
            ctrl_dim = self.control_dims[i]
            u = clipped_actions[i, : ctrl_dim]
            # Only update the first ``dim`` state entries
            self.state[i, :dim] += self.dt * u
            # Add optional Gaussian noise
            if self.noise_std > 0:
                self.state[i, :dim] += self.rng.normal(
                    loc=0.0, scale=self.noise_std, size=dim
                )
        # If time‑varying topology, update graph
        if self.topology_type == "timevarying":
            self.update_graph()
        # Compute reward components
        consensus_error = self._compute_consensus_error()
        comm_count = float(np.sum(triggers >= 0.5))
        control_energy = float(np.sum(clipped_actions**2))
        # Negative cost: higher error, more communication or larger
        # control leads to more penalty
        reward = -consensus_error - 0.1 * comm_count - 0.01 * control_energy
        # Update step count and check termination
        self.step_count += 1
        done = self.step_count >= self.max_steps
        return (
            self.state.copy(),
            float(reward),
            done,
            {
                "ce": float(consensus_error),
                "comm": float(comm_count),
                "energy": float(control_energy),
            },
        )

    # ---------------------------------------------------------------------
    # Utility functions
    # ---------------------------------------------------------------------
    def _compute_consensus_error(self) -> float:
        """Compute the global consensus error.

        The consensus error is defined as the average squared distance
        between the communicated states of all agents.  This function
        uses the `last_comm_state` variable, which stores the most
        recently broadcasted state for each agent.
        """
        # Only consider the true dimensions of each agent when computing
        # consensus error
        num_pairs = 0
        total_error = 0.0
        for i in range(self.num_agents):
            for j in range(i + 1, self.num_agents):
                # Compute squared distance between agents i and j over
                # their shared minimum dimension.  Since different
                # agents have different state lengths, compare over the
                # minimum of their state dims.
                dim_i = self.state_dims[i]
                dim_j = self.state_dims[j]
                d = min(dim_i, dim_j)
                diff = self.last_comm_state[i, :d] - self.last_comm_state[j, :d]
                total_error += float(np.sum(diff**2))
                num_pairs += 1
        if num_pairs == 0:
            return 0.0
        return total_error / num_pairs


__all__ = ["HeteroMultiRobotEnv", "AgentSpec"]