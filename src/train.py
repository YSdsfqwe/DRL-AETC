"""
train.py
========

This script provides a command‑line interface for training the
DRL‑AETC model or running baseline policies on the heterogeneous
multi‑robot environment.  The implementation focuses on clarity and
replicability rather than ultimate performance; it intentionally
simplifies certain aspects of the original algorithm (e.g., the use
of a GraphSAGE encoder and a continuous approximation to event
triggers).  Nevertheless, it demonstrates the core components needed
to reproduce the experiments described in the paper.

The script supports the following ``--method`` values:

* ``drlaetc`` – train the adaptive event‑triggered controller using
  actor–critic reinforcement learning;
* ``periodic`` – evaluate the periodic baseline;
* ``static_et`` – evaluate the static event‑trigger baseline;
* ``dynamic_et`` – evaluate the dynamic event‑trigger baseline;
* ``maddpg`` – evaluate the simplified MADDPG baseline.

For baseline methods the script simply runs the environment with the
corresponding policy and reports aggregate metrics.  For ``drlaetc``
the script performs training over the specified number of episodes
and saves the learned model parameters to disk.
"""
from __future__ import annotations

import argparse
import os
import random
from collections import deque
from typing import Deque, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from environment import HeteroMultiRobotEnv
from models import HeteroEncoder, ActorNetwork, CriticNetwork
from baselines import (
    PeriodicPolicy,
    StaticEventTriggerPolicy,
    DynamicEventTriggerPolicy,
    MADDPGPolicy,
)
from utils import adjacency_to_torch, state_to_torch, actions_to_numpy, compute_metrics


class ReplayBuffer:
    """Simple experience replay buffer for off‑policy RL."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.buffer: Deque[Tuple] = deque(maxlen=capacity)

    def add(self, *transition) -> None:
        self.buffer.append(tuple(transition))

    def sample(self, batch_size: int) -> List[Tuple]:
        idx = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[i] for i in idx]

    def __len__(self) -> int:
        return len(self.buffer)


def train_drlaetc(
    args: argparse.Namespace,
    env: HeteroMultiRobotEnv,
    save_dir: str,
) -> None:
    """Train the DRL‑AETC controller using actor–critic reinforcement learning."""
    # Set seeds for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    # Extract environment parameters
    agent_types = env.agent_types
    state_dims = env.state_dims
    control_dims = env.control_dims
    num_agents = env.num_agents
    max_state_dim = env.max_state_dim
    max_control_dim = env.max_control_dim

    # Initialise networks and target networks
    latent_dim = args.latent_dim
    encoder = HeteroEncoder(agent_types, state_dims, latent_dim=latent_dim).to(device)
    actor = ActorNetwork(latent_dim, num_agents, max_control_dim, hidden_dim=args.actor_hidden).to(device)
    critic = CriticNetwork(latent_dim, num_agents, max_control_dim, hidden_dim=args.critic_hidden).to(device)
    encoder_target = HeteroEncoder(agent_types, state_dims, latent_dim=latent_dim).to(device)
    actor_target = ActorNetwork(latent_dim, num_agents, max_control_dim, hidden_dim=args.actor_hidden).to(device)
    critic_target = CriticNetwork(latent_dim, num_agents, max_control_dim, hidden_dim=args.critic_hidden).to(device)
    # Copy weights into target networks
    encoder_target.load_state_dict(encoder.state_dict())
    actor_target.load_state_dict(actor.state_dict())
    critic_target.load_state_dict(critic.state_dict())

    # Optimisers
    actor_opt = optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = optim.Adam(critic.parameters(), lr=args.critic_lr)

    # Experience replay buffer
    replay = ReplayBuffer(args.buffer_size)

    # Discount factor and soft update coefficient
    gamma = args.gamma
    tau = args.tau

    # Base and max thresholds for sigma
    sigma_base = args.sigma_base
    sigma_max = args.sigma_max

    def soft_update(src: nn.Module, dst: nn.Module, tau_val: float) -> None:
        """Softly update target network parameters."""
        for target_param, param in zip(dst.parameters(), src.parameters()):
            target_param.data.copy_(tau_val * param.data + (1.0 - tau_val) * target_param.data)

    # Training loop
    for ep in range(args.episodes):
        state = env.reset()
        # Track last communicated state and previous actions for each agent
        last_comm_state = state.copy()
        prev_action = np.zeros((num_agents, max_control_dim), dtype=np.float32)
        episode_reward = 0.0
        metrics_list: List[Dict[str, float]] = []
        done = False
        step_num = 0
        while not done:
            # Convert state and adjacency to torch tensors
            state_tensor = state_to_torch(state).to(device)  # (1,N,max_state_dim)
            adj_tensor = adjacency_to_torch(env.adjacency).to(device)  # (1,N,N)
            # Encode state
            z = encoder(state_tensor, adj_tensor)  # (1,N,latent)
            # Actor outputs continuous trigger adjustment and control
            delta, control = actor(z, adj_tensor)  # delta: (1,N), control: (1,N,max_ctrl)
            delta_np = delta.squeeze(0).detach().cpu().numpy()
            actions_np = actions_to_numpy(control)
            # Compute adaptive thresholds and triggers
            sigma = sigma_base + delta_np * (sigma_max - sigma_base)  # (N,)
            triggers = np.zeros(num_agents, dtype=np.float32)
            final_actions = np.zeros_like(actions_np)
            for i in range(num_agents):
                dim = state_dims[i]
                ctrl_dim = control_dims[i]
                # Relative error w.r.t. last communicated state
                err = np.linalg.norm(state[i, :dim] - last_comm_state[i, :dim], ord=2)
                norm = np.linalg.norm(state[i, :dim], ord=2) + 1e-8
                if err / norm >= sigma[i]:
                    triggers[i] = 1.0
                # Determine action: if triggered use new action; else reuse previous
                if triggers[i] >= 0.5:
                    final_actions[i, :ctrl_dim] = actions_np[i, :ctrl_dim]
                else:
                    final_actions[i, :ctrl_dim] = prev_action[i, :ctrl_dim]
                # Zero pad any unused entries
                if ctrl_dim < max_control_dim:
                    final_actions[i, ctrl_dim:] = 0.0
            # Step environment
            next_state, reward, done, info = env.step(final_actions, triggers)
            metrics_list.append(info)
            episode_reward += reward
            # Add transition to replay buffer
            replay.add(
                state.copy(),
                env.adjacency.copy(),
                last_comm_state.copy(),
                prev_action.copy(),
                final_actions.copy(),
                triggers.copy(),
                reward,
                next_state.copy(),
                done,
            )
            # Update last communicated state and previous actions based on triggers
            for i in range(num_agents):
                dim = state_dims[i]
                ctrl_dim = control_dims[i]
                if triggers[i] >= 0.5:
                    last_comm_state[i, :dim] = state[i, :dim]
                    prev_action[i, :ctrl_dim] = final_actions[i, :ctrl_dim]
            # Move to next state
            state = next_state
            step_num += 1
            # Perform training update if enough samples collected
            if len(replay) >= args.batch_size:
                batch = replay.sample(args.batch_size)
                # Unpack batch
                b_state, b_adj, b_last_comm, b_prev_action, b_action, b_trigger, b_reward, b_next_state, b_done = zip(*batch)
                # Convert to tensors
                b_state_t = torch.from_numpy(np.stack(b_state)).float().to(device)  # (B,N,max_state)
                b_adj_t = torch.from_numpy(np.stack(b_adj)).float().to(device)  # (B,N,N)
                b_action_t = torch.from_numpy(np.stack(b_action)).float().to(device)  # (B,N,max_ctrl)
                b_reward_t = torch.from_numpy(np.array(b_reward)).float().to(device)  # (B,)
                b_next_state_t = torch.from_numpy(np.stack(b_next_state)).float().to(device)
                b_done_t = torch.from_numpy(np.array(b_done).astype(np.float32)).float().to(device)
                # Compute target Q
                with torch.no_grad():
                    # Encode next state and compute next actions from target actor
                    next_z = encoder_target(b_next_state_t, b_adj_t)
                    delta_next, control_next = actor_target(next_z, b_adj_t)
                    q_next = critic_target(next_z, control_next).detach()
                    target_q = b_reward_t + gamma * (1.0 - b_done_t) * q_next
                # Critic loss
                z_batch = encoder(b_state_t, b_adj_t)
                current_q = critic(z_batch, b_action_t)
                critic_loss = F.mse_loss(current_q, target_q)
                critic_opt.zero_grad()
                critic_loss.backward()
                critic_opt.step()
                # Actor loss
                # Compute actor actions and Q value
                z_batch_detached = encoder(b_state_t, b_adj_t)
                delta_batch, control_batch = actor(z_batch_detached, b_adj_t)
                # Evaluate Q for actions from actor
                q_actor = critic(z_batch_detached, control_batch)
                # Loss is negative expected Q (maximize Q) plus small regularisation on delta to encourage communication sparsity
                delta_reg = delta_batch.mean()
                actor_loss = -q_actor.mean() + args.lambda_comm * delta_reg
                actor_opt.zero_grad()
                actor_loss.backward()
                actor_opt.step()
                # Soft update target networks
                soft_update(encoder, encoder_target, tau)
                soft_update(actor, actor_target, tau)
                soft_update(critic, critic_target, tau)
        # Logging
        metrics = compute_metrics(metrics_list)
        print(
            f"Episode {ep + 1}/{args.episodes} | "
            f"Reward: {episode_reward:.3f} | CE: {metrics.get('ce', 0):.4f} "
            f"| Comm: {metrics.get('comm', 0):.1f} | Energy: {metrics.get('energy', 0):.2f}"
        )
        # Save model periodically
        if (ep + 1) % args.save_interval == 0 or (ep + 1) == args.episodes:
            os.makedirs(save_dir, exist_ok=True)
            torch.save(
                {
                    "encoder": encoder.state_dict(),
                    "actor": actor.state_dict(),
                    "critic": critic.state_dict(),
                },
                os.path.join(save_dir, f"model_ep{ep + 1}.pt"),
            )


def evaluate_baseline(
    env: HeteroMultiRobotEnv,
    policy,
    episodes: int,
    max_steps: int,
    verbose: bool = True,
) -> Dict[str, float]:
    """Run evaluation episodes with a baseline policy and return average metrics."""
    all_metrics: List[Dict[str, float]] = []
    for ep in range(episodes):
        state = env.reset()
        last_comm_state = state.copy()
        prev_action = np.zeros((env.num_agents, env.max_control_dim), dtype=np.float32)
        metrics_list: List[Dict[str, float]] = []
        done = False
        step_num = 0
        while not done:
            triggers, actions = policy.act(state, last_comm_state, prev_action, step_num)
            next_state, _, done, info = env.step(actions, triggers)
            metrics_list.append(info)
            # Update last_comm_state and prev_action according to triggers
            for i in range(env.num_agents):
                dim = env.state_dims[i]
                ctrl_dim = env.control_dims[i]
                if triggers[i] >= 0.5:
                    last_comm_state[i, :dim] = state[i, :dim]
                    prev_action[i, :ctrl_dim] = actions[i, :ctrl_dim]
            state = next_state
            step_num += 1
        ep_metrics = compute_metrics(metrics_list)
        all_metrics.append(ep_metrics)
        if verbose:
            print(
                f"Episode {ep + 1}/{episodes} | CE: {ep_metrics.get('ce', 0):.4f} "
                f"| Comm: {ep_metrics.get('comm', 0):.1f} | Energy: {ep_metrics.get('energy', 0):.2f}"
            )
    # Aggregate metrics across all episodes
    final_metrics = compute_metrics(all_metrics)
    return final_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or evaluate DRL‑AETC controllers")
    parser.add_argument("--scenario", type=str, default="A", choices=["A", "B", "C"], help="Experimental scenario")
    parser.add_argument(
        "--method",
        type=str,
        default="drlaetc",
        choices=["drlaetc", "periodic", "static_et", "dynamic_et", "maddpg"],
        help="Training or evaluation method",
    )
    parser.add_argument("--episodes", type=int, default=50, help="Number of training/evaluation episodes")
    parser.add_argument("--max_steps", type=int, default=100, help="Maximum steps per episode")
    parser.add_argument("--buffer_size", type=int, default=10000, help="Replay buffer size")
    parser.add_argument("--batch_size", type=int, default=64, help="Mini‑batch size for training")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--tau", type=float, default=0.005, help="Soft update coefficient")
    parser.add_argument("--actor_lr", type=float, default=3e-4, help="Learning rate for actor network")
    parser.add_argument("--critic_lr", type=float, default=1e-3, help="Learning rate for critic network")
    parser.add_argument("--latent_dim", type=int, default=128, help="Latent dimension of encoder")
    parser.add_argument("--actor_hidden", type=int, default=128, help="Hidden size of actor network")
    parser.add_argument("--critic_hidden", type=int, default=256, help="Hidden size of critic network")
    parser.add_argument("--sigma_base", type=float, default=0.05, help="Base threshold for trigger network")
    parser.add_argument("--sigma_max", type=float, default=0.5, help="Maximum threshold for trigger network")
    parser.add_argument("--lambda_comm", type=float, default=0.01, help="Regularisation coefficient on trigger output")
    parser.add_argument(
        "--save_dir",
        type=str,
        default="runs",
        help="Directory to save trained models and logs",
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=10,
        help="Save model every n episodes (only for drlaetc)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--cpu", action="store_true", help="Force use CPU even if GPU is available")
    args = parser.parse_args()

    # Create environment
    env = HeteroMultiRobotEnv(scenario=args.scenario, max_steps=args.max_steps, seed=args.seed)
    # Directory for saving models and logs
    method_name = args.method
    save_dir = os.path.join(args.save_dir, f"{method_name}_{args.scenario}")

    if args.method == "drlaetc":
        print(f"Training DRL‑AETC on scenario {args.scenario} for {args.episodes} episodes")
        train_drlaetc(args, env, save_dir)
    else:
        # Instantiate baseline policy
        if args.method == "periodic":
            policy = PeriodicPolicy(env.state_dims, env.control_dims)
        elif args.method == "static_et":
            policy = StaticEventTriggerPolicy(env.state_dims, env.control_dims)
        elif args.method == "dynamic_et":
            policy = DynamicEventTriggerPolicy(env.state_dims, env.control_dims)
        elif args.method == "maddpg":
            policy = MADDPGPolicy(env.state_dims, env.control_dims)
        else:
            raise ValueError(f"Unknown method {args.method}")
        print(f"Evaluating {args.method} baseline on scenario {args.scenario} for {args.episodes} episodes")
        metrics = evaluate_baseline(env, policy, episodes=args.episodes, max_steps=args.max_steps)
        print("Average Metrics:")
        print(
            f"CE: {metrics.get('ce', 0):.4f} | Comm: {metrics.get('comm', 0):.1f} | Energy: {metrics.get('energy', 0):.2f}"
        )


if __name__ == "__main__":
    main()