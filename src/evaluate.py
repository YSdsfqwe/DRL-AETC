"""
evaluate.py
===========

Script to evaluate trained DRL‑AETC models or baseline policies on
heterogeneous multi‑robot scenarios.  This file provides a simple
command‑line interface for loading a saved model, running test
episodes and reporting aggregate performance metrics.  It can also
generate summary plots of the consensus error and trigger usage if
matplotlib is installed and the ``--plot`` flag is provided.

Usage examples:

```
python evaluate.py --scenario A --model_path runs/drlaetc_A/model_ep50.pt --episodes 100
python evaluate.py --scenario B --method periodic --episodes 100
```

The first example loads a trained DRL‑AETC model and evaluates it on
scenario A.  The second example runs the periodic baseline for 100
episodes on scenario B.
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List

import numpy as np
import torch
import matplotlib.pyplot as plt  # Optional plotting

from environment import HeteroMultiRobotEnv
from models import HeteroEncoder, ActorNetwork
from baselines import (
    PeriodicPolicy,
    StaticEventTriggerPolicy,
    DynamicEventTriggerPolicy,
    MADDPGPolicy,
)
from utils import adjacency_to_torch, state_to_torch, actions_to_numpy, compute_metrics


def load_model(model_path: str, env: HeteroMultiRobotEnv, device: torch.device):
    """Load encoder and actor state dicts from a saved checkpoint."""
    checkpoint = torch.load(model_path, map_location=device)
    agent_types = env.agent_types
    state_dims = env.state_dims
    latent_dim = checkpoint["encoder"]["embedders.UGV.0.weight"].shape[0]  # Roughly infer latent size
    encoder = HeteroEncoder(agent_types, state_dims, latent_dim=latent_dim)
    actor = ActorNetwork(latent_dim, env.num_agents, env.max_control_dim)
    encoder.load_state_dict(checkpoint["encoder"])
    actor.load_state_dict(checkpoint["actor"])
    encoder.to(device).eval()
    actor.to(device).eval()
    return encoder, actor


def evaluate_drlaetc(
    env: HeteroMultiRobotEnv,
    encoder: HeteroEncoder,
    actor: ActorNetwork,
    episodes: int,
    sigma_base: float,
    sigma_max: float,
    device: torch.device,
    plot: bool = False,
) -> Dict[str, float]:
    """Evaluate a trained DRL‑AETC model on a given scenario."""
    metrics_all: List[Dict[str, float]] = []
    for ep in range(episodes):
        state = env.reset()
        last_comm_state = state.copy()
        prev_action = np.zeros((env.num_agents, env.max_control_dim), dtype=np.float32)
        metrics_list: List[Dict[str, float]] = []
        ce_curve: List[float] = []
        trigger_curve: List[int] = []
        done = False
        while not done:
            state_tensor = state_to_torch(state).to(device)
            adj_tensor = adjacency_to_torch(env.adjacency).to(device)
            with torch.no_grad():
                z = encoder(state_tensor, adj_tensor)
                delta, control = actor(z, adj_tensor)
            delta_np = delta.squeeze(0).cpu().numpy()
            actions_np = actions_to_numpy(control)
            sigma = sigma_base + delta_np * (sigma_max - sigma_base)
            triggers = np.zeros(env.num_agents, dtype=np.float32)
            final_actions = np.zeros_like(actions_np)
            # Determine triggers and control actions
            for i in range(env.num_agents):
                dim = env.state_dims[i]
                ctrl_dim = env.control_dims[i]
                err = np.linalg.norm(state[i, :dim] - last_comm_state[i, :dim], ord=2)
                norm = np.linalg.norm(state[i, :dim], ord=2) + 1e-8
                if err / norm >= sigma[i]:
                    triggers[i] = 1.0
                if triggers[i] >= 0.5:
                    final_actions[i, :ctrl_dim] = actions_np[i, :ctrl_dim]
                else:
                    final_actions[i, :ctrl_dim] = prev_action[i, :ctrl_dim]
                if ctrl_dim < env.max_control_dim:
                    final_actions[i, ctrl_dim:] = 0.0
            next_state, _, done, info = env.step(final_actions, triggers)
            metrics_list.append(info)
            ce_curve.append(info.get("ce", 0.0))
            trigger_curve.append(int(np.sum(triggers)))
            # Update last communication state and previous action
            for i in range(env.num_agents):
                dim = env.state_dims[i]
                ctrl_dim = env.control_dims[i]
                if triggers[i] >= 0.5:
                    last_comm_state[i, :dim] = state[i, :dim]
                    prev_action[i, :ctrl_dim] = final_actions[i, :ctrl_dim]
            state = next_state
        ep_metrics = compute_metrics(metrics_list)
        metrics_all.append(ep_metrics)
        print(
            f"Episode {ep + 1}/{episodes} | CE: {ep_metrics.get('ce', 0):.4f} | "
            f"Comm: {ep_metrics.get('comm', 0):.1f} | Energy: {ep_metrics.get('energy', 0):.2f}"
        )
        if plot:
            # Plot consensus error and trigger usage curves for this episode
            fig, ax1 = plt.subplots()
            t = np.arange(len(ce_curve))
            ax1.set_xlabel("Time step")
            ax1.set_ylabel("Consensus Error", color="tab:blue")
            ax1.plot(t, ce_curve, color="tab:blue")
            ax1.tick_params(axis="y", labelcolor="tab:blue")
            ax2 = ax1.twinx()
            ax2.set_ylabel("Trigger Count", color="tab:red")
            ax2.plot(t, trigger_curve, color="tab:red")
            ax2.tick_params(axis="y", labelcolor="tab:red")
            plt.title(f"Episode {ep + 1} Error and Trigger Usage")
            plt.tight_layout()
            os.makedirs("plots", exist_ok=True)
            plt.savefig(os.path.join("plots", f"episode_{ep + 1}_plot.png"))
            plt.close()
    final_metrics = compute_metrics(metrics_all)
    return final_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained DRL‑AETC models or baseline policies")
    parser.add_argument("--scenario", type=str, default="A", choices=["A", "B", "C"], help="Scenario to evaluate")
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to the saved model checkpoint (.pt).  If unspecified and --method is not 'drlaetc', the corresponding baseline will be evaluated.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="drlaetc",
        choices=["drlaetc", "periodic", "static_et", "dynamic_et", "maddpg"],
        help="Method to evaluate: drlaetc loads a trained model; other methods run baselines.",
    )
    parser.add_argument("--episodes", type=int, default=20, help="Number of evaluation episodes")
    parser.add_argument("--sigma_base", type=float, default=0.05, help="Base threshold for DRL‑AETC evaluation")
    parser.add_argument("--sigma_max", type=float, default=0.5, help="Maximum threshold for DRL‑AETC evaluation")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--cpu", action="store_true", help="Force evaluation on CPU")
    parser.add_argument("--plot", action="store_true", help="Generate plots for error and trigger usage")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    env = HeteroMultiRobotEnv(scenario=args.scenario, seed=args.seed)

    if args.method == "drlaetc":
        if args.model_path is None:
            raise ValueError("--model_path must be provided for drlaetc evaluation")
        if not os.path.isfile(args.model_path):
            raise FileNotFoundError(f"Model file not found: {args.model_path}")
        encoder, actor = load_model(args.model_path, env, device)
        metrics = evaluate_drlaetc(
            env,
            encoder,
            actor,
            episodes=args.episodes,
            sigma_base=args.sigma_base,
            sigma_max=args.sigma_max,
            device=device,
            plot=args.plot,
        )
        print("Average Metrics:")
        print(
            f"CE: {metrics.get('ce', 0):.4f} | Comm: {metrics.get('comm', 0):.1f} | Energy: {metrics.get('energy', 0):.2f}"
        )
    else:
        # Evaluate baseline policy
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
        # Reuse evaluation logic for baselines (similar to train.evaluate_baseline)
        all_metrics: List[Dict[str, float]] = []
        for ep in range(args.episodes):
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
                # Update communication and prev action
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
            print(
                f"Episode {ep + 1}/{args.episodes} | CE: {ep_metrics.get('ce', 0):.4f} | "
                f"Comm: {ep_metrics.get('comm', 0):.1f} | Energy: {ep_metrics.get('energy', 0):.2f}"
            )
        final_metrics = compute_metrics(all_metrics)
        print("Average Metrics:")
        print(
            f"CE: {final_metrics.get('ce', 0):.4f} | Comm: {final_metrics.get('comm', 0):.1f} | Energy: {final_metrics.get('energy', 0):.2f}"
        )


if __name__ == "__main__":
    main()