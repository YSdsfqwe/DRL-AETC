# DRL-AETC Experiment Repository

This repository provides a reference implementation for the experiments described in the paper “Adaptive Event‑Triggered Consensus Control of Heterogeneous Multi‑Robot Systems Based on Deep Reinforcement Learning.”  The goal of this project is to make it easy for other researchers to reproduce the results or explore extensions of the proposed **DRL‑AETC** framework.  The repository includes all necessary source files, a synthetic dataset generator, configuration files, and detailed instructions for running the experiments.

## Contents

- `src/` – Core Python source code implementing the environment, neural models (graph attention encoder, event trigger network, control and critic networks), training loop, evaluation utilities, and baseline policies.
- `data/` – Directory for storing datasets used during training and evaluation.  A synthetic dataset generator is provided to create data from scratch if needed.
- `requirements.txt` – List of Python dependencies required to run the code.  Install these via `pip` or `conda` as described below.
- `README.md` – This file containing the project overview, installation instructions, usage examples, and troubleshooting tips.

## Installation

The implementation relies on Python 3.8+ and a small set of open‑source libraries.  We recommend using a virtual environment to avoid conflicts with your global Python installation.  The steps below assume you are on a Unix‑like system (Linux or macOS).  Windows users may need minor adjustments.

1. **Clone this repository**

   ```bash
   git clone https://github.com/YOUR_USERNAME/DRL-AETC.git
   cd DRL-AETC
   ```

2. **Create a Python virtual environment**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**

   All required packages are listed in `requirements.txt`.  Install them via pip:

   ```bash
   pip install -r requirements.txt
   ```

   The key dependencies include:

   - **PyTorch** for neural network modules and optimization;
   - **NumPy** for numerical computation;
   - **NetworkX** for graph generation and processing;
   - **PyBullet** *(optional)* if you wish to extend the environment with physics simulation.

   The provided code does not require PyBullet by default; however, adding realistic robot dynamics is straightforward using PyBullet if desired.

## Directory Structure

```text
DRL-AETC/
├── README.md            # Project overview and usage instructions
├── requirements.txt     # Python package dependencies
├── data/
│   └── .gitkeep         # Keeps the data/ directory in version control
└── src/
    ├── environment.py   # Heterogeneous multi‑robot environment
    ├── models.py        # Heterogeneous encoder and neural networks
    ├── baselines.py     # Baseline control and RL policies
    ├── train.py         # Training script for DRL‑AETC and baselines
    ├── evaluate.py      # Evaluation and plotting utilities
    └── utils.py         # Helper functions and graph generation
```

### data/

This folder stores datasets used during training and evaluation.  A synthetic dataset generator is included in `train.py`.  If you wish to use a public dataset, place it here and modify the code accordingly.

### src/environment.py

Defines a simplified simulation environment for heterogeneous multi‑robot consensus.  Each agent has its own state dimension and type (UGV, UAV, Arm).  The environment supports ring, random, and time‑varying communication topologies and computes rewards based on consensus error, communication cost, and control effort.

### src/models.py

Contains implementations of the neural architectures used in DRL‑AETC:

* **HeteroEncoder** – Projects heterogeneous robot states into a shared latent space using type‑specific multilayer perceptrons and propagates information between neighbouring agents via simple graph convolution (GraphSAGE‑style) layers.  While the original paper employs a graph attention network, this implementation uses a more lightweight aggregator that still captures neighbourhood structure.
* **ActorNetwork** – Generates both adaptive trigger adjustments and bounded control actions for each agent.
* **CriticNetwork** – Estimates state–action values for actor–critic training.

These models are built with PyTorch and can be easily extended or replaced with alternative architectures.

### src/baselines.py

Implements several baseline policies used for comparison in the paper:

* **Periodic** – Always communicates and updates control at fixed time intervals.
* **StaticEventTrigger** – Uses a fixed threshold for triggering communication.
* **DynamicEventTrigger** – Updates the threshold heuristically based on state error.
* **MADDPG** – A multi‑agent deep deterministic policy gradient agent implementing centralized training with decentralized execution.

Users can run and compare these baselines using the provided training script.

### src/train.py

Entrypoint for training DRL‑AETC or baseline policies.  This script handles argument parsing, environment creation, neural network initialization, the training loop, and periodic evaluation.  Key configurable parameters include:

```bash
python train.py --scenario A --episodes 1000 --method drlaetc --save_dir runs/drl_aetc_A
```

Available options for `--scenario` are `A`, `B`, and `C` corresponding to the experimental setups described in the paper.  Use `--method` to select among `drlaetc`, `periodic`, `static_et`, `dynamic_et`, `maddpg`.

### src/evaluate.py

Script for evaluating a trained policy on a given scenario.  It loads a saved model, runs a specified number of episodes, and prints performance metrics such as consensus error, convergence time, communication count, communication saving rate, and control energy.  Optionally, it can produce plots of the error and trigger profiles.

## Running Experiments

Below is a typical workflow to train and evaluate DRL‑AETC on Scenario A:

1. **Train the model**

   ```bash
   python src/train.py --scenario A --episodes 1000 --method drlaetc --save_dir runs/drl_aetc_A
   ```

2. **Evaluate the trained model**

   ```bash
   python src/evaluate.py --scenario A --model_path runs/drl_aetc_A/model_latest.pt
   ```

3. **Plot results (optional)**

   The evaluation script can generate plots for error convergence and trigger distributions.  Use the `--plot` flag to save these figures to the `runs/` directory.

## Potential Issues and Troubleshooting

* **Dependency Errors:** Ensure you have installed all packages from `requirements.txt`.  If you encounter errors related to PyTorch, check the PyTorch installation guide for your platform and Python version.
* **Performance Differences:** The provided implementation simplifies certain aspects of the original paper (e.g., a synthetic environment instead of a full PyBullet simulation).  While it should capture the core ideas, results may differ numerically from those reported in the paper.
* **Extending the Environment:** To incorporate realistic robot dynamics, consider replacing or augmenting `environment.py` with a PyBullet environment.  Update the reward function and state transitions accordingly.
* **Parallelism:** The current implementation trains all agents synchronously.  For large numbers of agents, parallelizing state updates and neural network inference may improve performance.
