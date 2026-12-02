# UniParaAI

**A Unified Parallel Federated Learning Framework for Cyberattack Detection in UAV Swarms**

UniParaAI trains a cyberattack detector for drones across a 5-node MPI cluster. Each UAV platform acts as a federated learning client that trains on its own flight telemetry, and a master node aggregates the models with FedProx. The final model is tested on an aircraft type it has never seen (a VTOL). A convolutional autoencoder "guard" filters suspicious sensor windows before classification, and an adaptive load balancer keeps the cluster in sync.

The project was built for a Parallel and Distributed Computing course and extends a published baseline on UAV attack detection.

---

## Key Results

| Metric | Value |
|---|---|
| Accuracy on unseen VTOL (reproduced baseline) | 66.3% |
| Accuracy on unseen VTOL (UniParaAI, no guard) | 79.4% |
| Accuracy on unseen VTOL (UniParaAI + CNN guard) | **81.9%** |
| Improvement over baseline | **+15.6 percentage points** |
| Speedup at 4 workers | **3.03×** (75.6% parallel efficiency) |
| Measured parallel fraction | p = 0.87 (within 1.6% of Amdahl's prediction) |
| CNN guard detection AUC | 0.831 |

The VTOL results above are for binary classification (Normal vs GPS Spoofing) on 4,200 held-out windows.

---

## How It Works

```
                    ┌──────────────────────────────┐
                    │   Rank 0 — Master            │
                    │   FedProx aggregation        │
                    │   Adaptive load balancer     │
                    │   CNN guard + VTOL eval      │
                    └──────────────┬───────────────┘
                                   │  MPI (mpi4py)
        ┌──────────────┬───────────┴──┬──────────────┐
   ┌────┴────┐    ┌────┴────┐    ┌────┴────┐    ┌────┴─────┐
   │ Rank 1  │    │ Rank 2  │    │ Rank 3  │    │ Rank 4   │
   │ H480    │    │ Plane   │    │ Quad    │    │Tailsitter│
   └─────────┘    └─────────┘    └─────────┘    └──────────┘
```

1. **MapReduce data pipeline:** each worker loads and windows its own PX4 SITL telemetry CSVs in parallel (window = 200, stride = 25). The master collects window counts and builds the VTOL test set.
2. **Federated training:** clients train locally for 15 epochs per round with a FedProx proximal term (μ = 0.01), then send weights to the master for weighted FedAvg aggregation over 10 rounds.
3. **Models:** a Temporal Convolutional Network with attention (default) or a deeper regularised MLP that upgrades the baseline paper's network.
4. **Adaptive load balancer:** tracks each client's training time with an exponential moving average and redistributes data windows so faster clients take more work. It rebalances when the slowest/fastest ratio exceeds 1.15.
5. **CNN adversarial guard:** a 1D convolutional autoencoder trained only on normal flight data. Windows with reconstruction error above mean + 3σ are flagged and removed before classification.
6. **Speedup analysis:** benchmarks at 1, 2 and 4 workers and compares the measurements against Amdahl's and Gustafson's laws.

**Attack classes:** Normal, GPS Spoofing, Ping DoS

---

## Repository Structure

```
UniParaAI/
├── code/
│   ├── config.py                 # All hyperparameters, paths and MPI tags
│   ├── data_loader.py            # MapReduce parallel CSV loading + windowing
│   ├── models.py                 # TCN + Attention and DeepMLP, FedProx loss
│   ├── train_federated.py        # Main MPI federated training script
│   ├── load_balancer.py          # EMA-based adaptive load balancer
│   ├── cnn_guard.py              # Convolutional autoencoder anomaly guard
│   ├── evaluate.py               # Standalone evaluation (+ optional SHAP)
│   ├── speedup_analysis.py       # Amdahl / Gustafson analysis
│   ├── run_speedup_benchmark.py  # 1 / 2 / 4 worker benchmark runner
│   ├── plot_results.py           # Generates all report figures
│   ├── setup_and_run.sh          # End-to-end cluster setup and run
│   ├── hostfile                  # OpenMPI hostfile (1 master + 4 slaves)
│   └── requirements.txt
├── outputs/logs/                 # Training, MPI, load balancer and eval logs
├── results/figures/              # Speedup, convergence, confusion matrices, ROC
├── Screenshots/                  # Cluster runs on master and slave nodes
├── Report.pdf                    # Full project report
└── Slides.pptx                   # Presentation
```

---

## Getting Started

### Requirements

- Ubuntu 20.04 / 22.04, Python 3.9+
- OpenMPI installed on every node (`sudo apt install openmpi-bin libopenmpi-dev`)
- Passwordless SSH from the master to all slave nodes
- The same dataset path on every node (an NFS share works well)

```bash
pip install -r code/requirements.txt
```

### Configure the cluster

Edit `code/hostfile` with your node IPs. The default layout is one master and four slaves with one slot each. Then point the code at your data:

```bash
export UAV_DATA_ROOT="/shared/UAVAttackData/Simulated - OTU Survey"
export UAV_OUT_ROOT="./outputs"
```

### Run everything

From the master node:

```bash
cd code
bash setup_and_run.sh              # installs deps, syncs code, benchmarks, trains, plots
bash setup_and_run.sh --skip-setup # if dependencies are already installed
```

### Run steps individually

```bash
# Full federated training (1 master + 4 clients)
mpirun -np 5 --hostfile hostfile python train_federated.py

# Single machine, no cluster needed
mpirun -np 5 --oversubscribe python train_federated.py

# Evaluate the saved model on VTOL, with the guard and SHAP explanations
python evaluate.py --guard --shap

# Merge speedup benchmark results and generate all plots
python run_speedup_benchmark.py --merge
python plot_results.py
```

---

## Dataset

The project uses simulated PX4 SITL flight logs from the UAV Attack Dataset (OTU survey). Four platforms (H480, Plane, Quadcopter, Tailsitter) are used as federated clients, and the VTOL platform is kept completely separate for testing generalisation to an unseen aircraft. The dataset is not included in this repository.

---

## Figures

| | |
|---|---|
| ![Speedup](results/figures/fig1_speedup_analysis.png) | ![VTOL convergence](results/figures/fig2_vtol_convergence.png) |
| ![Confusion matrix](results/figures/fig4_confusion_uniparai.png) | ![Guard ROC](results/figures/fig5_cnn_guard_roc.png) |
| ![Load balancer](results/figures/fig6_load_balancer_dynamics.png) | ![Method comparison](results/figures/fig9_method_comparison_bar.png) |

---

## Contributors

- Syeda Irha Azhar Kazmi
- Zara Ali ([@Zaraalee](https://github.com/Zaraalee))

FAST-NUCES Islamabad
