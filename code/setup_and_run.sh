#!/bin/bash
# setup_and_run.sh — UniParaAI: Unified Parallel FL Framework for UAV Swarms
# 
# Full cluster setup and experiment runner.
# Run this ONLY on the MASTER node.
# Usage:  bash setup_and_run.sh [--skip-setup]
#
# --skip-setup : skip pip install (already done on all nodes)

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

SKIP_SETUP=0
for arg in "$@"; do
  [[ "$arg" == "--skip-setup" ]] && SKIP_SETUP=1
done

# Shared filesystem paths (override via environment variables)
export UAV_DATA_ROOT="${UAV_DATA_ROOT:-/shared/UAVAttackData/Simulated - OTU Survey}"
export UAV_OUT_ROOT="${UAV_OUT_ROOT:-$SCRIPT_DIR/outputs}"
mkdir -p "$UAV_OUT_ROOT"/{checkpoints,logs,plots,cnn_guard,logs/speedup_partials}

echo "════════════════════════════════════════════════════"
echo "  UniParaAI — UAV Cluster Experiment"
echo "  Data : $UAV_DATA_ROOT"
echo "  Out  : $UAV_OUT_ROOT"
echo "════════════════════════════════════════════════════"

# 1. Install dependencies 
if [[ $SKIP_SETUP -eq 0 ]]; then
  echo "[1/5] Installing Python dependencies on all nodes..."
  for node in slave1 slave2 slave3 slave4; do
    echo "  → $node"
    ssh "$node" "pip install -q -r $SCRIPT_DIR/requirements.txt" &
  done
  pip install -q -r requirements.txt
  wait
  echo "  Dependencies installed."
fi

# 2. Sync code to all nodes (rsync over SSH)
echo "[2/5] Syncing code to slave nodes..."
for node in slave1 slave2 slave3 slave4; do
  rsync -az --exclude="outputs/" --exclude="__pycache__/" \
    "$SCRIPT_DIR/" "$node:$SCRIPT_DIR/" &
done
wait
echo "  Code synced."

# 3. Run speedup benchmark (1, 2, 4 workers) 
echo "[3/5] Running speedup benchmark..."
for N in 1 2 4; do
  mpirun -np $((N+1)) --hostfile hostfile \
    -x UAV_DATA_ROOT -x UAV_OUT_ROOT \
    python "$SCRIPT_DIR/train_federated.py" \
    --benchmark --rounds 3 \
    2>&1 | tee "$UAV_OUT_ROOT/logs/benchmark_n${N}.log" || true
  # Save partial speedup record
  python run_speedup_benchmark.py --procs "$N" 2>/dev/null || true
done

# 4. Full training run (5 MPI processes) 
echo "[4/5] Running full federated training (5 processes)..."
mpirun -np 5 --hostfile hostfile \
  -x UAV_DATA_ROOT -x UAV_OUT_ROOT \
  --mca btl_tcp_if_include eth0 \
  python "$SCRIPT_DIR/train_federated.py" \
  2>&1 | tee "$UAV_OUT_ROOT/logs/full_train.log"

# 5. Generate all plots 
echo "[5/5] Generating all result plots..."
python run_speedup_benchmark.py --merge
python plot_results.py

echo ""
echo "════════════════════════════════════════════════════"
echo "  DONE. Results in: $UAV_OUT_ROOT/"
echo "  Plots  : $UAV_OUT_ROOT/plots/"
echo "  Logs   : $UAV_OUT_ROOT/logs/"
echo "  Models : $UAV_OUT_ROOT/checkpoints/"
echo "════════════════════════════════════════════════════"