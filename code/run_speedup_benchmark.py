"""
Speedup Benchmark (PDC §3.2): runs FL jobs with 1, 2, and 4 workers, records
timing, then generates Amdahl's and Gustafson's plots.

Usage (run on master AFTER full training):
  python run_speedup_benchmark.py

OR run inside the MPI job with:
  mpirun -np 2 python run_speedup_benchmark.py --procs 1
  mpirun -np 3 python run_speedup_benchmark.py --procs 2
  mpirun -np 5 python run_speedup_benchmark.py --procs 4

Then merge:
  python run_speedup_benchmark.py --merge
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import warnings
warnings.filterwarnings ("ignore")

sys.path.insert (0, os.path.dirname (__file__))
import config
from speedup_analysis import SpeedupCollector, analyse_and_plot

def run_mini_fl_benchmark (n_workers: int, n_rounds: int = config.SPEEDUP_ROUNDS):
    """
    Simulate FL timing for `n_workers` clients on a single machine
    using multiprocessing (same math, different wall-clock).
    In your actual cluster: just record timings from full MPI runs.
    """
    from multiprocessing import Pool

    def fake_client_work (args):
        """Simulates local training time proportional to dataset size."""
        worker_id, n_windows, n_epochs = args
        import time, numpy as np, torch, torch.nn as nn
        np.random.seed (worker_id)
        # Simulate gradient computation
        x = torch.randn (min (n_windows, 512), 200, 64)
        net = nn.Sequential (nn.Flatten (), nn.Linear (200*64, 128), nn.ReLU (),
                            nn.Linear (128, 3))
        opt = torch.optim.Adam (net.parameters ())
        t0 = time.time ()
        for ep in range (n_epochs):
            for i in range (0, len (x), 512):
                xb = x [i : i + 512]
                y  = torch.randint (0, 3, (len (xb),))
                loss = nn.CrossEntropyLoss () (net (xb), y)
                opt.zero_grad (); loss.backward (); opt.step ()
        return time.time () - t0

    collector = SpeedupCollector ()
    round_times = []

    n_windows_per_worker = config.MAX_WINDOWS
    n_epochs = config.LOCAL_EPOCHS

    for rnd in range (1, n_rounds + 1):
        t0 = time.time ()
        args = [(i, n_windows_per_worker, n_epochs) for i in range (n_workers)]

        if n_workers ==  1:
            results = [fake_client_work (args [0])]
        else:
            with Pool (processes = n_workers) as pool:
                results = pool.map (fake_client_work, args)

        # Round time = max (client times) + communication overhead
        comm_overhead = 0.5   # seconds
        rnd_time = max (results) + comm_overhead
        round_times.append (rnd_time)
        print (f" [Benchmark n = {n_workers}] Round {rnd}: "
              f"{rnd_time:.2f}s (clients: { [f'{r:.2f}s' for r in results]})",
              flush = True)

    return round_times

def load_from_mpi_logs () -> SpeedupCollector:
    """
    Load timing data from actual MPI training logs.
    Expects: logs/speedup_records.json (written by train_federated.py)
    """
    path = os.path.join (config.LOG_DIR, "speedup_records.json")
    collector = SpeedupCollector ()
    if os.path.isfile (path):
        collector.load (path)
        print (f"  Loaded {len (collector.records)} timing records from {path}")
    return collector

def main ():
    parser = argparse.ArgumentParser ()
    parser.add_argument ("--procs", type = int, default = None,
                        help = "Number of worker processes for this run")
    parser.add_argument ("--merge", action = "store_true",
                        help = "Merge all partial records and generate plots")
    parser.add_argument ("--from-logs", action = "store_true",
                        help = "Load timing from MPI training logs and plot")
    args = parser.parse_args ()

    os.makedirs (config.LOG_DIR, exist_ok = True)
    partial_dir = os.path.join (config.LOG_DIR, "speedup_partials")
    os.makedirs (partial_dir, exist_ok = True)

    if args.from_logs:
        # Use actual MPI run timings
        collector = load_from_mpi_logs ()
        if not collector.records:
            print ("No MPI log records found. Run train_federated.py first.")
            return
        analyse_and_plot (collector)
        return

    if args.merge:
        # Merge all partial JSON files
        collector = SpeedupCollector ()
        for fname in sorted (os.listdir (partial_dir)):
            if fname.endswith (".json"):
                sub = SpeedupCollector ()
                sub.load (os.path.join (partial_dir, fname))
                collector.records.extend (sub.records)
        if not collector.records:
            print ("No partial records found. Run with --procs first.")
            return
        collector.save (os.path.join (config.LOG_DIR, "speedup_records.json"))
        analyse_and_plot (collector)
        return

    # Run a single benchmark for given n_procs
    n_procs = args.procs or 1
    print (f"\n  Running speedup benchmark: {n_procs} worker (s) "
          f"× {config.SPEEDUP_ROUNDS} rounds ...", flush = True)

    round_times = run_mini_fl_benchmark (n_procs, config.SPEEDUP_ROUNDS)

    sub = SpeedupCollector ()
    sub.record (n_procs, round_times)
    out = os.path.join (partial_dir, f"speedup_n{n_procs}.json")
    sub.save (out)
    print (f"  Saved partial record to {out}")
    print (f"  Total time: {sum (round_times):.2f}s  "
          f"Avg round: {sum (round_times)/len (round_times):.2f}s")

if __name__ ==  "__main__":
    main ()