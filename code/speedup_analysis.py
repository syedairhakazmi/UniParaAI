"""
Amdahl's and Gustafson's Law analysis (PDC §3.2): measures wall-clock speedup at
1 / 2 / 4 MPI processes, fits theoretical curves, and produces comparison plots and tables.
"""

import time
import json
import numpy as np
import matplotlib
matplotlib.use ("Agg")
import matplotlib.pyplot as plt
from typing import Dict, List
import config

# Theoretical laws
def amdahl_speedup (p: float, n: int) -> float:
    """S (n) = 1 / ((1-p) + p/n)"""
    return 1.0 / ((1 - p) + p / n)

def gustafson_speedup (p: float, n: int) -> float:
    """S (n) = n - (1-p)* (n-1)"""
    return n - (1 - p) * (n - 1)

def estimate_parallel_fraction (t1: float, tn: float, n: int) -> float:
    """Estimate p from measured T (1) and T (n)."""
    s = t1 / tn
    if s >=  n:
        return 0.99
    return (1 - 1/s) / (1 - 1/n + 1e-12)

# Timing collector
class SpeedupCollector:
    """
    Collects timing data during actual FL runs at different process counts.
    Called from main training loop.
    """
    def __init__ (self):
        self.records: List [dict] = []   # {n_procs, round_times, total_time}

    def record (self, n_procs: int, round_times: List [float]):
        total = sum (round_times)
        self.records.append (dict (
            n_procs = n_procs,
            round_times = round_times,
            total_time = total,
            avg_round = total / len (round_times),
        ))

    def compute_speedup (self) -> Dict [int, float]:
        """Compute actual speedup relative to n_procs = 1."""
        baseline = next ((r for r in self.records if r ["n_procs"] ==  1), None)
        if baseline is None:
            # Use the run with fewest processes as baseline
            baseline = min (self.records, key = lambda r: r ["n_procs"])
        t1 = baseline ["total_time"]
        return {r ["n_procs"]: t1 / r ["total_time"] for r in self.records}

    def save (self, path: str):
        with open (path, "w") as f:
            json.dump (self.records, f, indent = 2)

    def load (self, path: str):
        with open (path) as f:
            self.records = json.load (f)

# Analysis + Plots
def analyse_and_plot (collector: SpeedupCollector,
                     out_dir: str = config.PLOT_DIR,
                     parallel_frac: float = config.AMDAHL_PARALLEL):
    """
    Generate:
      1. speedup_amdahl_gustafson.png — theoretical + actual speedup curves
      2. round_time_bar.png           — per-round time by n_procs
      3. speedup_table.csv            — numeric summary
    """
    if not collector.records:
        print (" [Speedup] No timing records — skipping analysis.")
        return

    actual_speedup = collector.compute_speedup ()
    n_list = sorted (actual_speedup.keys ())
    t1_rec  = next ((r for r in collector.records
                    if r ["n_procs"] ==  min (n_list)), collector.records [0])
    t1      = t1_rec ["total_time"]

    # Estimate p from data if we have >= 2 points
    if len (n_list) >=  2:
        tn_rec = next (r for r in collector.records
                      if r ["n_procs"] ==  max (n_list))
        p_est = estimate_parallel_fraction (t1, tn_rec ["total_time"], max (n_list))
        p_est = max (0.5, min (0.999, p_est))
        print (f" [Speedup] Estimated parallel fraction p = {p_est:.3f}")
    else:
        p_est = parallel_frac

    plt.style.use ("seaborn-v0_8-whitegrid")

    # Plot 1: Amdahl + Gustafson + Actual
    fig, ax = plt.subplots (figsize =  (9, 6))
    n_range = np.linspace (1, max (max (n_list), 4) * 1.1, 200)

    amdahl_curve  = [amdahl_speedup (p_est, n)   for n in n_range]
    gustafson_curve = [gustafson_speedup (p_est, n) for n in n_range]
    linear_curve  = n_range

    ax.plot (n_range, linear_curve,     "k--", lw = 1.2, alpha = 0.5,
            label = "Linear (ideal)")
    ax.plot (n_range, amdahl_curve,     color = "#e63946", lw = 2.2,
            label = f"Amdahl's Law (p = {p_est:.2f})")
    ax.plot (n_range, gustafson_curve,  color = "#2a9d8f", lw = 2.2,
            label = f"Gustafson's Law (p = {p_est:.2f})")

    x_act = list (actual_speedup.keys ())
    y_act = [actual_speedup [n] for n in x_act]
    ax.scatter (x_act, y_act, s = 120, color = "#457b9d", zorder = 5,
               label = "Actual (measured)", marker = "D")
    for n, s in zip (x_act, y_act):
        ax.annotate (f"{s:.2f}×", (n, s),
                    textcoords = "offset points", xytext =  (8, 5),
                    fontsize = 10, color = "#1d3557", fontweight = "bold")

    ax.set_xlabel ("Number of MPI Processes (N)", fontsize = 12)
    ax.set_ylabel ("Speedup S (N)", fontsize = 12)
    ax.set_title ("UniParaAI UAV — Speedup Analysis\n"
                 "Amdahl's Law vs Gustafson's Law vs Actual",
                 fontsize = 13, fontweight = "bold")
    ax.legend (fontsize = 10)
    ax.set_xlim (0.8, max (max (n_list), 4) * 1.15)
    ax.set_ylim (0.8, max (max (y_act) * 1.3, max (amdahl_curve [-1], 2.5)))
    fig.tight_layout ()
    p1 = f"{out_dir}/speedup_amdahl_gustafson.png"
    fig.savefig (p1, dpi = 160, bbox_inches = "tight")
    plt.close (fig)
    print (f" [Speedup] Saved {p1}")

    # Plot 2: Per-round time bars
    fig, ax = plt.subplots (figsize =  (10, 5))
    colors = ["#e63946", "#457b9d", "#2a9d8f", "#f4a261"]
    for i, rec in enumerate (sorted (collector.records,
                                   key = lambda r: r ["n_procs"])):
        rounds = list (range (1, len (rec ["round_times"]) + 1))
        ax.bar ([r + i * 0.2 for r in rounds],
               rec ["round_times"],
               width = 0.18, color = colors [i % len (colors)], alpha = 0.85,
               label = f"{rec ['n_procs']} processes")

    ax.set_xlabel ("Communication Round", fontsize = 12)
    ax.set_ylabel ("Time (s)", fontsize = 12)
    ax.set_title ("Per-Round Training Time by Process Count",
                 fontsize = 13, fontweight = "bold")
    ax.legend (fontsize = 10)
    fig.tight_layout ()
    p2 = f"{out_dir}/speedup_round_times.png"
    fig.savefig (p2, dpi = 160, bbox_inches = "tight")
    plt.close (fig)
    print (f" [Speedup] Saved {p2}")

    # CSV table
    import pandas as pd
    rows = []
    for rec in sorted (collector.records, key = lambda r: r ["n_procs"]):
        n = rec ["n_procs"]
        sp = actual_speedup [n]
        rows.append ({
            "n_processes": n,
            "total_time_s": round (rec ["total_time"], 2),
            "avg_round_s":  round (rec ["avg_round"], 2),
            "actual_speedup": round (sp, 3),
            "amdahl_theoretical": round (amdahl_speedup (p_est, n), 3),
            "gustafson_theoretical": round (gustafson_speedup (p_est, n), 3),
            "efficiency_pct": round (sp / n * 100, 1),
        })
    df = pd.DataFrame (rows)
    csv_path = f"{out_dir}/speedup_table.csv"
    df.to_csv (csv_path, index = False)
    print (f" [Speedup] Table saved to {csv_path}")
    print (df.to_string (index = False))
    return df