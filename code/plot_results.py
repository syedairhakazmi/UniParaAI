"""
Full results visualisation: generates all professional plots for the PDC report
 (convergence, confusion matrices, per-class metrics, speedup, load balancer, summary table).

Run after training: python plot_results.py
"""

import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use ("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
warnings.filterwarnings ("ignore")

import config
from speedup_analysis import (SpeedupCollector, analyse_and_plot,
                               amdahl_speedup, gustafson_speedup)

plt.rcParams.update ({
    "figure.facecolor": "#f8f9fa", "axes.facecolor": "white",
    "axes.grid": True, "grid.color": "#e0e0e0", "grid.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold",
    "savefig.dpi": 180, "savefig.bbox": "tight",
})

BLUE  = "#457b9d"; RED   = "#e63946"; TEAL  = "#2a9d8f"
AMBER = "#f4a261"; DARK  = "#1d3557"; GREY  = "#6c757d"

def savefig (fig, name):
    path = os.path.join (config.PLOT_DIR, name)
    fig.savefig (path, dpi = 180, bbox_inches = "tight", facecolor = "#f8f9fa")
    plt.close (fig)
    print (f"  ✔ {path}")

def load_logs ():
    log_path = os.path.join (config.LOG_DIR, "training_log.json")
    hist_path =  os.path.join (config.LOG_DIR, "round_history.csv")
    if not os.path.isfile (log_path):
        print ("  No training_log.json found — run train_federated.py first.")
        return None, None
    with open (log_path) as f:
        log = json.load (f)
    hist = pd.read_csv (hist_path) if os.path.isfile (hist_path) else None
    return log, hist

def plot_convergence (hist: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots (1, 2, figsize =  (14, 5))
    fig.suptitle ("UniParaAI — VTOL Convergence (FedProx + Weighted FedAvg)",
                 fontweight = "bold")

    rnds = hist ["round"]
    ax1.plot (rnds, hist ["vtol_accuracy"]*100, color = BLUE, lw = 2.5,
             marker = "o", ms = 7, label = "VTOL Accuracy")
    ax1.axhline (68, color = AMBER, ls = "--", lw = 1.5,
                label = "Base paper 68%")
    best_acc = hist ["vtol_accuracy"].max ()*100
    best_rnd = hist.loc [hist ["vtol_accuracy"].idxmax (), "round"]
    ax1.annotate (f"Best: {best_acc:.2f}%\n (Round {best_rnd})",
                 xy =  (best_rnd, best_acc),
                 xytext =  (best_rnd+0.5, best_acc-8),
                 arrowprops = dict (arrowstyle = "->", color = RED, lw = 1.6),
                 fontsize = 10, color = RED, fontweight = "bold")
    for _, row in hist.iterrows ():
        ax1.text (row ["round"], row ["vtol_accuracy"]*100+0.5,
                 f"{row ['vtol_accuracy']*100:.1f}%",
                 ha = "center", va = "bottom", fontsize = 8, color = DARK)
    ax1.fill_between (rnds, hist ["vtol_accuracy"]*100, 68,
                     where = hist ["vtol_accuracy"]*100>68,
                     alpha = 0.15, color = TEAL, label = "Improvement over baseline")
    ax1.set_xlabel ("Communication Round"); ax1.set_ylabel ("Accuracy (%)")
    ax1.set_title ("VTOL Test Accuracy per Round"); ax1.legend (fontsize = 9)

    ax2.plot (rnds, hist ["vtol_f1"]*100, color = TEAL, lw = 2.5,
             marker = "s", ms = 7, label = "VTOL Macro F1")
    ax2.axhline (29.6, color = AMBER, ls = "--", lw = 1.5,
                label = "Baseline macro F1 29.6%")
    ax2.set_xlabel ("Communication Round"); ax2.set_ylabel ("Score (%)")
    ax2.set_title ("VTOL Macro F1 per Round"); ax2.legend (fontsize = 9)
    ax2.fill_between (rnds, hist ["vtol_f1"]*100, alpha = 0.1, color = TEAL)

    fig.tight_layout ()
    savefig (fig, "convergence_accuracy_f1.png")

def plot_round_times (hist: pd.DataFrame):
    fig, ax = plt.subplots (figsize =  (10, 5))
    bars = ax.bar (hist ["round"], hist ["round_time_s"],
                  color = BLUE, alpha = 0.85, edgecolor = "white")
    ax.axhline (hist ["round_time_s"].mean (), color = RED, ls = "--", lw = 1.6,
               label = f"Mean {hist ['round_time_s'].mean ():.1f}s")
    for bar in bars:
        ax.text (bar.get_x ()+bar.get_width ()/2, bar.get_height ()+0.1,
                f"{bar.get_height ():.1f}s", ha = "center", va = "bottom",
                fontsize = 9, color = DARK)
    ax.set_xlabel ("Round"); ax.set_ylabel ("Time (s)")
    ax.set_title ("Per-Round Training Time (MPI Cluster)")
    ax.legend ()
    savefig (fig, "round_times.png")

def plot_confusion_matrix (cm_list: list, title: str, fname: str):
    cm = np.array (cm_list)
    fig, ax = plt.subplots (figsize =  (7, 6))
    cmap = LinearSegmentedColormap.from_list ("blu", ["#f0f7ff", "#1d3557"])
    sns.heatmap (cm, annot = True, fmt = ".0f", cmap = cmap, ax = ax,
                linewidths = 0.5, linecolor = "#dddddd",
                cbar_kws = {"shrink": 0.75},
                annot_kws = {"size": 13, "weight": "bold"})
    ax.set_xticklabels (config.CLASSES, rotation = 30, ha = "right")
    ax.set_yticklabels (config.CLASSES, rotation = 0)
    row_totals = cm.sum (axis = 1, keepdims = True)
    for i in range (cm.shape [0]):
        for j in range (cm.shape [1]):
            pct = cm [i,j] / (row_totals [i,0] + 1e-9) * 100
            ax.text (j+0.5, i+0.74, f" ({pct:.1f}%)",
                    ha = "center", va = "center", fontsize = 8,
                    color = "white" if cm [i,j] > cm.max ()*0.5 else "#444")
    ax.set_xlabel ("Predicted"); ax.set_ylabel ("True")
    ax.set_title (title)
    fig.tight_layout ()
    savefig (fig, fname)

def plot_per_class_metrics (log: dict):
    # Parse classification report for per-class metrics
    report_str = log ["final_result_raw"]["report"]
    rows = []
    for line in report_str.strip ().split ("\n") [2:]:
        parts = line.split ()
        if len (parts) >=  5 and parts [0] in ["Normal","GPS","Ping"]:
            cls = parts [0] + (" " + parts [1] if parts [1] in ["Spoofing","DoS"] else "")
            rows.append (dict (Class = cls,
                             Precision = float (parts [-4])*100,
                             Recall = float (parts [-3])*100,
                             F1 = float (parts [-2])*100))

    if not rows:
        # Fallback: use stored metrics
        return

    df = pd.DataFrame (rows)
    fig, ax = plt.subplots (figsize =  (10, 5))
    x = np.arange (len (df)); w = 0.26
    b1 = ax.bar (x-w, df ["Precision"], w, color = BLUE,  label = "Precision", alpha = 0.9)
    b2 = ax.bar (x,   df ["Recall"],    w, color = RED,   label = "Recall",    alpha = 0.9)
    b3 = ax.bar (x+w, df ["F1"],        w, color = TEAL,  label = "F1 Score",  alpha = 0.9)
    for bars in [b1, b2, b3]:
        for bar in bars:
            ax.text (bar.get_x ()+bar.get_width ()/2, bar.get_height ()+0.5,
                    f"{bar.get_height ():.1f}%", ha = "center", va = "bottom",
                    fontsize = 8.5, color = DARK, fontweight = "bold")
    ax.set_xticks (x); ax.set_xticklabels (df ["Class"], fontsize = 11)
    ax.set_ylabel ("Score (%)"); ax.set_ylim (0, 115); ax.legend (fontsize = 10)
    ax.set_title ("Per-Class Metrics — VTOL Test Set (UniParaAI)")
    savefig (fig, "per_class_metrics.png")

def plot_comparison_bar (log: dict):
    """Base paper vs UniParaAI head-to-head."""
    metrics  = ["Accuracy","Precision","Recall","F1 Score"]
    base_vals =  [38.26, 52.0, 40.4, 29.6]  # reproduced baseline (3-class)
    our_res  = log ["final_result_raw"]
    our_vals = [our_res ["accuracy"]*100, our_res ["precision"]*100,
                our_res ["recall"]*100,   our_res ["f1"]*100]

    fig, ax = plt.subplots (figsize =  (11, 6))
    x = np.arange (len (metrics)); w = 0.32
    b1 = ax.bar (x-w/2, base_vals, w, color = GREY,  label = "Base FedAvg (reproduced)", alpha = 0.88)
    b2 = ax.bar (x+w/2, our_vals,  w, color = BLUE,  label = "UniParaAI (FedProx+Weighted)", alpha = 0.88)

    for bar in b1:
        ax.text (bar.get_x ()+bar.get_width ()/2, bar.get_height ()+0.6,
                f"{bar.get_height ():.1f}%", ha = "center", va = "bottom",
                fontsize = 10, color = GREY, fontweight = "bold")
    for bar in b2:
        ax.text (bar.get_x ()+bar.get_width ()/2, bar.get_height ()+0.6,
                f"{bar.get_height ():.1f}%", ha = "center", va = "bottom",
                fontsize = 10, color = BLUE, fontweight = "bold")

    for i, (bv, ov) in enumerate (zip (base_vals, our_vals)):
        delta = ov - bv
        if delta > 0:
            ax.annotate (f"+{delta:.1f}pp",
                        xy =  (i+w/2, ov), xytext =  (i+w/2, ov+5),
                        ha = "center", fontsize = 9, color = TEAL, fontweight = "bold",
                        arrowprops = dict (arrowstyle = "-", color = TEAL, lw = 0.8))

    ax.axhline (100, color = "black", ls = "--", lw = 0.8, alpha = 0.3)
    ax.set_xticks (x); ax.set_xticklabels (metrics, fontsize = 12)
    ax.set_ylabel ("Score (%)"); ax.set_ylim (0, 118)
    ax.set_title ("VTOL — UniParaAI vs Base Paper FedAvg\n"
                 "3-Class: Normal / GPS Spoofing / Ping DoS",
                 fontweight = "bold")
    ax.legend (fontsize = 10)
    savefig (fig, "comparison_base_vs_uniparaai.png")

def plot_guard_errors (log: dict):
    guard_m = log.get ("guard_metrics", {})
    errs = guard_m.get ("errors")
    preds =  guard_m.get ("predictions")
    if errs is None:
        return
    errs  = np.array (errs)
    preds = np.array (preds)

    fig, axes = plt.subplots (1, 2, figsize =  (13, 5))
    fig.suptitle ("CNN Adversarial Guard — VTOL Analysis", fontweight = "bold")

    ax = axes [0]
    ax.hist (errs [preds == 0], bins = 40, color = BLUE,  alpha = 0.7,
            label = "Normal (guard:OK)",    density = True)
    ax.hist (errs [preds == 1], bins = 40, color = RED,   alpha = 0.7,
            label = "Flagged (guard:ALERT)", density = True)
    ax.set_xlabel ("Reconstruction Error"); ax.set_ylabel ("Density")
    ax.set_title ("Guard Score Distribution"); ax.legend (fontsize = 9)

    ax = axes [1]
    gf = log.get ("guard_filter_stats", {})
    cats  = ["Total Windows", "Kept (clean)", "Flagged (attack)"]
    total = gf.get ("n_total", 1)
    flagged = gf.get ("n_flagged", 0)
    kept  = total - flagged
    vals  = [total, kept, flagged]
    colors =  [GREY, TEAL, RED]
    bars  = ax.bar (cats, vals, color = colors, alpha = 0.85, edgecolor = "white")
    for bar, val in zip (bars, vals):
        ax.text (bar.get_x ()+bar.get_width ()/2, bar.get_height ()+5,
                f"{val}", ha = "center", va = "bottom", fontsize = 11,
                fontweight = "bold", color = DARK)
    ax.set_ylabel ("Window Count")
    ax.set_title ("Guard Filtering Summary")

    fig.tight_layout ()
    savefig (fig, "cnn_guard_analysis.png")

def plot_load_balancer (log: dict):
    lb = log.get ("load_balancer_summary", {})
    history = lb.get ("history", [])
    if not history:
        return

    names = list (history [0]["ema_times"].keys ())
    rounds = list (range (1, len (history)+1))

    fig, (ax1, ax2) = plt.subplots (1, 2, figsize =  (13, 5))
    fig.suptitle ("Adaptive Load Balancer — Per-Round Stats", fontweight = "bold")

    colors_lb = [BLUE, RED, TEAL, AMBER]
    for i, name in enumerate (names):
        times = [h ["ema_times"].get (name, 1.0) for h in history]
        ax1.plot (rounds, times, color = colors_lb [i%len (colors_lb)],
                 lw = 2, marker = "o", ms = 5, label = name)
    ax1.set_xlabel ("Round"); ax1.set_ylabel ("EMA Training Time (s)")
    ax1.set_title ("Per-Client EMA Time"); ax1.legend (fontsize = 9)

    for i, name in enumerate (names):
        allocs = [h ["allocations"].get (name, 0) for h in history]
        ax2.plot (rounds, allocs, color = colors_lb [i%len (colors_lb)],
                 lw = 2, marker = "s", ms = 5, label = name)
    ax2.set_xlabel ("Round"); ax2.set_ylabel ("Window Allocation")
    ax2.set_title ("Per-Client Window Allocation"); ax2.legend (fontsize = 9)

    fig.tight_layout ()
    savefig (fig, "load_balancer_dynamics.png")

def plot_summary_table (log: dict):
    our = log ["final_result_raw"]
    filt =  log ["final_result_filtered"]
    gm  = log.get ("guard_metrics", {})
    lb  = log.get ("load_balancer_summary", {})

    fig, ax = plt.subplots (figsize =  (12, 6))
    ax.axis ("off")
    table_data = [
      ["Component",                  "Base Paper FedAvg",    "UniParaAI (Ours)"],
      ["Algorithm",                  "Vanilla FedAvg",       "FedProx + Weighted FedAvg"],
      ["Aggregation",                "Uniform weight mean",  "Val-accuracy weighted mean"],
      ["Local model",                "2-layer MLP + Sigmoid","TCN + Attention / Deep MLP"],
      ["Communication rounds",       "5",                    str (log ["n_rounds_run"])],
      ["CNN adversarial guard",      "✗",                    "✓"],
      ["Adaptive load balancer",     "✗",                    "✓"],
      ["VTOL Accuracy (3-class)",    "38.26%",
         f"{our ['accuracy']*100:.2f}%"],
      ["VTOL Macro F1",              "29.6%",
         f"{our ['f1']*100:.2f}%"],
      ["VTOL Acc (after guard)",     "N/A",
         f"{filt ['accuracy']*100:.2f}%"],
      ["Guard AUC",                  "N/A",
         f"{gm.get ('auc', 0):.4f}"],
      ["Load balancer events",       "N/A",
         str (lb.get ("rebalance_events", 0))],
    ]

    tbl = ax.table (cellText = table_data [1:],
                   colLabels = table_data [0],
                   cellLoc = "center", loc = "center")
    tbl.auto_set_font_size (False); tbl.set_fontsize (10); tbl.scale (1, 1.8)

    for (r, c), cell in tbl.get_celld ().items ():
        if r ==  0:
            cell.set_facecolor (DARK); cell.set_text_props (color = "white", weight = "bold")
        elif c ==  2 and r > 0:
            cell.set_facecolor ("#ddeaf7")
        elif c ==  1 and r > 0:
            cell.set_facecolor ("#f5f5f5")
        cell.set_edgecolor ("#cccccc")

    ax.set_title ("UniParaAI vs Base Paper — Summary Comparison",
                 fontsize = 14, fontweight = "bold", pad = 20)
    savefig (fig, "summary_comparison_table.png")

def main ():
    print ("\n" + "═"*55)
    print ("  UniParaAI — Plotting Results")
    print ("═"*55 + "\n")

    log, hist = load_logs ()
    if log is None:
        return

    print ("Generating plots ...")

    if hist is not None:
        plot_convergence (hist)
        plot_round_times (hist)

    if "final_result_raw" in log:
        cm = log ["final_result_raw"].get ("confusion_matrix")
        if cm:
            plot_confusion_matrix (cm,
                "Confusion Matrix — VTOL Test Set (UniParaAI)",
                "confusion_matrix_uniparaai.png")

        filt_cm = log ["final_result_filtered"].get ("confusion_matrix")
        if filt_cm:
            plot_confusion_matrix (filt_cm,
                "Confusion Matrix — VTOL After CNN Guard Filter",
                "confusion_matrix_after_guard.png")

        plot_per_class_metrics (log)
        plot_comparison_bar (log)

    plot_guard_errors (log)
    plot_load_balancer (log)
    plot_summary_table (log)

    # Speedup plots
    sp_path = os.path.join (config.LOG_DIR, "speedup_records.json")
    if os.path.isfile (sp_path):
        sc = SpeedupCollector (); sc.load (sp_path)
        analyse_and_plot (sc)
    else:
        print ("  ⚠  No speedup records. Run run_speedup_benchmark.py first.")

    print (f"\n  All plots saved to {config.PLOT_DIR}/")
    print ("  Done ✔\n")

if __name__ ==  "__main__":
    main ()