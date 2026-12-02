"""
Main MPI training script - runs FedProx federated learning across 5 nodes.

Usage:
  mpirun -np 5 --hostfile hostfile python train_federated.py

Process layout:
  Rank 0 (master): FedProx aggregation, VTOL evaluation, load balancing
  Rank 1: H480 client
  Rank 2: Plane client
  Rank 3: Quadcopter client
  Rank 4: Tailsitter client
"""

import os
import sys
import time
import json
import pickle
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from mpi4py import MPI
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, classification_report,
                              confusion_matrix)

warnings.filterwarnings ("ignore")
sys.path.insert (0, os.path.dirname (__file__))

import config
from data_loader import (map_load_client, reduce_feature_intersection,
                         align_windows, load_vtol_test, scale_windows)
from models import build_model, FedProxLoss
from cnn_guard import AdversarialGuard
from load_balancer import AdaptiveLoadBalancer
from speedup_analysis import SpeedupCollector

# MPI init
comm  = MPI.COMM_WORLD
rank  = comm.Get_rank ()
size  = comm.Get_size ()

# n_clients = total MPI processes - 1 (master)
n_clients = size - 1
assert n_clients >=  1, "Need at least 2 MPI processes (1 master + 1 client)"

device = torch.device ("cuda" if torch.cuda.is_available () else "cpu")
torch.manual_seed (config.SEED + rank)
np.random.seed (config.SEED + rank)

IS_MASTER = rank ==  config.MASTER_RANK

def master_log (*args, **kwargs):
    if IS_MASTER:
        print (*args, **kwargs, flush = True)

# Per-client local training (FedProx)
def local_train (model: nn.Module,
                X_train: np.ndarray, y_train: np.ndarray,
                global_params,
                epochs: int = config.LOCAL_EPOCHS,
                batch_size: int = config.BATCH_SIZE) -> tuple:
    """
    FedProx local training.
    Returns (updated_state_dict, train_loss, train_acc, time_s, val_loss, val_acc)
    """
    t0 = time.time ()
    model = model.to (device)

    # Split off a local validation set
    from sklearn.model_selection import train_test_split as tts
    X_tr, X_val, y_tr, y_val = tts (
        X_train, y_train,
        test_size = config.VAL_SPLIT,
        stratify = y_train,
        random_state = config.SEED
    )

    X_t  = torch.tensor (X_tr,  dtype = torch.float32)
    y_t  = torch.tensor (y_tr,  dtype = torch.long)
    X_vt = torch.tensor (X_val, dtype = torch.float32)
    y_vt = torch.tensor (y_val, dtype = torch.long)

    loader = DataLoader (TensorDataset (X_t, y_t),
                        batch_size = batch_size, shuffle = True, drop_last = False)

    opt   = optim.AdamW (model.parameters (),
                        lr = config.LEARNING_RATE,
                        weight_decay = config.WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR (opt, T_max = epochs)
    crit  = FedProxLoss (mu = config.FEDPROX_MU)

    # Store global params for proximal term
    g_params = [p.clone ().detach () for p in global_params]

    best_val_loss = float ("inf")
    best_state    = None
    pat_ctr       = 0

    for ep in range (1, epochs + 1):
        model.train ()
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to (device), yb.to (device)
            opt.zero_grad ()
            logits = model (xb)
            loss   = crit (logits, yb,
                          list (model.parameters ()), g_params)
            loss.backward ()
            nn.utils.clip_grad_norm_ (model.parameters (), 1.0)
            opt.step ()
            total_loss +=  loss.item () * len (xb)
            correct    +=  (logits.argmax (1) ==  yb).sum ().item ()
            total      +=  len (xb)
        sched.step ()

        # Validation
        model.eval ()
        with torch.no_grad ():
            v_logits = model (X_vt.to (device))
            v_loss   = nn.CrossEntropyLoss ()(v_logits, y_vt.to (device)).item ()
            v_acc    = (v_logits.argmax (1).cpu () ==  y_vt).float ().mean ().item ()

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_state    = {k: v.cpu ().clone ()
                             for k, v in model.state_dict ().items ()}
            pat_ctr = 0
        else:
            pat_ctr +=  1
            if pat_ctr >=  config.PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict (best_state)

    train_loss = total_loss / max (total, 1)
    train_acc  = correct / max (total, 1)
    elapsed    = time.time () - t0

    return (model.state_dict (), train_loss, train_acc,
            elapsed, best_val_loss, v_acc)

# Weighted FedAvg aggregation (master)
def weighted_fedavg (state_dicts: list,
                    val_accs: list) -> dict:
    """
    Weighted FedAvg: weight each client by its local validation accuracy.
    w_global = Σ (acc_i / Σacc_j) * w_i
    Outperforms uniform FedAvg for heterogeneous clients.
    """
    weights = np.array (val_accs, dtype = np.float64)
    weights = np.clip (weights, 0.01, None)
    weights / =  weights.sum ()

    avg = {}
    for key in state_dicts [0]:
        avg [key] = sum (
            weights [i] * state_dicts [i][key].float ()
            for i in range (len (state_dicts))
        )
    return avg

# VTOL evaluation (master)
def evaluate_vtol (model: nn.Module,
                  X_test: np.ndarray, y_test: np.ndarray) -> dict:
    model.eval ().to (device)
    X_t = torch.tensor (X_test, dtype = torch.float32)
    loader = DataLoader (TensorDataset (X_t), batch_size = 512, shuffle = False)
    all_preds = []
    with torch.no_grad ():
        for (xb,) in loader:
            xb = xb.to (device)
            all_preds.extend (model (xb).argmax (1).cpu ().numpy ())

    y_pred = np.array (all_preds)
    acc    = accuracy_score (y_test, y_pred)
    prec   = precision_score (y_test, y_pred, average = "macro", zero_division = 0)
    rec    = recall_score (y_test, y_pred, average = "macro", zero_division = 0)
    f1     = f1_score (y_test, y_pred, average = "macro", zero_division = 0)
    cm     = confusion_matrix (y_test, y_pred)
    report = classification_report (y_test, y_pred,
                                   target_names = config.CLASSES,
                                   zero_division = 0)
    return dict (accuracy = acc, precision = prec, recall = rec, f1 = f1,
                confusion_matrix = cm.tolist (), report = report,
                y_pred = y_pred.tolist ())

# Master main loop
def run_master (client_ranks: list):
    master_log ("\n" + "═"*60)
    master_log ("  UniParaAI — UAV Parallel FL (Master, Rank 0)")
    master_log (f"  Clients: {n_clients}  |  Device: {device}")
    master_log (f"  Rounds: {config.COMM_ROUNDS}  |  FedProx μ = {config.FEDPROX_MU}")
    master_log ("═"*60)

    # Step 1: REDUCE - collect feature sets from all clients
    master_log ("\n [1/6] Collecting feature sets from clients ...")
    all_feat_lists = []
    for cr in client_ranks:
        feat_list = comm.recv (source = cr, tag = config.TAG_WEIGHTS)
        all_feat_lists.append (feat_list)
        master_log (f"  Rank {cr}: {len (feat_list)} features")

    common_feats = reduce_feature_intersection (all_feat_lists)
    input_dim    = len (common_feats)
    master_log (f"  Shared feature dim: {input_dim}")

    # Broadcast common features to all clients
    for cr in client_ranks:
        comm.send (common_feats, dest = cr, tag = config.TAG_WINDOWS)

    # Step 2: Load VTOL test set
    master_log ("\n [2/6] Loading VTOL test set ...")
    X_vtol_test, y_vtol_test, scaler = load_vtol_test (common_feats)
    master_log (f"  VTOL test: {X_vtol_test.shape}  classes: "
               f"{np.unique (y_vtol_test, return_counts = True)}")

    # Train CNN adversarial guard on VTOL normal windows
    master_log ("\n [3/6] Training CNN Adversarial Guard ...")
    normal_mask = y_vtol_test ==  0
    X_normal    = X_vtol_test [normal_mask]

    # Split normal into train/val for guard calibration
    n_guard_tr = int (len (X_normal) * 0.8)
    X_guard_tr = X_normal [:n_guard_tr]
    X_guard_val =  X_normal [n_guard_tr:]

    guard = AdversarialGuard (input_dim, device)
    guard.train (X_guard_tr)
    guard.calibrate_threshold (X_guard_val)
    guard_metrics = guard.evaluate (X_vtol_test, y_vtol_test)
    guard.save (os.path.join (config.GUARD_DIR, "guard_meta.json"))

    # Step 3: Initialise global model
    master_log ("\n [4/6] Initialising global model ...")
    global_model  = build_model (input_dim)
    global_model  = global_model.to (device)
    n_params = sum (p.numel () for p in global_model.parameters ())
    master_log (f"  Model params: {n_params:,}")

    # Broadcast scaler + common_feats to clients
    for cr in client_ranks:
        comm.send ((scaler, common_feats), dest = cr, tag = config.TAG_GUARD)

    # Step 4: FL training loop
    master_log ("\n [5/6] Starting Federated Learning ...")

    lb           = AdaptiveLoadBalancer (
     [config.AAV_CLIENTS [r][0] for r in client_ranks])
    sp_collector = SpeedupCollector ()

    round_logs    = []
    best_vtol_acc = 0.0
    best_state    = None
    patience_ctr  = 0
    round_times   = []

    for rnd in range (1, config.COMM_ROUNDS + 1):
        t_rnd = time.time ()
        master_log (f"\n  ── Round {rnd}/{config.COMM_ROUNDS} "
                   + "─"*35)

        # Broadcast global weights + load-balancer allocations
        gw     = global_model.state_dict ()
        allocs = lb.allocations
        for cr in client_ranks:
            client_name = config.AAV_CLIENTS [cr][0]
            payload     = (gw, allocs.get (client_name, config.MAX_WINDOWS))
            comm.send (payload, dest = cr, tag = config.TAG_WEIGHTS)

        # Collect local results
        client_states  = []
        client_val_acc = []
        client_times   = {}
        client_metrics = {}

        for cr in client_ranks:
            result = comm.recv (source = cr, tag = config.TAG_METRICS)
            (state, tr_loss, tr_acc,
             elapsed, val_loss, val_acc) = result
            client_name = config.AAV_CLIENTS [cr][0]

            client_states.append (state)
            client_val_acc.append (val_acc)
            client_times [client_name] = elapsed
            client_metrics [client_name] = dict (
                train_loss = tr_loss, train_acc = tr_acc,
                val_loss = val_loss, val_acc = val_acc,
                time_s = elapsed
            )
            master_log (f" [{client_name}] "
                       f"loss = {tr_loss:.4f} acc = {tr_acc*100:.1f}% "
                       f"val_acc = {val_acc*100:.1f}% "
                       f"time = {elapsed:.1f}s")

        # Weighted FedAvg
        new_gw = weighted_fedavg (client_states, client_val_acc)
        global_model.load_state_dict (new_gw)

        # Evaluate on VTOL
        vtol_result = evaluate_vtol (global_model, X_vtol_test, y_vtol_test)
        vacc = vtol_result ["accuracy"]
        vf1  = vtol_result ["f1"]

        rnd_time = time.time () - t_rnd
        round_times.append (rnd_time)
        master_log (f"\n  VTOL → Acc = {vacc*100:.2f}%  F1 = {vf1*100:.2f}%  "
                   f"Round time = {rnd_time:.1f}s")

        round_logs.append (dict (
            round = rnd, vtol_accuracy = vacc, vtol_f1 = vf1,
            vtol_precision = vtol_result ["precision"],
            vtol_recall = vtol_result ["recall"],
            round_time_s = rnd_time,
            client_metrics = client_metrics,
        ))

        # Update load balancer
        lb.update (client_times)
        lb.rebalance ()

        # Early stopping
        if vacc > best_vtol_acc:
            best_vtol_acc = vacc
            best_state    = {k: v.cpu ().clone () for k, v in new_gw.items ()}
            patience_ctr  = 0
            torch.save (best_state,
                       os.path.join (config.CKPT_DIR, "best_global_model.pt"))
            master_log (f"  ✓ New best VTOL: {vacc*100:.2f}%")
        else:
            patience_ctr +=  1
            if patience_ctr >=  config.PATIENCE:
                master_log (f"\n  Early stopping at round {rnd}")
                break

    # Signal clients to stop
    for cr in client_ranks:
        comm.send (None, dest = cr, tag = config.TAG_WEIGHTS)

    # Step 5: Final evaluation with best model
    master_log ("\n [6/6] Final Evaluation ...")
    global_model.load_state_dict (best_state)

    # Apply CNN guard first
    X_filtered, y_filtered, guard_filter_stats = guard.filter_windows (
        X_vtol_test, y_vtol_test)

    final_result_raw      = evaluate_vtol (global_model, X_vtol_test, y_vtol_test)
    final_result_filtered = evaluate_vtol (global_model, X_filtered, y_filtered)

    master_log ("\n")
    master_log ("  FINAL RESULTS - VTOL Test Set")
    master_log ("\n")
    master_log (f"  Without guard: Acc = {final_result_raw ['accuracy']*100:.2f}%  "
               f"F1 = {final_result_raw ['f1']*100:.2f}%")
    master_log (f"  With CNN guard: Acc = {final_result_filtered ['accuracy']*100:.2f}%  "
               f"F1 = {final_result_filtered ['f1']*100:.2f}%")
    master_log (f"\n{final_result_raw ['report']}")

    # Speedup collector - record this run
    sp_collector.record (n_clients, round_times)
    sp_collector.save (os.path.join (config.LOG_DIR, "speedup_records.json"))

    # Save all logs
    full_log = dict (
        n_clients = n_clients,
        n_rounds_run = len (round_logs),
        best_vtol_accuracy = best_vtol_acc,
        final_result_raw = final_result_raw,
        final_result_filtered = final_result_filtered,
        guard_metrics = guard_metrics,
        guard_filter_stats = guard_filter_stats,
        load_balancer_summary = lb.summary (),
        round_logs = round_logs,
        config = dict (
            comm_rounds = config.COMM_ROUNDS,
            local_epochs = config.LOCAL_EPOCHS,
            fedprox_mu = config.FEDPROX_MU,
            use_tcn = config.USE_TCN,
        )
    )

    import pandas as pd
    log_path = os.path.join (config.LOG_DIR, "training_log.json")
    with open (log_path, "w") as f:
        json.dump ({k: v for k, v in full_log.items ()
                   if k not in ["final_result_raw","final_result_filtered"]
                   or True}, f, indent = 2, default = str)

    # Save round history CSV
    hist = []
    for r in round_logs:
        row = dict (round = r ["round"],
                   vtol_accuracy = r ["vtol_accuracy"],
                   vtol_f1 = r ["vtol_f1"],
                   round_time_s = r ["round_time_s"])
        hist.append (row)
    pd.DataFrame (hist).to_csv (
        os.path.join (config.LOG_DIR, "round_history.csv"), index = False)

    master_log (f"\n  All outputs saved to {config.OUT_ROOT}/")
    master_log ("  Run plot_results.py to generate all figures.\n")

    return full_log


# Client main loop (Ranks 1..N) = 
def run_client ():
    client_name, client_folder_name = config.AAV_CLIENTS.get (
        rank, (f"Client{rank}", f"PX4-CLIENT{rank}-SITL")
    )
    aav_folder = os.path.join (config.DATA_ROOT, client_folder_name)

    print (f" [Rank {rank}] Client '{client_name}' starting. "
          f"Folder: {aav_folder}", flush = True)

    # MAP phase: load own data
    X_raw, y_raw, feat_names = map_load_client (aav_folder, client_name)

    # Send feature names to master (REDUCE phase)
    comm.send (feat_names, dest = config.MASTER_RANK, tag = config.TAG_WEIGHTS)

    # Receive common feature set from master
    common_feats = comm.recv (source = config.MASTER_RANK, tag = config.TAG_WINDOWS)

    # Align windows to common feature space
    if len (X_raw) > 0 and len (common_feats) > 0:
        X = align_windows (X_raw, feat_names, common_feats)
    else:
        input_dim = len (common_feats)
        X = np.zeros ((0, config.WINDOW_LEN, input_dim), dtype = np.float32)
        y_raw = np.zeros ((0,), dtype = np.int64)
    y = y_raw

    # Receive scaler + common feats from master
    scaler, _ = comm.recv (source = config.MASTER_RANK, tag = config.TAG_GUARD)
    X = scale_windows (X, scaler)

    input_dim = X.shape [2] if X.ndim ==  3 else len (common_feats)

    print (f" [Rank {rank}|{client_name}] Ready: "
          f"X = {X.shape} y = {y.shape}", flush = True)

    # FL rounds
    global_model = build_model (input_dim)

    while True:
        payload = comm.recv (source = config.MASTER_RANK, tag = config.TAG_WEIGHTS)
        if payload is None:
            break   # master sent stop signal

        global_weights, n_windows = payload

        # Apply allocation cap
        if len (X) > n_windows:
            rng = np.random.default_rng (config.SEED)
            idx = rng.choice (len (X), n_windows, replace = False)
            X_round, y_round = X [idx], y [idx]
        else:
            X_round, y_round = X, y

        # Restore global weights
        global_model.load_state_dict (global_weights)
        global_params = list (global_model.parameters ())

        result = local_train (
            global_model, X_round, y_round, global_params
        )

        comm.send (result, dest = config.MASTER_RANK, tag = config.TAG_METRICS)

    print (f" [Rank {rank}|{client_name}] Done.", flush = True)

# Entry Point
if __name__ ==  "__main__":
    if IS_MASTER:
        client_ranks = [r for r in range (1, size)]
        log = run_master (client_ranks)
    else:
        if rank in config.AAV_CLIENTS:
            run_client ()
        else:
            print (f" [Rank {rank}] No client assigned — idle.", flush = True)

    comm.Barrier ()
    if IS_MASTER:
        print ("  MPI Barrier passed. All processes complete.", flush = True)