"""
Standalone evaluation script (run on master only): loads saved best_global_model.pt
and VTOL data, regenerates all metrics, and optionally runs SHAP feature importance.

Usage: python evaluate.py [--guard][--shap]
"""

import os, sys, json, argparse, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, classification_report, confusion_matrix,
                              roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize, StandardScaler
warnings.filterwarnings ("ignore")

sys.path.insert (0, os.path.dirname (__file__))
import config
from models import build_model
from cnn_guard import AdversarialGuard
from data_loader import load_vtol_test

device = torch.device ("cuda" if torch.cuda.is_available () else "cpu")

def load_best_model (input_dim: int) -> nn.Module:
    ckpt = os.path.join (config.CKPT_DIR, "best_global_model.pt")
    if not os.path.isfile (ckpt):
        raise FileNotFoundError (f"No checkpoint at {ckpt}. Run training first.")
    model = build_model (input_dim)
    model.load_state_dict (torch.load (ckpt, map_location = device))
    model.eval ().to (device)
    print (f"  Loaded model from {ckpt}")
    return model

def full_evaluate (model, X_test, y_test):
    loader = DataLoader (TensorDataset (torch.tensor (X_test, dtype = torch.float32)),
                        batch_size = 512, shuffle = False)
    all_logits, all_preds = [], []
    with torch.no_grad ():
        for (xb,) in loader:
            xb = xb.to (device)
            lgts = model (xb)
            all_logits.append (lgts.cpu ().numpy ())
            all_preds.extend (lgts.argmax (1).cpu ().numpy ())

    logits = np.concatenate (all_logits, axis = 0)
    probs  = torch.softmax (torch.tensor (logits), dim = 1).numpy ()
    y_pred = np.array (all_preds)

    acc  = accuracy_score (y_test, y_pred)
    prec = precision_score (y_test, y_pred, average = "macro", zero_division = 0)
    rec  = recall_score (y_test, y_pred, average = "macro", zero_division = 0)
    f1   = f1_score (y_test, y_pred, average = "macro", zero_division = 0)
    cm   = confusion_matrix (y_test, y_pred)
    rpt  = classification_report (y_test, y_pred,
                                  target_names = config.CLASSES, zero_division = 0)

    # ROC / AUC (one-vs-rest)
    y_bin = label_binarize (y_test, classes = list (range (config.N_CLASSES)))
    aucs  = {}
    for i, cls in enumerate (config.CLASSES):
        try:
            aucs [cls] = roc_auc_score (y_bin [:, i], probs [:, i])
        except Exception:
            aucs [cls] = float ("nan")

    print ("\n" + " = "*55)
    print ("  VTOL TEST RESULTS — UniParaAI Global Model")
    print (" = "*55)
    print (rpt)
    print (f"  Confusion Matrix:\n{cm}")
    print (f"\n  ROC AUC (one-vs-rest):")
    for cls, auc in aucs.items ():
        print (f"    {cls}: {auc:.4f}")

    return dict (accuracy = acc, precision = prec, recall = rec, f1 = f1,
                confusion_matrix = cm.tolist (), report = rpt,
                auc = aucs, probs = probs.tolist (), y_pred = y_pred.tolist ())

def run_shap (model, X_test, feat_names):
    """SHAP analysis on the global model (PDC §4A interpretability)."""
    try:
        import shap
    except ImportError:
        print ("  pip install shap to enable SHAP analysis.")
        return

    print ("\n  Running SHAP analysis (kernel SHAP, 100 background samples)...")
    model.eval ().cpu ()

    # Mean-pool windows for SHAP (works on 2D input)
    X_2d = X_test.mean (axis = 1)   # (N, F)
    bg   = X_2d [np.random.choice (len (X_2d), 100, replace = False)]
    test_sample = X_2d [:200]

    def predict_fn (x):
        xt = torch.tensor (x, dtype = torch.float32).unsqueeze (1)
        xt = xt.expand (-1, config.WINDOW_LEN, -1)
        with torch.no_grad ():
            return torch.softmax (model (xt), dim = 1).numpy ()

    explainer = shap.KernelExplainer (predict_fn, bg)
    shap_vals = explainer.shap_values (test_sample, nsamples = 50)

    # Summary plot
    import matplotlib.pyplot as plt
    plt.style.use ("seaborn-v0_8-whitegrid")
    for i, cls in enumerate (config.CLASSES):
        shap.summary_plot (shap_vals [i], test_sample,
                          feature_names = feat_names, show = False)
        plt.title (f"SHAP Feature Importance — {cls}")
        plt.tight_layout ()
        plt.savefig (
            os.path.join (config.PLOT_DIR, f"shap_{cls.replace (' ','_')}.png"),
            dpi = 150, bbox_inches = "tight")
        plt.close ()
        print (f"  SHAP plot saved for class: {cls}")

def main ():
    parser = argparse.ArgumentParser ()
    parser.add_argument ("--guard", action = "store_true",
                        help = "Also evaluate CNN guard")
    parser.add_argument ("--shap",  action = "store_true",
                        help = "Run SHAP analysis")
    args = parser.parse_args ()

    # Load common feats from log
    log_path = os.path.join (config.LOG_DIR, "training_log.json")
    if not os.path.isfile (log_path):
        print ("No training log found. Run train_federated.py first.")
        return

    with open (log_path) as f:
        log = json.load (f)

    # Reload VTOL test data using common_feats stored in the training log
    print ("  Loading VTOL test set...")
    X_test, y_test, scaler = load_vtol_test (
        common_feats = log.get ("common_feats", []))

    input_dim = X_test.shape [2]
    model     = load_best_model (input_dim)

    result = full_evaluate (model, X_test, y_test)

    # Save full metrics
    out_path = os.path.join (config.LOG_DIR, "final_eval_metrics.json")
    with open (out_path, "w") as f:
        json.dump ({k: v for k, v in result.items ()
                   if k not in ["probs","y_pred"]}, f, indent = 2, default = str)
    print (f"\n  Metrics saved to {out_path}")

    # Save predictions CSV
    pred_df = pd.DataFrame ({
        "y_true": y_test,
        "y_pred": result ["y_pred"],
        **{f"prob_{config.CLASSES [i]}": np.array (result ["probs"]) [:,i]
           for i in range (config.N_CLASSES)}
    })
    pred_df.to_csv (os.path.join (config.LOG_DIR, "predictions.csv"), index = False)
    print (f"  Predictions saved to {config.LOG_DIR}/predictions.csv")

    if args.guard:
        guard_meta = os.path.join (config.GUARD_DIR, "guard_meta.json")
        if os.path.isfile (guard_meta):
            guard = AdversarialGuard (input_dim, device)
            guard.load (guard_meta)
            guard.evaluate (X_test, y_test)
        else:
            print ("  No guard checkpoint found.")

    if args.shap:
        run_shap (model, X_test, [f"feat_{i}" for i in range (input_dim)])

if __name__ ==  "__main__":
    main ()