"""
CNN adversarial guard - convolutional autoencoder pre-filter for anomalous
sensor windows before passing data to the FL classifier.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, classification_report
import config

# Autoencoder Architecture
class ConvEncoder (nn.Module):
    def __init__ (self, n_features: int, latent_dim: int = 32):
        super ().__init__ ()
        self.net = nn.Sequential (
            nn.Conv1d (n_features, 64, kernel_size = 3, padding = 1),
            nn.BatchNorm1d (64), nn.ReLU (),
            nn.Conv1d (64, 32, kernel_size = 3, padding = 1),
            nn.BatchNorm1d (32), nn.ReLU (),
            nn.AdaptiveAvgPool1d (8),
            nn.Flatten (),
            nn.Linear (256, latent_dim),
            nn.ReLU (),
        )

    def forward (self, x):
        return self.net (x)

class ConvDecoder (nn.Module):
    def __init__ (self, n_features: int, latent_dim: int = 32,
                 seq_len: int = config.WINDOW_LEN):
        super ().__init__ ()
        self.seq_len = seq_len
        self.fc = nn.Sequential (
            nn.Linear (latent_dim, 256), nn.ReLU (),
        )
        self.conv = nn.Sequential (
            nn.ConvTranspose1d (32, 64, kernel_size = 3, padding = 1),
            nn.BatchNorm1d (64), nn.ReLU (),
            nn.ConvTranspose1d (64, n_features, kernel_size = 3, padding = 1),
        )

    def forward (self, z, seq_len = None):
        T = seq_len or self.seq_len
        x = self.fc (z)                         # (B, 256)
        x = x.view (x.size (0), 32, 8)           # (B, 32, 8)
        x = torch.nn.functional.interpolate (x, size = T, mode = 'linear',
                                             align_corners = False)
        return self.conv (x)                     # (B, F, T)

class CNNAutoencoder (nn.Module):
    def __init__ (self, n_features: int, latent_dim: int = 32,
                 seq_len: int = config.WINDOW_LEN):
        super ().__init__ ()
        self.encoder = ConvEncoder (n_features, latent_dim)
        self.decoder = ConvDecoder (n_features, latent_dim, seq_len)

    def forward (self, x):
        # x: (B, T, F) → transpose → (B, F, T)
        xt = x.permute (0, 2, 1)
        z  = self.encoder (xt)
        xr = self.decoder (z, x.shape [1])      # (B, F, T)
        return xr.permute (0, 2, 1)             # (B, T, F)

    def reconstruction_error (self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample MSE reconstruction error."""
        xr  = self (x)
        err = ((x - xr) ** 2).mean (dim =  [1, 2])   # (B,)
        return err

# Training
class AdversarialGuard:
    def __init__ (self, n_features: int, device: torch.device,
                 latent_dim: int = 32):
        self.device     = device
        self.model      = CNNAutoencoder (n_features, latent_dim).to (device)
        self.threshold  = None
        self.n_features = n_features

    def train (self, X_normal: np.ndarray,
              epochs: int = config.GUARD_EPOCHS,
              batch_size: int = config.GUARD_BATCH,
              lr: float = config.GUARD_LR):
        """Train autoencoder on normal VTOL windows only."""
        print (f"\n [CNN Guard] Training on {len (X_normal)} normal windows "
              f" ({epochs} epochs) ...", flush = True)
        t0 = time.time ()

        X_t = torch.tensor (X_normal, dtype = torch.float32)
        loader = DataLoader (TensorDataset (X_t), batch_size = batch_size,
                            shuffle = True, drop_last = True)

        opt   = optim.Adam (self.model.parameters (), lr = lr)
        sched = optim.lr_scheduler.CosineAnnealingLR (opt, T_max = epochs)
        crit  = nn.MSELoss ()

        self.model.train ()
        for ep in range (1, epochs + 1):
            total_loss = 0.0
            for (xb,) in loader:
                xb = xb.to (self.device)
                opt.zero_grad ()
                xr = self.model (xb)
                loss = crit (xr, xb)
                loss.backward ()
                nn.utils.clip_grad_norm_ (self.model.parameters (), 1.0)
                opt.step ()
                total_loss +=  loss.item () * len (xb)
            sched.step ()
            if ep % 5 ==  0 or ep ==  1:
                print (f"    Ep {ep:3d}/{epochs} | loss {total_loss/len (X_normal):.5f}",
                      flush = True)

        elapsed = time.time () - t0
        print (f" [CNN Guard] Training done in {elapsed:.1f}s", flush = True)

    def calibrate_threshold (self, X_normal_val: np.ndarray,
                            n_sigma: float = 3.0):
        """Set threshold = mean + n_sigma * std of normal val errors."""
        errs = self._score (X_normal_val)
        self.threshold = errs.mean () + n_sigma * errs.std ()
        print (f" [CNN Guard] Threshold calibrated: {self.threshold:.5f} "
              f" (mean = {errs.mean ():.5f}, std = {errs.std ():.5f})", flush = True)

    def _score (self, X: np.ndarray) -> np.ndarray:
        self.model.eval ()
        X_t = torch.tensor (X, dtype = torch.float32)
        loader = DataLoader (TensorDataset (X_t), batch_size = 256, shuffle = False)
        all_errs = []
        with torch.no_grad ():
            for (xb,) in loader:
                xb = xb.to (self.device)
                err = self.model.reconstruction_error (xb)
                all_errs.append (err.cpu ().numpy ())
        return np.concatenate (all_errs)

    def predict (self, X: np.ndarray) -> np.ndarray:
        """Return 1 if anomalous (attack attempt), 0 if normal."""
        assert self.threshold is not None, "Call calibrate_threshold first"
        errs = self._score (X)
        return (errs > self.threshold).astype (int)

    def evaluate (self, X: np.ndarray, y: np.ndarray,
                 label_map = None) -> dict:
        """
        Evaluate guard on labelled data.
        Anomalous = any attack class (label !=  0).
        Returns precision, recall, F1 for anomaly detection.
        """
        errs   = self._score (X)
        scores = errs
        preds  = (errs > self.threshold).astype (int)
        true   = (y !=  0).astype (int)   # 0 = Normal, 1 = any attack

        try:
            auc = roc_auc_score (true, scores)
        except Exception:
            auc = float ("nan")

        from sklearn.metrics import precision_score, recall_score, f1_score
        prec = precision_score (true, preds, zero_division = 0)
        rec  = recall_score (true, preds, zero_division = 0)
        f1   = f1_score (true, preds, zero_division = 0)
        acc  = (preds ==  true).mean ()

        print (f"\n [CNN Guard] Anomaly Detection on {len (X)} windows:")
        print (f"    AUC = {auc:.4f} | Acc = {acc*100:.2f}% | "
              f"P = {prec*100:.2f}% | R = {rec*100:.2f}% | F1 = {f1*100:.2f}%",
              flush = True)
        return dict (auc = auc, accuracy = acc, precision = prec,
                    recall = rec, f1 = f1, errors = errs, predictions = preds)

    def filter_windows (self, X: np.ndarray, y: np.ndarray):
        """
        Remove windows the guard flags as adversarially manipulated.
        Returns cleaned (X, y) and guard stats.
        """
        flags  = self.predict (X)   # 1 = flagged as attack
        keep   = flags ==  0
        n_flag = int ((~keep).sum ())
        print (f" [CNN Guard] Filtered {n_flag}/{len (X)} suspicious windows "
              f" ({n_flag/len (X)*100:.1f}%)", flush = True)
        return X [keep], y [keep], dict (n_flagged = n_flag, n_total = len (X))

    def save (self, path: str):
        import json
        torch.save (self.model.state_dict (),
                   path.replace (".json", ".pt"))
        meta = dict (threshold = float (self.threshold or 0),
                    n_features = self.n_features)
        with open (path, "w") as f:
            json.dump (meta, f)
        print (f" [CNN Guard] Saved to {path}", flush = True)

    def load (self, path: str):
        import json
        with open (path) as f:
            meta = json.load (f)
        self.threshold = meta ["threshold"]
        wt_path = path.replace (".json", ".pt")
        self.model.load_state_dict (
            torch.load (wt_path, map_location = self.device))
        self.model.eval ()