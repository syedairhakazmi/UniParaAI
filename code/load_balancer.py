"""
EMA-based adaptive load balancer - redistributes window counts per client
to reduce inter-client synchronisation latency.
"""

import numpy as np
from typing import Dict, List
import config

class AdaptiveLoadBalancer:
    """
    EMA-based adaptive load balancer.
    After each FL round each client reports its local training time.
    The balancer redistributes the total window budget proportionally
    to the *inverse* of the smoothed training time so that faster
    clients process more data, keeping wall-clock round time balanced.
    """

    def __init__ (self, client_names: List [str],
                 initial_windows: int = config.MAX_WINDOWS,
                 alpha: float = config.LB_ALPHA,
                 imbalance_tol: float = config.LB_IMBALANCE):
        self.names        = client_names
        self.alpha        = alpha
        self.tol          = imbalance_tol
        self.total_budget = initial_windows * len (client_names)
        self.min_per_client = 500   # safety floor

        # Initialise EMA times uniformly
        self.ema_times: Dict [str, float] = {n: 1.0 for n in client_names}
        # Current window allocation
        self.allocations: Dict [str, int] = {
            n: initial_windows for n in client_names
        }
        self.history: List [dict] = []

    def update (self, round_times: Dict [str, float]):
        """Update EMA with new per-client training times."""
        for name, t in round_times.items ():
            if name in self.ema_times:
                self.ema_times [name] = (self.alpha * t
                                        + (1 - self.alpha) * self.ema_times [name])

    def rebalance (self) -> Dict [str, int]:
        """
        Compute new window allocations.
        Allocation ∝ 1/ema_time (faster client → more windows).
        Only triggers rebalance if imbalance exceeds tolerance.
        """
        times = np.array ([self.ema_times [n] for n in self.names])
        max_t = times.max (); min_t = times.min ()

        if max_t / (min_t + 1e-9) < 1 + self.tol:
            # Balanced enough — no change
            self.history.append (dict (
                allocations = dict (self.allocations),
                ema_times = dict (self.ema_times),
                rebalanced = False
            ))
            return self.allocations

        # Inverse-time allocation
        inv_times = 1.0 / (times + 1e-9)
        weights   = inv_times / inv_times.sum ()
        new_allocs = {}
        for i, name in enumerate (self.names):
            alloc = max (
                self.min_per_client,
                int (self.total_budget * weights [i])
            )
            new_allocs [name] = alloc

        # Adjust to meet total budget exactly
        diff = self.total_budget - sum (new_allocs.values ())
        slowest = max (self.ema_times, key = self.ema_times.get)
        new_allocs [slowest] = max (
            self.min_per_client, new_allocs [slowest] + diff
        )

        self.allocations = new_allocs
        self.history.append (dict (
            allocations = dict (new_allocs),
            ema_times = dict (self.ema_times),
            rebalanced = True
        ))

        print (f" [LoadBalancer] Rebalanced allocations:", flush = True)
        for n in self.names:
            print (f"    {n:12s}: {self.allocations [n]:5d} windows "
                  f"| ema_time = {self.ema_times [n]:.2f}s", flush = True)

        return self.allocations

    def get_allocation (self, name: str) -> int:
        return self.allocations.get (name, config.MAX_WINDOWS)

    def imbalance_ratio (self) -> float:
        times = list (self.ema_times.values ())
        return max (times) / (min (times) + 1e-9)

    def summary (self) -> dict:
        return {
            "ema_times":         dict (self.ema_times),
            "allocations":       dict (self.allocations),
            "imbalance_ratio":   self.imbalance_ratio (),
            "rebalance_events":  sum (1 for h in self.history if h ["rebalanced"]),
            "history":           self.history,
        }