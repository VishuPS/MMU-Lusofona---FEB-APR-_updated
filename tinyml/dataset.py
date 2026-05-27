"""
tinyml/dataset.py
-----------------
Generate (state, action) dataset by rolling out the SCA solver
across diverse operating conditions, for TinyML policy training.

State vector per node per slot (4 features):
  s = [B_i[k], x_norm_i[k], k_atk_i[k], v_i[k]]

Action vector (3 targets, all in [0,1]):
  a = [rho_i[k], tau_i[k], s_i[k]/S_MAX]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from config import *
from channel import (generate_uav_trajectories, generate_node_positions,
                     compute_association, generate_channels)
from hazard import generate_visibility
from sca_solver import sca_solve, simulate_battery

def generate_dataset(n_samples=TINYML_TRAIN_N, seed=RANDOM_SEED):
    """
    Generate a dataset by running SCA for diverse random operating conditions.
    Each 'sample' is one (node, slot) pair from one SCA solution.

    Returns
    -------
    X : (n_total, 4)  state vectors
    Y : (n_total, 3)  action vectors
    """
    rng  = np.random.default_rng(seed)
    q    = generate_uav_trajectories()
    w    = generate_node_positions()
    assoc= compute_association(q, w)

    X_list, Y_list = [], []
    samples_per_run = NUM_NODES * K_SLOTS
    n_runs = max(1, int(np.ceil(n_samples / samples_per_run)))

    print(f"  Generating {n_runs} SCA runs ({samples_per_run} samples each)...")
    for run in range(n_runs):
        run_rng = np.random.default_rng(seed + run * 997)

        # Randomise channel realisations
        G, x_norm = generate_channels(q, w, assoc, run_rng)

        # Randomise Gamma and visibility
        Gamma = float(rng.uniform(0.03, 0.8))
        v     = V_BASE + 0.4 * run_rng.uniform(0, 1, (NUM_NODES, K_SLOTS))

        # Randomise initial battery
        B0 = rng.uniform(B_MIN + 0.05, B_MAX - 0.05, NUM_NODES)

        # Solve SCA
        rho, tau, s, hist, B, _ = sca_solve(G, x_norm, v, Gamma, B0=B0)

        # Extract (state, action) pairs
        for i in range(NUM_NODES):
            for k in range(K_SLOTS):
                state  = np.array([B[i,k], x_norm[i,k],
                                   K_ATK,  v[i,k]], dtype=np.float32)
                action = np.array([rho[i,k],
                                   tau[i,k],
                                   s[i,k] / S_MAX], dtype=np.float32)
                X_list.append(state)
                Y_list.append(action)

        if (run + 1) % 5 == 0 or run == 0:
            print(f"    run {run+1}/{n_runs}  Γ={Gamma:.3f}  "
                  f"collected {len(X_list)} samples")

    X = np.array(X_list, dtype=np.float32)
    Y = np.array(Y_list, dtype=np.float32)

    # Trim to requested size
    idx = rng.permutation(len(X))[:n_samples]
    return X[idx], Y[idx]


def normalise(X, Y):
    """
    Normalise inputs to [0,1] and return scaler parameters.
    Actions are already in [0,1].
    """
    X_min = X.min(axis=0); X_max = X.max(axis=0)
    X_range = np.where(X_max - X_min > 1e-8, X_max - X_min, 1.0)
    X_norm = (X - X_min) / X_range
    return X_norm, Y, X_min, X_range


if __name__ == "__main__":
    print("Generating training dataset...")
    X, Y = generate_dataset(n_samples=500, seed=RANDOM_SEED)
    print(f"X shape: {X.shape}  Y shape: {Y.shape}")
    print(f"X range: {X.min(axis=0)} … {X.max(axis=0)}")
    print(f"Y range: {Y.min(axis=0)} … {Y.max(axis=0)}")
    print("dataset.py: OK")
