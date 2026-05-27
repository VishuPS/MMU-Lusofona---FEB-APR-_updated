"""
tinyml/train.py
---------------
Train and evaluate the TinyML policy.
Saves:
  tinyml/policy.pt          — trained PyTorch weights
  tinyml/scaler.npy         — input normalisation params
  results/tinyml_train.npy  — training curves
  results/tinyml_eval.npy   — test-set evaluation metrics
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.makedirs("results", exist_ok=True)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from config import *
from tinyml.dataset import generate_dataset, normalise
from tinyml.model   import TinyMLPolicy, model_size_kb


# ── 1. Dataset ────────────────────────────────────────────────────────────────
print("=" * 55)
print("Generating datasets...")
t0 = time.time()
X_tr, Y_tr = generate_dataset(TINYML_TRAIN_N, seed=RANDOM_SEED)
X_va, Y_va = generate_dataset(TINYML_VAL_N,   seed=RANDOM_SEED + 1)
X_te, Y_te = generate_dataset(TINYML_TEST_N,  seed=RANDOM_SEED + 2)
print(f"  Train/Val/Test: {len(X_tr)}/{len(X_va)}/{len(X_te)}  ({time.time()-t0:.1f}s)")

# Normalise inputs
X_tr_n, _, x_min, x_rng = normalise(X_tr, Y_tr)
X_va_n = (X_va - x_min) / x_rng
X_te_n = (X_te - x_min) / x_rng
np.save("tinyml/scaler.npy", np.stack([x_min, x_rng]))


# ── 2. DataLoaders ────────────────────────────────────────────────────────────
def to_loader(X, Y, batch_size, shuffle=True):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(Y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

tr_loader = to_loader(X_tr_n, Y_tr, TINYML_BATCH, shuffle=True)
va_loader = to_loader(X_va_n, Y_va, TINYML_BATCH, shuffle=False)
te_loader = to_loader(X_te_n, Y_te, TINYML_BATCH, shuffle=False)


# ── 3. Model & optimiser ──────────────────────────────────────────────────────
model     = TinyMLPolicy()
optimizer = torch.optim.Adam(model.parameters(), lr=TINYML_LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=TINYML_EPOCHS, eta_min=1e-5)
criterion = nn.MSELoss()

print(f"\nModel: {TINYML_HIDDEN} hidden  |  {model.param_count():,} params"
      f"  |  {model_size_kb(model):.1f} kB")


# ── 4. Training loop ──────────────────────────────────────────────────────────
train_loss_hist = []; val_loss_hist = []
best_val = np.inf; best_state = None

print(f"\nTraining for {TINYML_EPOCHS} epochs...")
for epoch in range(1, TINYML_EPOCHS + 1):
    model.train()
    tr_loss = 0.0
    for xb, yb in tr_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        tr_loss += loss.item() * len(xb)
    tr_loss /= len(X_tr_n)

    model.eval()
    va_loss = 0.0
    with torch.no_grad():
        for xb, yb in va_loader:
            va_loss += criterion(model(xb), yb).item() * len(xb)
    va_loss /= len(X_va_n)

    train_loss_hist.append(tr_loss)
    val_loss_hist.append(va_loss)
    scheduler.step()

    if va_loss < best_val:
        best_val = va_loss
        best_state = {k: v.clone() for k,v in model.state_dict().items()}

    if epoch % 50 == 0 or epoch == 1:
        print(f"  epoch {epoch:4d} | train={tr_loss:.5f} | val={va_loss:.5f}")

# Restore best weights
model.load_state_dict(best_state)
torch.save(model.state_dict(), "tinyml/policy.pt")
np.save("results/tinyml_train_loss.npy", train_loss_hist)
np.save("results/tinyml_val_loss.npy",   val_loss_hist)
print(f"\nBest val MSE = {best_val:.6f}")


# ── 5. Test evaluation ────────────────────────────────────────────────────────
model.eval()
all_pred, all_true = [], []
with torch.no_grad():
    for xb, yb in te_loader:
        all_pred.append(model(xb).numpy())
        all_true.append(yb.numpy())

pred = np.vstack(all_pred); true = np.vstack(all_true)
mse_per_action = np.mean((pred - true)**2, axis=0)
mae_per_action = np.mean(np.abs(pred - true), axis=0)
r2_per_action  = [1 - np.var(pred[:,j]-true[:,j])/np.var(true[:,j]) for j in range(3)]

print("\nTest-set metrics:")
for j, nm in enumerate(["rho", "tau", "s_norm"]):
    print(f"  {nm:8s}: MSE={mse_per_action[j]:.5f}  "
          f"MAE={mae_per_action[j]:.5f}  R²={r2_per_action[j]:.4f}")

np.save("results/tinyml_pred.npy", pred)
np.save("results/tinyml_true.npy", true)
np.save("results/tinyml_mse.npy",  mse_per_action)
np.save("results/tinyml_mae.npy",  mae_per_action)
np.save("results/tinyml_r2.npy",   r2_per_action)
print("tinyml/train.py: done")
