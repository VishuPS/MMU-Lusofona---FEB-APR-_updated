# Cross-Layer Security-Aware SWIPT in UAV-Assisted IoT Networks
## Simulation Code

### Requirements
```bash
pip install numpy scipy matplotlib seaborn cvxpy torch onnx onnxruntime
```

### How to run (full pipeline)

**Step 1 — Run all simulation experiments**
```bash
python simulate.py
```
Estimated runtime: ~5–15 min depending on machine (N=20, K=50).
All results saved to `results/`.

**Step 2 — Train TinyML policy**
```bash
python tinyml/train.py
```
Estimated runtime: ~5–10 min.
Saves `tinyml/policy.pt` and `tinyml/scaler.npy`.

**Step 3 — Evaluate TinyML (latency + edge cases)**
```bash
python tinyml/evaluate.py
```
Estimated runtime: ~2–3 min.

**Step 4 — Generate all 13 figures**
```bash
python figures/plot_all.py
```
Figures saved to `figures/`.

---

### Project structure
```
config.py           — All simulation parameters (Table I)
channel.py          — A2G channel model (LoS/NLoS, Rician, Doppler)
swipt.py            — SWIPT EH model, battery dynamics, uplink
hazard.py           — Attack hazard rate, cumulative exposure
sca_solver.py       — SCA optimiser + 4 baselines
simulate.py         — Full simulation runner (7 experiments)
tinyml/
  dataset.py        — SCA rollout → training dataset
  model.py          — MLP architecture
  train.py          — Training loop
  evaluate.py       — Accuracy + latency + edge-case evaluation
figures/
  plot_all.py       — All 13 figures
results/            — Auto-generated data (after simulate.py)
```

### Baselines (formally defined)
| Name | ρ | τ | s |
|------|---|---|---|
| Static | 0.50 | 0.30 | 0 |
| Rate-Greedy | 0.15 | 0.35 | 0 |
| EH-Greedy | 0.92 | 0.08 | 0 |
| Security-First | 0.60 | 0.08 | S_max |

### Figures produced
| Fig | Description |
|-----|-------------|
| 01 | Network topology + UAV trajectories |
| 02 | Simulation parameter table |
| 03 | Spatial vulnerability heatmap |
| 04 | Attack probability vs Γ (all baselines) |
| 05 | Energy efficiency vs transmit power Pt |
| 06 | Adaptive ρ* vs node-to-UAV distance |
| 07 | SCA convergence (3 Γ values) |
| 08 | CDF of per-node throughput + attack prob |
| 09 | Scalability: throughput + runtime vs N |
| 10 | TinyML action matching vs SCA |
| 11 | TinyML inference latency vs SCA |
| 12 | TinyML under edge cases |
| 13 | Ablation: No-Cyber + Linear-EH |
