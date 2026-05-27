"""
figures/plot_all.py
-------------------
Generate all 13 publication-quality figures from saved results/.
Run after simulate.py and tinyml/train.py + tinyml/evaluate.py.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.makedirs(os.path.join(os.path.dirname(__file__)), exist_ok=True)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import warnings; warnings.filterwarnings("ignore")

from config import *

SAVE = os.path.dirname(__file__)
DPI  = FIG_DPI

# Colour palette (colour-blind friendly)
C = {
    "SCA"      : "#1f77b4",
    "Static"   : "#d62728",
    "Rate"     : "#ff7f0e",
    "EH"       : "#2ca02c",
    "Sec"      : "#9467bd",
    "NoCyber"  : "#8c564b",
    "LinEH"    : "#e377c2",
    "TinyML"   : "#17becf",
}

MARKERS = {"SCA":"o","Static":"s","Rate":">","EH":"D","Sec":"^"}

def savefig(fig, name):
    path = os.path.join(SAVE, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}")

def load(fname, allow_pickle=False):
    return np.load(f"results/{fname}", allow_pickle=allow_pickle)

# ─────────────────────────────────────────────────────────────────────────────
# Fig 1 — Network topology + UAV trajectories
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 1: Network topology")
q = load("q.npy"); w = load("w.npy"); A_def = load("A_def.npy")
fig, ax = plt.subplots(figsize=(5.5,5))
# UAV trajectories
colors_uav = ["#1f77b4","#ff7f0e"]
labels_uav = ["UAV 1 trajectory","UAV 2 trajectory"]
for m in range(NUM_UAVS):
    ax.plot(q[m,:,0], q[m,:,1], '--', color=colors_uav[m],
            lw=1.6, label=labels_uav[m], zorder=2)
    ax.scatter(q[m,0,0],q[m,0,1], marker='^', s=120,
               color=colors_uav[m], zorder=4)
# IoT nodes coloured by attack probability
sc = ax.scatter(w[:,0], w[:,1], c=A_def, cmap="YlOrRd",
                s=70, edgecolors='k', linewidths=0.5,
                vmin=0, vmax=A_def.max()*1.1, zorder=3, label="IoT nodes")
cbar = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
cbar.set_label("Attack probability $A_i$", fontsize=9)
ax.set_xlim(0,AREA_SIZE); ax.set_ylim(0,AREA_SIZE)
ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
ax.set_title("UAV Trajectories and IoT Node Deployment")
ax.legend(fontsize=8, loc="upper right")
ax.grid(True, alpha=0.3)
fig.tight_layout()
savefig(fig, "fig01_topology.png")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 2 — Simulation parameter table
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 2: Parameter table")
params = [
    ("Number of UAVs",          "M",             str(NUM_UAVS)),
    ("Number of IoT nodes",     "N",             str(NUM_NODES)),
    ("Service area",            "",              f"{int(AREA_SIZE)}×{int(AREA_SIZE)} m"),
    ("UAV altitude",            "h",             f"{UAV_ALTITUDE:.0f} m"),
    ("UAV trajectory radius",   "r",             f"{UAV_RADIUS:.0f} m"),
    ("LoS path-loss exponent",  "α_LoS",         str(ALPHA_LOS)),
    ("NLoS path-loss exponent", "α_NLoS",        str(ALPHA_NLOS)),
    ("LoS excess loss",         "η_LoS",         f"{ETA_LOS_DB:.0f} dB"),
    ("NLoS excess loss",        "η_NLoS",        f"{ETA_NLOS_DB:.0f} dB"),
    ("Noise power",             "σ²",            f"{NOISE_POWER_DBM:.0f} dBm"),
    ("UAV transmit power",      "P_t",           "40 dBm (10 W)"),
    ("EH sigmoid parameter A",  "A",             str(EH_A)),
    ("EH sensitivity threshold","B",             str(EH_B)),
    ("Battery capacity",        "B_max",         f"{B_MAX} (norm.)"),
    ("Circuit power",           "p_c",           f"{P_CIRCUIT} norm/s"),
    ("Tx energy per attempt",   "E_tx",          f"{E_TX} norm"),
    ("Max attempt rate",        "λ_max",         f"{LAMBDA_MAX:.0f} /s"),
    ("Slot duration",           "Δ",             f"{DELTA} s"),
    ("Slots per frame",         "K",             str(K_SLOTS)),
    ("Hardening coefficient",   "α_sec",         str(ALPHA_SEC)),
    ("Exposure sensitivity",    "β",             str(BETA_SEC)),
    ("Battery depletion sens.", "γ",             str(GAMMA_SEC)),
    ("Contention parameter",    "ζ",             str(ZETA)),
    ("Min success probability", "p̄",             str(P_UL_MIN)),
    ("SCA max iterations",      "",              str(SCA_MAX_ITER)),
    ("Random seed",             "",              str(RANDOM_SEED)),
]
fig, ax = plt.subplots(figsize=(7, 9))
ax.axis("off")
col_labels = ["Parameter", "Symbol", "Value"]
tbl = ax.table(cellText=params, colLabels=col_labels,
               cellLoc="left", loc="center",
               colWidths=[0.55, 0.2, 0.25])
tbl.auto_set_font_size(False); tbl.set_fontsize(8.5)
tbl.scale(1, 1.35)
for (r,c), cell in tbl.get_celld().items():
    if r==0:
        cell.set_facecolor("#2c3e50"); cell.set_text_props(color="white", weight="bold")
    elif r%2==0:
        cell.set_facecolor("#f2f2f2")
    cell.set_edgecolor("#cccccc")
ax.set_title("Table I: Simulation Parameters", fontsize=11,
             fontweight="bold", pad=12)
fig.tight_layout()
savefig(fig, "fig02_parameter_table.png")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 3 — Spatial vulnerability heatmap
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 3: Vulnerability heatmap")
fig, ax = plt.subplots(figsize=(5.5,5))
for m in range(NUM_UAVS):
    ax.plot(q[m,:,0], q[m,:,1], '--', color=colors_uav[m], lw=1.4, alpha=0.7)
sc = ax.scatter(w[:,0], w[:,1], c=A_def, cmap="plasma",
                s=120, edgecolors='k', linewidths=0.6,
                vmin=0, vmax=max(A_def.max(),0.001))
cbar = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
cbar.set_label("Mean attack probability $\\bar{A}_i$", fontsize=9)
# Mark UAV centre
ax.scatter(np.mean([c[0] for c in UAV_CENTERS]),
           np.mean([c[1] for c in UAV_CENTERS]),
           marker='*', s=250, c='gold', edgecolors='k',
           linewidths=0.8, zorder=5, label="UAV centre")
ax.set_xlim(0,AREA_SIZE); ax.set_ylim(0,AREA_SIZE)
ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
ax.set_title(f"Spatial Vulnerability Map ($\\Gamma = {GAMMA_DEFAULT}$)")
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
fig.tight_layout()
savefig(fig, "fig03_vulnerability_map.png")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 4 — Attack probability vs Gamma
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 4: Attack probability vs Gamma")
gv      = load("gamma_values.npy")
sca_A   = load("sca_A_gamma.npy")
bl_A    = load("bl_A_gamma.npy", allow_pickle=True).item()

fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogx(gv, sca_A, '-o', color=C["SCA"], ms=5, lw=2,
            label="Proposed SCA", zorder=5)
for nm, col, mk in [("Static","d62728","s"),("Rate-Greedy","ff7f0e",">"),
                    ("EH-Greedy","2ca02c","D"),("Security-First","9467bd","^")]:
    ax.semilogx(gv, bl_A[nm], '--', color='#'+col, marker=mk,
                ms=4, lw=1.4, label=nm)
ax.set_xlabel("Cyber-tolerance parameter $\\Gamma$")
ax.set_ylabel("Mean attack probability $\\bar{A}_i$")
ax.set_title("Attack Probability vs Cyber-Tolerance")
ax.legend(fontsize=8); ax.grid(True, which='both', alpha=0.3)
ax.set_ylim(bottom=0)
fig.tight_layout()
savefig(fig, "fig04_attack_vs_gamma.png")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 5 — Energy efficiency vs transmit power
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 5: Energy efficiency vs Pt")
pt_dbm  = load("Pt_range_dbm.npy")
sca_EE  = load("sca_EE.npy")
bl_EE   = load("bl_EE.npy", allow_pickle=True).item()

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(pt_dbm, sca_EE, '-o', color=C["SCA"], ms=6, lw=2, label="Proposed SCA")
for nm, col, mk in [("Static","d62728","s"),("EH-Greedy","2ca02c","D")]:
    ax.plot(pt_dbm, bl_EE[nm], '--', color='#'+col, marker=mk,
            ms=5, lw=1.4, label=nm)
ax.set_xlabel("UAV Transmit Power $P_t$ (dBm)")
ax.set_ylabel("Energy Efficiency (bits/s/Hz/W)")
ax.set_title("Energy Efficiency vs Transmit Power")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
fig.tight_layout()
savefig(fig, "fig05_energy_efficiency.png")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 6 — Adaptive rho* vs distance
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 6: rho* vs distance")
dists   = np.array(load("distances.npy"))
rho_mn  = np.array(load("rho_means.npy"))
scatter = np.array(load("rho_scatter.npy"))

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(scatter[:,0], scatter[:,1], alpha=0.18, s=12,
           color=C["SCA"], label="Individual slots")
# Sort for smooth curve
idx = np.argsort(dists)
ax.plot(dists[idx], rho_mn[idx], '-o', color=C["SCA"],
        ms=7, lw=2, label="Node mean (Proposed SCA)")
ax.axhline(0.5, color=C["Static"], ls='--', lw=1.5,
           label="Static ($\\rho$=0.5)")
ax.set_xlabel("Node-to-UAV Distance (m)")
ax.set_ylabel("Power-Splitting Ratio $\\rho_i^*$")
ax.set_title("Adaptive Power-Splitting vs Distance")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1)
fig.tight_layout()
savefig(fig, "fig06_rho_vs_distance.png")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 7 — SCA convergence (Option A: rho norm)
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 7: SCA convergence")
conv_rho_norms = load("conv_rho_norms.npy", allow_pickle=True).item()
cols_conv = ["#1f77b4", "#ff7f0e", "#2ca02c"]
fig, ax = plt.subplots(figsize=(6, 4))
for (Gam, norms), col in zip(sorted(conv_rho_norms.items()), cols_conv):
    iters = np.arange(1, len(norms)+1)
    ax.semilogy(iters, norms, '-o', color=col, ms=5, lw=2,
                label=f"$\\Gamma = {Gam:.2f}$")
ax.axhline(SCA_TOL, linestyle=':', color='gray', lw=1.5,
           label=r"Tolerance $\epsilon$")
ax.set_xlabel("SCA Iteration")
ax.set_ylabel(r"$\|\rho^{(t+1)} - \rho^{(t)}\|_2$")
ax.set_title("SCA Convergence Behaviour")
ax.legend(fontsize=9); ax.grid(True, which='both', alpha=0.3)
fig.tight_layout()
savefig(fig, "fig07_convergence.png")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 8 — CDF of throughput and attack probability
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 8: CDFs")
node_R  = load("node_R_def.npy")
A_nodes = load("A_def.npy")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, data, xlabel, title, col in zip(
        axes,
        [node_R, A_nodes],
        ["Per-node Throughput (bits/s/Hz)",
         "Attack Probability $A_i$"],
        ["(a) Throughput CDF",
         "(b) Attack Probability CDF"],
        [C["SCA"], "#d62728"]):
    sorted_d = np.sort(data)
    cdf      = np.arange(1, len(sorted_d)+1)/len(sorted_d)
    ax.plot(sorted_d, cdf, '-', color=col, lw=2.5)
    ax.fill_betweenx(cdf, sorted_d, alpha=0.15, color=col)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("CDF", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.3); ax.set_ylim(0,1)

fig.suptitle("Distribution of Network Performance Across IoT Nodes",
             fontsize=11, y=1.01)
fig.tight_layout()
savefig(fig, "fig08_cdfs.png")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 9 — Scalability
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 9: Scalability")
nc = load("node_counts.npy")
sR = load("scale_R.npy")
st = load("scale_t.npy")

fig, ax1 = plt.subplots(figsize=(6, 4))
ax2 = ax1.twinx()
l1, = ax1.plot(nc, sR, '-o', color=C["SCA"],    ms=6, lw=2, label="Sum Throughput")
l2, = ax2.plot(nc, st, '-s', color="#d62728", ms=6, lw=2, label="SCA Runtime (s)")
ax1.set_xlabel("Number of IoT Nodes N")
ax1.set_ylabel("Sum Throughput (bits/s/Hz)", color=C["SCA"])
ax2.set_ylabel("SCA Runtime (s)",            color="#d62728")
ax1.tick_params(axis='y', labelcolor=C["SCA"])
ax2.tick_params(axis='y', labelcolor="#d62728")
ax1.set_title("Scalability: Throughput and Runtime vs Node Count")
lines = [l1, l2]
ax1.legend(lines, [l.get_label() for l in lines], fontsize=9, loc="upper left")
ax1.grid(True, alpha=0.3)
fig.tight_layout()
savefig(fig, "fig09_scalability.png")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 10 — TinyML action matching (SCA vs TinyML)
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 10: TinyML action matching")
try:
    pred = load("tinyml_pred.npy"); true = load("tinyml_true.npy")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    names = ["$\\rho$  (Power-splitting)",
             "$\\tau$  (Duty cycle)",
             "$s$  (Security effort, norm.)"]
    for j, (ax, nm) in enumerate(zip(axes, names)):
        ax.scatter(true[:,j], pred[:,j], alpha=0.35, s=10,
                   color=C["TinyML"], edgecolors='none')
        lo = min(true[:,j].min(), pred[:,j].min())
        hi = max(true[:,j].max(), pred[:,j].max())
        ax.plot([lo,hi],[lo,hi],'--',color='k',lw=1.2,label="Ideal")
        mae  = float(np.mean(np.abs(pred[:,j]-true[:,j])))
        r2   = 1-np.var(pred[:,j]-true[:,j])/max(np.var(true[:,j]),1e-9)
        ax.set_xlabel(f"SCA (teacher) {nm}", fontsize=8)
        ax.set_ylabel("TinyML (student)", fontsize=8)
        ax.set_title(f"MAE={mae:.4f}  R²={r2:.4f}", fontsize=9)
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.suptitle("Fig 10: TinyML Policy vs SCA — Action Matching",
                 fontsize=11, y=1.01)
    fig.tight_layout()
    savefig(fig, "fig10_tinyml_matching.png")
except FileNotFoundError:
    print("  Skipping Fig 10 (run tinyml/train.py first)")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 11 — TinyML latency vs SCA
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 11: TinyML latency")
try:
    sca_lat = float(load("tinyml_sca_lat_ms.npy")[0])
    ml_lat  = float(load("tinyml_ml_lat_ms.npy")[0])
    speedup = float(load("tinyml_speedup.npy")[0])

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["SCA Solver", "TinyML Policy"],
                  [sca_lat, ml_lat],
                  color=[C["SCA"], C["TinyML"]],
                  edgecolor='k', linewidth=0.8, width=0.5)
    for bar, val in zip(bars, [sca_lat, ml_lat]):
        ax.text(bar.get_x()+bar.get_width()/2,
                bar.get_height()+0.5,
                f"{val:.2f} ms", ha='center', va='bottom', fontsize=9)
    ax.set_ylabel("Inference / Solve Time (ms)")
    ax.set_title(f"SCA vs TinyML Latency\n(×{speedup:.0f} speedup)")
    ax.set_yscale("log"); ax.grid(True, axis='y', alpha=0.4)
    fig.tight_layout()
    savefig(fig, "fig11_latency.png")
except FileNotFoundError:
    print("  Skipping Fig 11 (run tinyml/evaluate.py first)")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 12 — TinyML under edge cases
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 12: TinyML edge cases")
try:
    ec_sca = load("tinyml_ec_sca_R.npy")
    ec_ml  = load("tinyml_ec_ml_R.npy")
    ec_lbl = load("tinyml_ec_labels.npy", allow_pickle=True)
    ratio  = ec_ml / np.maximum(ec_sca, 1e-6)

    x      = np.arange(len(ec_lbl))
    w_bar  = 0.35
    fig, axes = plt.subplots(1,2, figsize=(11,4))

    # Throughput comparison
    axes[0].bar(x-w_bar/2, ec_sca, w_bar, color=C["SCA"],   label="SCA",    edgecolor='k',lw=0.7)
    axes[0].bar(x+w_bar/2, ec_ml,  w_bar, color=C["TinyML"],label="TinyML", edgecolor='k',lw=0.7)
    axes[0].set_xticks(x); axes[0].set_xticklabels(ec_lbl, rotation=15, ha='right', fontsize=8)
    axes[0].set_ylabel("Sum Throughput (bits/s/Hz)")
    axes[0].set_title("Throughput: SCA vs TinyML (Edge Cases)")
    axes[0].legend(fontsize=9); axes[0].grid(True, axis='y', alpha=0.3)

    # Ratio
    axes[1].bar(x, ratio, color=C["TinyML"], edgecolor='k', lw=0.7)
    axes[1].axhline(1.0, color='k', ls='--', lw=1.2, label="Ideal ratio = 1")
    axes[1].set_xticks(x); axes[1].set_xticklabels(ec_lbl, rotation=15, ha='right', fontsize=8)
    axes[1].set_ylabel("TinyML / SCA Throughput Ratio")
    axes[1].set_title("TinyML Relative Performance")
    axes[1].legend(fontsize=9); axes[1].grid(True, axis='y', alpha=0.3)
    axes[1].set_ylim(0, 1.3)

    fig.tight_layout()
    savefig(fig, "fig12_edge_cases.png")
except FileNotFoundError:
    print("  Skipping Fig 12 (run tinyml/evaluate.py first)")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 13 — Ablation study
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 13: Ablation")
try:
    abl_sca_R  = load("abl_sca_R.npy"); abl_sca_A  = load("abl_sca_A.npy")
    abl_nocy_R = load("abl_nocy_R.npy");abl_nocy_A = load("abl_nocy_A.npy")
    abl_lin_R  = load("abl_lin_R.npy"); abl_lin_A  = load("abl_lin_A.npy")
    gv2        = load("gamma_values.npy")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    # Throughput
    axes[0].semilogx(gv2, abl_sca_R,  '-o', color=C["SCA"],    ms=5, lw=2,   label="Proposed SCA")
    axes[0].semilogx(gv2, abl_nocy_R, '--^',color=C["NoCyber"],ms=5, lw=1.5, label="No-Cyber ablation")
    axes[0].semilogx(gv2, abl_lin_R,  '--s',color=C["LinEH"],  ms=5, lw=1.5, label="Linear-EH ablation")
    axes[0].set_xlabel("$\\Gamma$"); axes[0].set_ylabel("Sum Throughput")
    axes[0].set_title("(a) Throughput vs $\\Gamma$")
    axes[0].legend(fontsize=8); axes[0].grid(True, which='both', alpha=0.3)

    # Attack probability — annotate No-Cyber
    axes[1].semilogx(gv2, abl_sca_A,  '-o', color=C["SCA"],    ms=5, lw=2,   label="Proposed SCA")
    axes[1].semilogx(gv2, abl_nocy_A, '--^',color=C["NoCyber"],ms=5, lw=1.5,
                     label="No-Cyber (metric not\ncontrolled — not secure)")
    axes[1].semilogx(gv2, abl_lin_A,  '--s',color=C["LinEH"],  ms=5, lw=1.5, label="Linear-EH ablation")
    axes[1].set_xlabel("$\\Gamma$"); axes[1].set_ylabel("Mean Attack Probability")
    axes[1].set_title("(b) Mean Attack Probability vs $\\Gamma$")
    axes[1].legend(fontsize=7.5); axes[1].grid(True, which='both', alpha=0.3)

    fig.suptitle("Fig 13: Ablation Analysis", fontsize=11, y=1.01)
    fig.tight_layout()
    savefig(fig, "fig13_ablation.png")
except FileNotFoundError:
    print("  Skipping Fig 13 (run simulate.py EXP 7 first)")

print("\nAll figures saved to figures/")
