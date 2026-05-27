"""
simulate.py  —  Main simulation runner.

Runtime guide (on a standard laptop):
  N=20, K=50, SCA_MAX_ITER=20  →  ~3-6 min for gamma sweep (25 points)
  N=20, K=50, scalability sweep → additional ~5 min

All results saved to results/ as .npy files.
Run this once; then run plot_all.py to generate all figures.
"""
import os, time
import numpy as np
from config import *
from channel import (generate_uav_trajectories, generate_node_positions,
                     compute_association, generate_channels, link_distance)
from hazard import generate_visibility
from sca_solver import (sca_solve, simulate_battery, compute_throughput,
                        compute_exposure, compute_attack_prob,
                        baseline_static, baseline_rate_greedy,
                        baseline_eh_greedy, baseline_security_first)
from swipt import uplink_sinr, uplink_rate

os.makedirs("results", exist_ok=True)
rng = np.random.default_rng(RANDOM_SEED)

# ── Topology ─────────────────────────────────────────────────────────────────
print("=" * 55)
print("Setting up fixed topology...")
q     = generate_uav_trajectories()
w     = generate_node_positions()
assoc = compute_association(q, w)
G, x_norm = generate_channels(q, w, assoc, rng)
v         = generate_visibility()
np.save("results/q.npy",      q)
np.save("results/w.npy",      w)
np.save("results/G.npy",      G)
np.save("results/x_norm.npy", x_norm)
np.save("results/v.npy",      v)

def run_baselines(G_, xn_, v_, Pt=PT_DEFAULT):
    out = {}
    for nm, fn in [("Static",        baseline_static),
                   ("Rate-Greedy",   baseline_rate_greedy),
                   ("EH-Greedy",     baseline_eh_greedy),
                   ("Security-First",baseline_security_first)]:
        rho,tau,s,R,B,expo = fn(G_, xn_, v_, Pt)
        out[nm] = dict(R=R, expo=expo, A=compute_attack_prob(expo),
                       rho=rho, tau=tau, s=s, B=B)
    return out

# ── EXP 1: Gamma sweep ───────────────────────────────────────────────────────
print("\nEXP 1: Gamma sweep (%d values)..." % len(GAMMA_VALUES))
sca_R_g=[]; sca_A_g=[]; sca_expo_g=[]
bl_R_g={n:[] for n in BASELINES[1:]}
bl_A_g={n:[] for n in BASELINES[1:]}
conv_hists={}   # for convergence figure

for idx, Gam in enumerate(GAMMA_VALUES):
    t0=time.time()
    rho,tau,s,hist,B,_ = sca_solve(G,x_norm,v,Gam)
    R=compute_throughput(rho,tau,G)
    expo=compute_exposure(rho,tau,s,B,v)
    A=compute_attack_prob(expo)
    sca_R_g.append(R); sca_A_g.append(A.mean()); sca_expo_g.append(expo.mean())
    # Store convergence histories for 3 representative Gamma values
    if idx in [2, 12, 24]:
        conv_hists[float(Gam)] = hist

    bl=run_baselines(G,x_norm,v)
    for nm in BASELINES[1:]:
        bl_R_g[nm].append(bl[nm]["R"]); bl_A_g[nm].append(bl[nm]["A"].mean())

    print(f"  [{idx+1:2d}/{len(GAMMA_VALUES)}] Γ={Gam:.3f}  R={R:.1f}"
          f"  A={A.mean():.4f}  ({time.time()-t0:.1f}s)")

np.save("results/gamma_values.npy", GAMMA_VALUES)
np.save("results/sca_R_gamma.npy",  sca_R_g)
np.save("results/sca_A_gamma.npy",  sca_A_g)
np.save("results/sca_expo_gamma.npy",sca_expo_g)
np.save("results/bl_R_gamma.npy",   bl_R_g,    allow_pickle=True)
np.save("results/bl_A_gamma.npy",   bl_A_g,    allow_pickle=True)
np.save("results/conv_hists.npy",   conv_hists, allow_pickle=True)
print("  EXP 1 saved.")

# ── EXP 2: Default Gamma ─────────────────────────────────────────────────────
print("\nEXP 2: Default Gamma detailed run (Γ=%g)..." % GAMMA_DEFAULT)
rho_def,tau_def,s_def,hist_def,B_def,_ = sca_solve(
    G,x_norm,v,GAMMA_DEFAULT,verbose=True)
R_def   = compute_throughput(rho_def,tau_def,G)
expo_def= compute_exposure(rho_def,tau_def,s_def,B_def,v)
A_def   = compute_attack_prob(expo_def)

# Per-node throughput for CDF
node_R_def = []
for i in range(NUM_NODES):
    ri=0.0
    agg=LAMBDA_MAX*np.sum(tau_def[:,0])   # approximate with slot 0
    for k in range(K_SLOTS):
        agg_k=LAMBDA_MAX*np.sum(tau_def[:,k])
        p_ul=np.exp(-ZETA*DELTA*(agg_k-LAMBDA_MAX*tau_def[i,k]))
        ri+=DELTA*LAMBDA_MAX*tau_def[i,k]*p_ul*uplink_rate(uplink_sinr(G[i,k]))
    node_R_def.append(ri)

np.save("results/rho_def.npy",      rho_def)
np.save("results/tau_def.npy",      tau_def)
np.save("results/s_def.npy",        s_def)
np.save("results/B_def.npy",        B_def)
np.save("results/expo_def.npy",     expo_def)
np.save("results/A_def.npy",        A_def)
np.save("results/hist_def.npy",     hist_def)
np.save("results/node_R_def.npy",   node_R_def)
print(f"  R={R_def:.2f}  A_mean={A_def.mean():.4f}")
print("  EXP 2 saved.")

# ── EXP 3: Transmit power sweep ───────────────────────────────────────────────
print("\nEXP 3: Transmit power sweep...")
sca_EE=[]; bl_EE={n:[] for n in BASELINES[1:]}

for pt_idx, Pt in enumerate(PT_RANGE):
    rng_pt = np.random.default_rng(RANDOM_SEED+10+pt_idx)
    G_pt,xn_pt = generate_channels(q,w,assoc,rng_pt)
    # Rescale x_norm for this Pt
    xn_scaled = (Pt/PT_DEFAULT)*PT_DEFAULT*G_pt/P_REF

    rho_p,tau_p,s_p,_,B_p,_ = sca_solve(G_pt,xn_scaled,v,GAMMA_DEFAULT)
    R_p = compute_throughput(rho_p,tau_p,G_pt,Pt)
    EE  = R_p/(Pt*K_SLOTS*DELTA)
    sca_EE.append(EE)

    bl_p=run_baselines(G_pt,xn_scaled,v,Pt)
    for nm in BASELINES[1:]:
        bl_EE[nm].append(bl_p[nm]["R"]/(Pt*K_SLOTS*DELTA))
    print(f"  Pt={PT_RANGE_DBM[pt_idx]:.0f}dBm  EE_SCA={EE:.3f}")

np.save("results/Pt_range_dbm.npy", PT_RANGE_DBM)
np.save("results/sca_EE.npy",       sca_EE)
np.save("results/bl_EE.npy",        bl_EE, allow_pickle=True)
print("  EXP 3 saved.")

# ── EXP 4: rho* vs distance ───────────────────────────────────────────────────
print("\nEXP 4: rho* vs node-UAV distance...")
distances=[]; rho_means=[]; rho_scatter=[]
for i in range(NUM_NODES):
    d_vals=[link_distance(q[assoc[i,k],k],w[i]) for k in range(K_SLOTS)]
    distances.append(float(np.mean(d_vals)))
    rho_means.append(float(rho_def[i].mean()))
    rho_scatter.extend([(float(d_vals[k]),float(rho_def[i,k])) for k in range(K_SLOTS)])
np.save("results/distances.npy",   distances)
np.save("results/rho_means.npy",   rho_means)
np.save("results/rho_scatter.npy", rho_scatter)
print("  EXP 4 saved.")

# ── EXP 5: Convergence ────────────────────────────────────────────────────────
print("\nEXP 5: Convergence histories...")
conv_results   = {}
conv_rho_norms = {}
for Gam in [0.05, 0.20, 1.0]:
    _,_,_,hist,_,rho_norms = sca_solve(G,x_norm,v,Gam)
    conv_results[Gam]   = hist
    conv_rho_norms[Gam] = rho_norms
    print(f"  Γ={Gam}  iters={len(hist)}  final_obj={hist[-1]:.2f}  "
          f"rho_norm_iters={len(rho_norms)}  final_norm={rho_norms[-1]:.4f}")
np.save("results/conv_results.npy",   conv_results,   allow_pickle=True)
np.save("results/conv_rho_norms.npy", conv_rho_norms, allow_pickle=True)
print("  EXP 5 saved.")

# ── EXP 6: Scalability ────────────────────────────────────────────────────────
print("\nEXP 6: Scalability...")
node_counts=[5,10,15,20,25,30,35,40]
scale_R=[]; scale_t=[]

for N_s in node_counts:
    rng_s=np.random.default_rng(RANDOM_SEED+100+N_s)
    w_s=np.zeros((N_s,3))
    w_s[:,0]=rng_s.uniform(20,AREA_SIZE-20,N_s)
    w_s[:,1]=rng_s.uniform(20,AREA_SIZE-20,N_s)
    assoc_s=compute_association(q,w_s)
    G_s,xn_s=generate_channels(q,w_s,assoc_s,rng_s)
    v_s=V_BASE+0.3*rng_s.uniform(0,1,(N_s,K_SLOTS))
    t0=time.time()
    rho_s,tau_s,s_s,_,B_s,_=sca_solve(G_s,xn_s,v_s,GAMMA_DEFAULT)
    elapsed=time.time()-t0
    scale_R.append(compute_throughput(rho_s,tau_s,G_s))
    scale_t.append(elapsed)
    print(f"  N={N_s:3d}  R={scale_R[-1]:.1f}  t={elapsed:.2f}s")

np.save("results/node_counts.npy", node_counts)
np.save("results/scale_R.npy",     scale_R)
np.save("results/scale_t.npy",     scale_t)
print("  EXP 6 saved.")

# ── EXP 7: Ablation ───────────────────────────────────────────────────────────
print("\nEXP 7: Ablation study...")
import swipt as sw_mod

def eh_phi_linear_abl(x): return float(np.clip(0.4*float(x), 0, 1))

abl_sca_R=[]; abl_sca_A=[]
abl_nocy_R=[]; abl_nocy_A=[]
abl_lin_R=[]; abl_lin_A=[]

orig_phi = sw_mod.eh_phi

for Gam in GAMMA_VALUES:
    idx=np.argmin(np.abs(GAMMA_VALUES-Gam))
    abl_sca_R.append(sca_R_g[idx]); abl_sca_A.append(sca_A_g[idx])

    # No-Cyber: huge Gamma
    rho_nc,tau_nc,s_nc,_,B_nc,_=sca_solve(G,x_norm,v,1e4)
    R_nc=compute_throughput(rho_nc,tau_nc,G)
    expo_nc=compute_exposure(rho_nc,tau_nc,s_nc,B_nc,v)
    abl_nocy_R.append(R_nc); abl_nocy_A.append(compute_attack_prob(expo_nc).mean())

    # Linear EH
    sw_mod.eh_phi=eh_phi_linear_abl
    rho_le,tau_le,s_le,_,B_le,_=sca_solve(G,x_norm,v,Gam)
    R_le=compute_throughput(rho_le,tau_le,G)
    expo_le=compute_exposure(rho_le,tau_le,s_le,B_le,v)
    sw_mod.eh_phi=orig_phi
    abl_lin_R.append(R_le); abl_lin_A.append(compute_attack_prob(expo_le).mean())

np.save("results/abl_sca_R.npy",  abl_sca_R);  np.save("results/abl_sca_A.npy",  abl_sca_A)
np.save("results/abl_nocy_R.npy", abl_nocy_R); np.save("results/abl_nocy_A.npy", abl_nocy_A)
np.save("results/abl_lin_R.npy",  abl_lin_R);  np.save("results/abl_lin_A.npy",  abl_lin_A)
print("  EXP 7 saved.")

print("\n" + "="*55)
print("All simulation data saved to results/")
print("Next: run  python figures/plot_all.py")
