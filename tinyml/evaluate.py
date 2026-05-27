"""
tinyml/evaluate.py
------------------
Evaluate the trained TinyML policy vs SCA:
  - Action-matching accuracy (rho, tau, s)
  - Inference latency vs SCA solve time
  - Performance under constraint violations / edge cases
Results saved to results/tinyml_eval_*.npy
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.makedirs("results", exist_ok=True)

import numpy as np
import torch
from config import *
from channel import (generate_uav_trajectories, generate_node_positions,
                     compute_association, generate_channels)
from hazard import generate_visibility
from sca_solver import (sca_solve, compute_throughput,
                        compute_exposure, compute_attack_prob)
from tinyml.model import TinyMLPolicy

# ── Load trained policy ───────────────────────────────────────────────────────
model = TinyMLPolicy()
model.load_state_dict(torch.load("tinyml/policy.pt", weights_only=True))
model.eval()
scaler = np.load("tinyml/scaler.npy")   # shape (2, 4): [x_min, x_range]
x_min, x_rng = scaler[0], scaler[1]

def tinyml_predict(B_vec, xn_vec, v_vec, k_atk=K_ATK):
    """
    Run TinyML policy for all (node, slot) pairs.
    Returns rho (N,K), tau (N,K), s (N,K).
    """
    N, K = B_vec.shape[0], xn_vec.shape[1]
    rho  = np.zeros((N,K)); tau = np.zeros((N,K)); s = np.zeros((N,K))
    for i in range(N):
        for k in range(K):
            state = np.array([B_vec[i,k], xn_vec[i,k], k_atk, v_vec[i,k]],
                             dtype=np.float32)
            state_n = (state - x_min) / x_rng
            a = model.predict(state_n)
            rho[i,k]=float(np.clip(a[0],0,1))
            tau[i,k]=float(np.clip(a[1],0,1))
            s[i,k]  =float(np.clip(a[2]*S_MAX,0,S_MAX))
    return rho, tau, s


# ── Shared topology ───────────────────────────────────────────────────────────
rng   = np.random.default_rng(RANDOM_SEED + 50)
q     = generate_uav_trajectories()
w     = generate_node_positions()
assoc = compute_association(q, w)

# ── A. Action matching on fresh realisations ──────────────────────────────────
print("A. Action matching accuracy (10 episodes)...")
match_rho=[]; match_tau=[]; match_s=[]

for ep in range(10):
    ep_rng = np.random.default_rng(RANDOM_SEED + 200 + ep)
    G, xn  = generate_channels(q, w, assoc, ep_rng)
    v      = V_BASE + 0.3*ep_rng.uniform(0,1,(NUM_NODES,K_SLOTS))
    Gam    = float(ep_rng.uniform(0.05, 0.5))

    # SCA reference
    rho_s,tau_s,s_s,_,B_s,_ = sca_solve(G,xn,v,Gam)

    # TinyML (uses SCA-initialised battery for fair comparison)
    B_init = B_s[:,0]
    from sca_solver import simulate_battery
    # Run TinyML with SCA battery initialisation
    rho_t=np.zeros((NUM_NODES,K_SLOTS)); tau_t=np.zeros((NUM_NODES,K_SLOTS))
    s_t  =np.zeros((NUM_NODES,K_SLOTS))
    B_cur = B_init.copy()
    B_traj = np.zeros((NUM_NODES,K_SLOTS+1)); B_traj[:,0]=B_cur

    for k in range(K_SLOTS):
        state_k = np.array([[B_traj[i,k], xn[i,k], K_ATK, v[i,k]]
                             for i in range(NUM_NODES)], dtype=np.float32)
        state_n = (state_k - x_min)/x_rng
        with torch.no_grad():
            acts = model(torch.tensor(state_n)).numpy()
        rho_t[:,k]=np.clip(acts[:,0],0,1); tau_t[:,k]=np.clip(acts[:,1],0,1)
        s_t[:,k]  =np.clip(acts[:,2]*S_MAX,0,S_MAX)
        for i in range(NUM_NODES):
            from swipt import eh_phi, psec
            harv=eh_phi(float(rho_t[i,k])*float(xn[i,k]))
            ein=DELTA*harv; eout=DELTA*P_CIRCUIT+LAMBDA_MAX*tau_t[i,k]*E_TX+DELTA*psec(s_t[i,k])
            B_traj[i,k+1]=float(np.clip(B_traj[i,k]+ein-eout,B_MIN,B_MAX))

    match_rho.append(np.mean(np.abs(rho_t - rho_s)))
    match_tau.append(np.mean(np.abs(tau_t - tau_s)))
    match_s.append(  np.mean(np.abs(s_t   - s_s  )))
    print(f"  ep {ep+1}: MAE rho={match_rho[-1]:.4f}  tau={match_tau[-1]:.4f}  s={match_s[-1]:.4f}")

np.save("results/tinyml_match_rho.npy", match_rho)
np.save("results/tinyml_match_tau.npy", match_tau)
np.save("results/tinyml_match_s.npy",   match_s)


# ── B. Latency comparison ─────────────────────────────────────────────────────
print("\nB. Inference latency (100 repetitions)...")
G_l, xn_l = generate_channels(q, w, assoc, rng)
v_l = V_BASE + 0.3*rng.uniform(0,1,(NUM_NODES,K_SLOTS))
B_l = np.full(NUM_NODES, B_INIT)

# SCA latency
sca_times = []
for _ in range(5):
    t0=time.time(); sca_solve(G_l,xn_l,v_l,GAMMA_DEFAULT); sca_times.append(time.time()-t0)

# TinyML latency (N*K forward passes)
ml_times = []
state_batch = np.random.rand(NUM_NODES*K_SLOTS, 4).astype(np.float32)
state_batch = (state_batch - x_min)/x_rng
state_tensor = torch.tensor(state_batch)
for _ in range(100):
    t0=time.time()
    with torch.no_grad(): model(state_tensor)
    ml_times.append(time.time()-t0)

sca_lat_ms  = np.mean(sca_times)*1000
ml_lat_ms   = np.mean(ml_times)*1000
speedup     = sca_lat_ms / ml_lat_ms

print(f"  SCA latency    : {sca_lat_ms:.1f} ms")
print(f"  TinyML latency : {ml_lat_ms:.3f} ms  (×{speedup:.0f} speedup)")

np.save("results/tinyml_sca_lat_ms.npy",  [sca_lat_ms])
np.save("results/tinyml_ml_lat_ms.npy",   [ml_lat_ms])
np.save("results/tinyml_speedup.npy",     [speedup])


# ── C. Performance under edge cases ───────────────────────────────────────────
print("\nC. Edge-case robustness...")
edge_cases = {
    "Low battery (B=0.06)"  : dict(B0=np.full(NUM_NODES,0.06)),
    "High visibility (v=1)" : dict(v_scale=1.0),
    "Low channel (xn*0.1)"  : dict(xn_scale=0.1),
    "High channel (xn*5)"   : dict(xn_scale=5.0),
}

ec_sca_R=[]; ec_ml_R=[]; ec_labels=[]
G_e,xn_e=generate_channels(q,w,assoc,rng)
v_e=V_BASE+0.3*rng.uniform(0,1,(NUM_NODES,K_SLOTS))

for label, cfg in edge_cases.items():
    B0_e  = cfg.get("B0",   np.full(NUM_NODES,B_INIT))
    xn_ee = xn_e * cfg.get("xn_scale", 1.0)
    v_ee  = np.clip(v_e * cfg.get("v_scale",  1.0), 0, 1)

    # SCA
    rho_s,tau_s,s_s,_,B_s,_=sca_solve(G_e,xn_ee,v_ee,GAMMA_DEFAULT,B0=B0_e)
    R_s=compute_throughput(rho_s,tau_s,G_e)

    # TinyML
    B_cur=B0_e.copy()
    B_trj=np.zeros((NUM_NODES,K_SLOTS+1)); B_trj[:,0]=B_cur
    rho_m=np.zeros((NUM_NODES,K_SLOTS)); tau_m=np.zeros((NUM_NODES,K_SLOTS))
    s_m  =np.zeros((NUM_NODES,K_SLOTS))
    for k in range(K_SLOTS):
        sb=np.array([[B_trj[i,k],xn_ee[i,k],K_ATK,v_ee[i,k]] for i in range(NUM_NODES)],dtype=np.float32)
        sb_n=(sb-x_min)/x_rng
        with torch.no_grad(): acts=model(torch.tensor(sb_n)).numpy()
        rho_m[:,k]=np.clip(acts[:,0],0,1); tau_m[:,k]=np.clip(acts[:,1],0,1)
        s_m[:,k]=np.clip(acts[:,2]*S_MAX,0,S_MAX)
        from swipt import eh_phi,psec
        for i in range(NUM_NODES):
            harv=eh_phi(float(rho_m[i,k])*float(xn_ee[i,k]))
            ein=DELTA*harv; eout=DELTA*P_CIRCUIT+LAMBDA_MAX*tau_m[i,k]*E_TX+DELTA*psec(s_m[i,k])
            B_trj[i,k+1]=float(np.clip(B_trj[i,k]+ein-eout,B_MIN,B_MAX))
    R_m=compute_throughput(rho_m,tau_m,G_e)

    ec_sca_R.append(R_s); ec_ml_R.append(R_m); ec_labels.append(label)
    print(f"  {label:30s}: SCA R={R_s:.1f}  ML R={R_m:.1f}  ratio={R_m/max(R_s,1e-6):.3f}")

np.save("results/tinyml_ec_sca_R.npy",  ec_sca_R)
np.save("results/tinyml_ec_ml_R.npy",   ec_ml_R)
np.save("results/tinyml_ec_labels.npy", ec_labels, allow_pickle=True)
print("tinyml/evaluate.py: done")
