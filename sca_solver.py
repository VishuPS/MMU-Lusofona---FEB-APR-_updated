"""
sca_solver.py  —  SCA optimiser + four formally defined baselines.
Battery dynamics use inequality (energy overflow clipped to B_MAX).
"""
import numpy as np
import cvxpy as cp
from config import *
from swipt import eh_phi, eh_phi_deriv, uplink_sinr, uplink_rate, psec
from hazard import hazard_rate, log_hazard_rate


# ─── Simulation helpers ──────────────────────────────────────────────────────

def simulate_battery(rho, tau, s, x_norm, B0=None):
    N,K = rho.shape
    if B0 is None: B0 = np.full(N, B_INIT)
    B = np.zeros((N,K+1)); B[:,0] = B0.copy()
    for k in range(K):
        for i in range(N):
            harv = eh_phi(float(rho[i,k])*float(x_norm[i,k]))
            ein  = DELTA*harv
            eout = DELTA*P_CIRCUIT + LAMBDA_MAX*tau[i,k]*E_TX + DELTA*psec(s[i,k])
            B[i,k+1] = float(np.clip(B[i,k]+ein-eout, B_MIN, B_MAX))
    return B

def compute_throughput(rho, tau, G, Pt=PT_DEFAULT):
    N,K = G.shape; R = 0.0
    for k in range(K):
        agg = LAMBDA_MAX*np.sum(tau[:,k])
        for i in range(N):
            p_ul = np.exp(-ZETA*DELTA*(agg - LAMBDA_MAX*tau[i,k]))
            R   += DELTA*LAMBDA_MAX*tau[i,k]*p_ul*uplink_rate(uplink_sinr(G[i,k],Pt))
    return R

def compute_exposure(rho, tau, s, B, v):
    N,K = rho.shape; expo = np.zeros(N)
    for k in range(K):
        for i in range(N):
            expo[i] += DELTA*hazard_rate(rho[i,k],tau[i,k],s[i,k],B[i,k],v[i,k])
    return expo

def compute_attack_prob(expo): return 1.0 - np.exp(-expo)


# ─── SCA ─────────────────────────────────────────────────────────────────────

def sca_solve(G, x_norm, v, Gamma,
              Pt=PT_DEFAULT, B0=None,
              max_iter=SCA_MAX_ITER, tol=SCA_TOL, verbose=False):
    N,K = G.shape
    if B0 is None: B0 = np.full(N, B_INIT)

    rate    = np.array([[uplink_rate(uplink_sinr(G[i,k],Pt))
                         for k in range(K)] for i in range(N)])
    rhs_c   = -np.log(P_UL_MIN)/(ZETA*DELTA*LAMBDA_MAX)   # contention RHS
    tau_init = min(0.15, rhs_c/(N)*0.5)

    rho_t = np.full((N,K), 0.60)
    tau_t = np.full((N,K), tau_init)
    s_t   = np.full((N,K), 0.05)
    B_t   = simulate_battery(rho_t, tau_t, s_t, x_norm, B0.copy())
    obj_history      = []
    rho_norm_history = []   # NEW: tracks ||rho^(t+1) - rho^(t)||

    for it in range(max_iter):
        dr = 0.0
        rho_v = cp.Variable((N,K), name="rho")
        tau_v = cp.Variable((N,K), name="tau")
        s_v   = cp.Variable((N,K), name="s")
        B_v   = cp.Variable((N,K+1), name="B")
        cons  = []

        # Box constraints
        cons += [rho_v >= 0, rho_v <= 1,
                 tau_v >= 0, tau_v <= 1,
                 s_v   >= 0, s_v   <= S_MAX,
                 B_v   >= B_MIN, B_v <= B_MAX,
                 B_v[:,0] == B0]

        # Battery dynamics (INEQUALITY — handles capacity saturation)
        for k in range(K):
            for i in range(N):
                xr    = float(rho_t[i,k])*float(x_norm[i,k])
                a_eh  = float(eh_phi_deriv(xr))
                b_eh  = float(eh_phi(xr) - a_eh*xr)
                phi_s = a_eh*(rho_v[i,k]*float(x_norm[i,k])) + b_eh
                ein   = DELTA*phi_s
                eout  = DELTA*P_CIRCUIT + LAMBDA_MAX*E_TX*tau_v[i,k] + DELTA*C_SEC*s_v[i,k]
                # B[k+1] ≤ B[k] + ein - eout   (battery can't exceed capacity)
                cons.append(B_v[i,k+1] <= B_v[i,k] + ein - eout)
                # B[k+1] ≥ B[k] - eout         (can't drain below floor)
                cons.append(B_v[i,k+1] >= B_v[i,k] - eout)

        # Contention (linear, eq. 35)
        for k in range(K):
            for i in range(N):
                others = [tau_v[j,k] for j in range(N) if j != i]
                if others:
                    cons.append(cp.sum(others) <= rhs_c)

        # Cyber exposure (affine linearisation, eq. 40e)
        for i in range(N):
            terms = []
            for k in range(K):
                rr=float(rho_t[i,k]); tr=float(tau_t[i,k])
                sr=float(s_t[i,k]);   Br=float(B_t[i,k]); vi=float(v[i,k])
                log_vr  = log_hazard_rate(rr,tr,sr,Br,vi)
                ups_ref = float(np.exp(log_vr))
                tr_ = max(tr,1e-9); rr_ = float(np.clip(rr,1e-9,1-1e-9))
                lin = (1.0 + (tau_v[i,k]-tr)/tr_
                       - BETA_SEC/(1-rr_)*(rho_v[i,k]-rr)
                       - ALPHA_SEC*(s_v[i,k]-sr)
                       - GAMMA_SEC*(B_v[i,k]-Br))
                terms.append(DELTA*ups_ref*lin)
            cons.append(cp.sum(terms) <= Gamma)

        # Objective
        obj = cp.sum([DELTA*LAMBDA_MAX*tau_v[i,k]*float(rate[i,k])
                      for i in range(N) for k in range(K)])
        prob = cp.Problem(cp.Maximize(obj), cons)

        try: prob.solve(solver=cp.CLARABEL, verbose=False)
        except Exception:
            try: prob.solve(solver=cp.SCS, verbose=False, eps=1e-4)
            except: pass

        if prob.status not in ("optimal","optimal_inaccurate") or rho_v.value is None:
            if verbose: print(f"  iter {it+1}: {prob.status} — keeping current")
            obj_history.append(obj_history[-1] if obj_history else
                               compute_throughput(rho_t,tau_t,G,Pt))
            rho_norm_history.append(0.0)   # NEW — dr not defined on solver failure
            break

        rho_n = np.clip(rho_v.value, 0,1)
        tau_n = np.clip(tau_v.value, 0,1)
        s_n   = np.clip(s_v.value,   0,S_MAX)
        obj_history.append(float(prob.value))
        rho_norm_history.append(float(dr))   # NEW

        dr=np.linalg.norm(rho_n-rho_t); dt=np.linalg.norm(tau_n-tau_t)
        rho_norm_history.append(float(dr))   # NEW
        if verbose:
            print(f"  iter {it+1:2d}: obj={prob.value:.4f}  Δρ={dr:.2e}  Δτ={dt:.2e}")
        rho_t=rho_n; tau_t=tau_n; s_t=s_n
        B_t = simulate_battery(rho_t,tau_t,s_t,x_norm,B0.copy())
        if dr+dt < tol and it > 2: break

    return rho_t, tau_t, s_t, obj_history, simulate_battery(rho_t,tau_t,s_t,x_norm,B0.copy()), rho_norm_history


# ─── Baselines ───────────────────────────────────────────────────────────────

def _baseline(G,x_norm,v,rho_v,tau_v,s_v,Pt=PT_DEFAULT):
    N,K=G.shape
    rho=np.full((N,K),rho_v); tau=np.full((N,K),tau_v); s=np.full((N,K),s_v)
    B=simulate_battery(rho,tau,s,x_norm)
    return rho,tau,s,compute_throughput(rho,tau,G,Pt),B,compute_exposure(rho,tau,s,B,v)

def baseline_static(G,x_norm,v,Pt=PT_DEFAULT):
    """ρ=0.5, τ=0.30, s=0  (fixed for all nodes/slots)."""
    return _baseline(G,x_norm,v,0.50,0.30,0.0,Pt)

def baseline_rate_greedy(G,x_norm,v,Pt=PT_DEFAULT):
    """ρ=0.15, τ=0.35, s=0  (maximise ID power fraction and access)."""
    return _baseline(G,x_norm,v,0.15,0.35,0.0,Pt)

def baseline_eh_greedy(G,x_norm,v,Pt=PT_DEFAULT):
    """ρ=0.92, τ=0.08, s=0  (maximise energy harvesting)."""
    return _baseline(G,x_norm,v,0.92,0.08,0.0,Pt)

def baseline_security_first(G,x_norm,v,Pt=PT_DEFAULT):
    """ρ=0.60, τ=0.08, s=S_MAX  (minimise attack exposure)."""
    return _baseline(G,x_norm,v,0.60,0.08,S_MAX,Pt)


if __name__ == "__main__":
    from channel import (generate_uav_trajectories, generate_node_positions,
                         compute_association, generate_channels)
    from hazard import generate_visibility
    rng=np.random.default_rng(RANDOM_SEED)
    q=generate_uav_trajectories(); w=generate_node_positions()
    assoc=compute_association(q,w); G,x_norm=generate_channels(q,w,assoc,rng)
    v=generate_visibility()

    print("Running SCA (verbose)...")
    rho,tau,s,hist,B,rho_norms=sca_solve(G,x_norm,v,GAMMA_DEFAULT,verbose=True)
    print(f"\nSCA: R={R:.3f}  expo_mean={expo.mean():.4f}  iters={len(hist)}  final_rho_norm={rho_norms[-1]:.4e}")
    R=compute_throughput(rho,tau,G); expo=compute_exposure(rho,tau,s,B,v)
    print(f"\nSCA: R={R:.3f}  expo_mean={expo.mean():.4f}  iters={len(hist)}")

    for name,fn in [("Static",baseline_static),("Rate-Greedy",baseline_rate_greedy),
                    ("EH-Greedy",baseline_eh_greedy),("Security-First",baseline_security_first)]:
        _,_,_,Rb,_,eb=fn(G,x_norm,v)
        print(f"  {name:16s}: R={Rb:.3f}  expo={eb.mean():.4f}")
    print("sca_solver.py: OK")
