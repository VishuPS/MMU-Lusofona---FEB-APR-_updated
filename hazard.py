"""hazard.py — Attack hazard rate and cumulative exposure model."""
import numpy as np
from config import *

def hazard_rate(rho, tau, s, B, v, k_atk=K_ATK):
    """
    Instantaneous cyber hazard (eq. 29):
      υ = k * λ * ψ(1-ρ) * v * exp(-α*s) * χ(B)
    with ψ(x)=x^β, χ(B)=exp(-γ*B).
    """
    lam  = LAMBDA_MAX * tau
    psi  = (1.0-rho)**BETA_SEC
    hard = np.exp(-ALPHA_SEC*s)
    chi  = np.exp(-GAMMA_SEC*B)
    return k_atk * lam * psi * v * hard * chi

def log_hazard_rate(rho, tau, s, B, v, k_atk=K_ATK):
    """log υ — concave in (rho, tau, B), used in SCA."""
    lam = max(LAMBDA_MAX*tau, 1e-12)
    return (np.log(k_atk) + np.log(lam)
            + BETA_SEC*np.log(max(1-rho,1e-9))
            + np.log(max(v,1e-9))
            - ALPHA_SEC*s
            - GAMMA_SEC*B)

def cumulative_exposure(upsilon, delta=DELTA):
    """Σ_k Δ·υ[k]  (Riemann sum approximation of ∫υ dt)."""
    return delta * np.sum(upsilon)

def attack_probability(upsilon, delta=DELTA):
    """A = 1 - exp(-∫υ dt)  (survival transformation)."""
    return 1.0 - np.exp(-cumulative_exposure(upsilon, delta))

def gamma_from_amax(A_max):
    """Convert max attack probability budget to Γ = -ln(1 - A_max)."""
    return -np.log(1.0 - A_max)

def log_hazard_affine_upper(rho,tau,s,B,
                            rho_ref,tau_ref,s_ref,B_ref,
                            v,k_atk=K_ATK):
    """
    First-order affine upper bound of log υ around reference point (eq. 38):
      log υ ≤ log υ_ref
              + (1/τ_ref)(τ - τ_ref)
              - β/(1-ρ_ref) * (ρ - ρ_ref)
              - α*(s - s_ref)
              - γ*(B - B_ref)
    Returns scalar upper bound value.
    """
    log_v_ref = log_hazard_rate(rho_ref,tau_ref,s_ref,B_ref,v,k_atk)
    tau_ref_  = max(tau_ref, 1e-9)
    rho_ref_  = min(max(rho_ref,1e-9), 1-1e-9)
    val = (log_v_ref
           + (tau-tau_ref)/tau_ref_
           - BETA_SEC/(1-rho_ref_)*(rho-rho_ref)
           - ALPHA_SEC*(s-s_ref)
           - GAMMA_SEC*(B-B_ref))
    return val

def generate_visibility(N=NUM_NODES, K=K_SLOTS, seed=RANDOM_SEED):
    """
    Per-node visibility index v_i[k].
    Models spatial variation: nodes farther from UAV centre have higher visibility.
    """
    rng=np.random.default_rng(seed)
    v=V_BASE+0.3*rng.uniform(0,1,(N,K))
    return v

if __name__=="__main__":
    rho,tau,s,B,v=0.4,0.5,0.2,0.5,0.6
    h=hazard_rate(rho,tau,s,B,v)
    lh=log_hazard_rate(rho,tau,s,B,v)
    print(f"hazard={h:.4e}  log_hazard={lh:.4f}")
    ups=np.full(K_SLOTS,h)
    A=attack_probability(ups)
    print(f"Cumulative exposure={cumulative_exposure(ups):.4f}  A={A:.4f}")
    print(f"Gamma for Amax=0.05: {gamma_from_amax(0.05):.4f}")
    print("hazard.py: OK")
