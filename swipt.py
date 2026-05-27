"""swipt.py — SWIPT receiver, EH model, battery dynamics (normalised units)."""
import numpy as np
from config import *

# ── EH model ──────────────────────────────────────────────────────────────────
def _sigmoid(x): return 1.0/(1.0+np.exp(-np.clip(x,-50,50)))

def eh_phi(x_norm):
    """Normalised EH output phi(x_norm) in [0,1]."""
    phi0 = _sigmoid(-EH_A*EH_B)
    return np.clip((_sigmoid(EH_A*(x_norm-EH_B))-phi0)/(1.0-phi0), 0.0, 1.0)

def eh_phi_deriv(x_norm):
    """d phi / d x_norm — used in SCA linearisation."""
    s    = _sigmoid(EH_A*(x_norm-EH_B))
    phi0 = _sigmoid(-EH_A*EH_B)
    return EH_A*s*(1.0-s)/(1.0-phi0)

def eh_linear_surrogate(x_norm, x_ref):
    """Affine surrogate: phi(x) ≈ a*x + b, tight at x_ref."""
    a = float(eh_phi_deriv(x_ref))
    b = float(eh_phi(x_ref) - a*x_ref)
    return a, b

# ── Uplink ────────────────────────────────────────────────────────────────────
def uplink_sinr(G, Pt=PT_DEFAULT):
    return Pt*G/NOISE_POWER

def uplink_rate(sinr):
    return np.log2(1.0+sinr)

def uplink_success_prob_vec(tau):
    """p_ul[i] = exp(-zeta*delta*sum_{j!=i} lambda_j)  for all i."""
    N   = len(tau)
    agg = LAMBDA_MAX*np.sum(tau)
    return np.array([np.exp(-ZETA*DELTA*(agg-LAMBDA_MAX*tau[i])) for i in range(N)])

# ── Per-slot throughput ───────────────────────────────────────────────────────
def slot_throughput(tau_i, p_ul_i, G_i, Pt=PT_DEFAULT):
    sinr = uplink_sinr(G_i, Pt)
    return DELTA*LAMBDA_MAX*tau_i*p_ul_i*uplink_rate(sinr)

# ── Battery ───────────────────────────────────────────────────────────────────
def psec(s): return C_SEC*s          # [norm/s]

def battery_step(B, rho, tau, s, x_norm):
    """One-step battery update (normalised)."""
    harv = eh_phi(rho*x_norm)
    ein  = DELTA*harv
    eout = DELTA*P_CIRCUIT + LAMBDA_MAX*tau*E_TX + DELTA*psec(s)
    return float(np.clip(B+ein-eout, B_MIN, B_MAX))

def battery_trajectory(rho,tau,s,x_norm,B0=B_INIT):
    K=len(rho); B=np.zeros(K+1); B[0]=B0
    for k in range(K): B[k+1]=battery_step(B[k],rho[k],tau[k],s[k],x_norm[k])
    return B

if __name__=="__main__":
    import numpy as np
    x=np.linspace(0,3,6)
    print("EH phi:", np.round(eh_phi(x),4))
    rho=np.full(K_SLOTS,0.7); tau=np.full(K_SLOTS,0.3)
    s=np.full(K_SLOTS,0.2);   xn=np.full(K_SLOTS,1.0)
    B=battery_trajectory(rho,tau,s,xn)
    print(f"Battery: start={B[0]:.3f}  end={B[-1]:.3f}  min={B.min():.3f}")
    print("swipt.py: OK")
