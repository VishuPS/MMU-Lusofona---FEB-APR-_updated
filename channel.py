"""channel.py — A2G channel model."""
import numpy as np
from config import *

def generate_uav_trajectories(K=K_SLOTS):
    q = np.zeros((NUM_UAVS,K,3))
    angles = np.linspace(0,2*np.pi,K,endpoint=False)
    for m in range(NUM_UAVS):
        cx,cy = UAV_CENTERS[m]
        q[m,:,0] = cx+UAV_RADIUS*np.cos(angles+m*np.pi)
        q[m,:,1] = cy+UAV_RADIUS*np.sin(angles+m*np.pi)
        q[m,:,2] = UAV_ALTITUDE
    return q

def generate_node_positions(seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    w = np.zeros((NUM_NODES,3))
    w[:,0] = rng.uniform(20,AREA_SIZE-20,NUM_NODES)
    w[:,1] = rng.uniform(20,AREA_SIZE-20,NUM_NODES)
    return w

def link_distance(q_m,w_i): return np.linalg.norm(q_m-w_i)

def elevation_deg(q_m,w_i):
    dxy = max(np.sqrt((q_m[0]-w_i[0])**2+(q_m[1]-w_i[1])**2),1e-6)
    return np.degrees(np.arctan(q_m[2]/dxy))

def los_prob(th): return 1.0/(1.0+A_ENV*np.exp(-B_ENV*(th-THETA0)))

def large_scale_mean(d,th):
    p=los_prob(th)
    return p*BETA0*d**(-ALPHA_LOS)/ETA_LOS+(1-p)*BETA0*d**(-ALPHA_NLOS)/ETA_NLOS

def large_scale_sample(d,th,rng):
    p=los_prob(th)
    is_los=rng.random()<p
    alpha,eta,sig=(ALPHA_LOS,ETA_LOS,SIGMA_LOS_DB) if is_los else (ALPHA_NLOS,ETA_NLOS,SIGMA_NLOS_DB)
    return BETA0*d**(-alpha)/eta*10**(rng.normal(0,sig)/10)

def rician_k(th): return K_MIN+(K_MAX-K_MIN)/(1.0+np.exp(-KAPPA*(th-THETA0_K)))

def rician_power_sample(K_fac,rng):
    phi=rng.uniform(0,2*np.pi); s=np.sqrt(K_fac/(K_fac+1)); v=1/(2*(K_fac+1))
    return (s*np.cos(phi)+rng.normal(0,np.sqrt(v)))**2+(s*np.sin(phi)+rng.normal(0,np.sqrt(v)))**2

def channel_gain_sample(q_m,w_i,rng):
    d=link_distance(q_m,w_i); th=elevation_deg(q_m,w_i)
    return large_scale_sample(d,th,rng)*rician_power_sample(rician_k(th),rng)

def channel_gain_mean(q_m,w_i):
    return large_scale_mean(link_distance(q_m,w_i),elevation_deg(q_m,w_i))

def compute_association(q,w):
    N,M,K=w.shape[0],q.shape[0],q.shape[1]
    assoc=np.zeros((N,K),dtype=int)
    for k in range(K):
        for i in range(N):
            assoc[i,k]=int(np.argmax([channel_gain_mean(q[m,k],w[i]) for m in range(M)]))
    return assoc

def generate_channels(q,w,assoc,rng):
    """Returns G[N,K], x_norm[N,K] = Pt*G/P_REF (normalised received power)."""
    N,K=w.shape[0],q.shape[1]
    G=np.zeros((N,K))
    for k in range(K):
        for i in range(N):
            G[i,k]=channel_gain_sample(q[assoc[i,k],k],w[i],rng)
    x_norm = PT_DEFAULT*G/P_REF
    return G, x_norm

if __name__=="__main__":
    rng=np.random.default_rng(RANDOM_SEED)
    q=generate_uav_trajectories(); w=generate_node_positions()
    assoc=compute_association(q,w)
    G,x_norm=generate_channels(q,w,assoc,rng)
    print(f"x_norm: min={x_norm.min():.3f}  max={x_norm.max():.3f}  mean={x_norm.mean():.3f}")
    print("channel.py: OK")
