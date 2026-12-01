#!/usr/bin/env python3
"""Small, deterministic algebraic checks, not new physiological experiments."""
import numpy as np
from scipy.linalg import null_space
rng=np.random.default_rng(20261201)
n=7
def lap(w):
    w=(w+w.T)/2
    np.fill_diagonal(w,0)
    return np.diag(w.sum(axis=1))-w
E=lap(rng.uniform(.1,1,(n,n)))
G1=lap(rng.uniform(.1,1,(n,n)))
G2=lap(rng.uniform(.1,1,(n,n)))
assert np.linalg.norm(E@G1-G1@E)>1e-3
I=np.eye(n); pe=.2; pa=.4; ke=1.29629; ka=.52863; kn=.232; s=1.0; c=ke*ka
P=(pe*s+ke+kn)*I+E; Q=(pa*s+ka)*I+G1
H=np.linalg.inv(P-c*np.linalg.inv(Q))
G=c*np.linalg.inv(P-np.linalg.inv(H))-(pa*s+ka)*I
np.testing.assert_allclose(G,G1,atol=2e-12,rtol=2e-12)
assert np.linalg.eigvalsh(H).min()>0
assert np.linalg.norm(G@np.ones(n))<1e-11
Z=null_space(np.ones((1,n))); A=Z.T@G1@Z; B=Z.T@G2@Z; L=Z.T@E@Z
gm=.7; eye=np.eye(n-1)
def current(m,g):
    b=np.linalg.inv(np.linalg.inv(m*g)+np.linalg.inv(L))
    return -gm*b@np.linalg.inv(b+gm*eye)
for m in np.geomspace(1e-5,1e5,31):
    bound=np.linalg.norm(np.linalg.inv(A)-np.linalg.inv(B),2)*min(m*np.linalg.norm(A,2)*np.linalg.norm(B,2),np.linalg.norm(L,2)**2/m)
    contrast=np.linalg.norm(current(m,A)-current(m,B),2)
    assert contrast<=bound*(1+1e-8)+1e-12
lo=np.linalg.norm(current(1e-6,A)-current(1e-6,B),2)
hi=np.linalg.norm(current(1e6,A)-current(1e6,B),2)
assert max(lo,hi)<np.linalg.norm(current(1,A)-current(1,B),2)
print("PASS: noncommuting conditional recovery and two-sided electrical bound smoke tests.")
