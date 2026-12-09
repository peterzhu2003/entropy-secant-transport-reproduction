"""Independent checks for moment identity, tensor derivatives and balances."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from tensor_extension import *
from core import solve_step
from scipy.sparse import diags

rng=np.random.default_rng(731);xy=rng.uniform(.1,.9,(100,2));D=rotating_tensor(xy,100)
split=PositiveTensorSplit(100);w=split.weights(D);recon=np.einsum('nk,ka,kb->nab',w,split.v,split.v)
assert w.min()>0 and np.max(abs(recon-D))<1e-12
eps=1e-6;div=np.zeros_like(xy)
for axis in [0,1]:
    delta=np.zeros(2);delta[axis]=eps
    deriv=(rotating_tensor(xy+delta,100)-rotating_tensor(xy-delta,100))/(2*eps)
    div+=deriv[:,axis,:]
assert max(abs(div-tensor_divergence(xy,100)).ravel())<1e-8
xx,m,A,meta=lattice_operator(24,lambda x:rotating_tensor(x,100),100)
assert abs(A-A.T).max()<1e-14 and max(abs(A@np.ones(len(m))))<1e-14
assert (A-diags(A.diagonal())).max()<=0
z=rng.normal(size=len(m));assert z@(A@z)>=0
s=HeterogeneousSorption(np.linspace(.2,2,len(m)),np.tile([.25,.5,.75],len(m)//3))
c=np.full(len(m),.7);u=s.storage(c)
assert max(abs(s.concentration(u)-c))<1e-13
dt=.001;v,info=solve_step(u,dt,m,A,s,np.zeros_like(u))
assert max(abs(v-u))<1e-10 # constant concentration, nonconstant stored mass
lam=.3;AR=A+diags(m*lam);v,info=solve_step(u,dt,m,AR,s,np.zeros_like(u));g=info['g']
assert abs(m@(v-u)+dt*(m*lam)@g)<1e-11
assert abs(m@(s.entropy(v)-s.entropy(u))+dt*g@(AR@g))<1e-11
# Constant/affine functions: cut-link scheme must exactly reproduce affine
# solutions for a constant full tensor even next to corners.
tensor=lambda x:np.tile(np.array([[.04,.015],[.015,.02]]),(len(x),1,1))
xx,m,AD,bc,bp,bw,_=dirichlet_operator(16,tensor,10)
aff=lambda x:1+.2*x[:,0]-.3*x[:,1]
rhs=np.bincount(bc,weights=bw*aff(bp),minlength=len(m))
assert max(abs(AD@aff(xx)-rhs)/m)<1e-12
assert abs(AD-AD.T).max()<1e-14
assert min(AD@np.ones(len(m)))>-1e-14
print('PASS: tensor moments, analytic divergence, graph energy, heterogeneous equilibrium, reaction balances, cut-link affine consistency.')
