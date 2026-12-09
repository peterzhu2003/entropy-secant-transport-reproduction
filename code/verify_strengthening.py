"""Independent geometry, PDE source, coupling and hybrid structure checks."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.sparse import csr_matrix
from core import Sorption
from mapped_transport import *
from run_strengthening import exact

rng=np.random.default_rng(312)
x=rng.uniform(.1,.9,(30,2));phys,B,J=geometry(x)
assert np.all(J>1-.0192*np.pi**2-1e-14)
assert np.allclose(np.linalg.det(B),J)
# Independent physical/reference quadratic-energy identity.
g=rng.normal(size=(30,2));gx=np.linalg.solve(B.transpose(0,2,1),g[...,None])[...,0]
assert np.allclose(np.einsum('ni,nij,nj->n',g,pulled_tensor(x),g),
                   J*np.einsum('ni,nij,nj->n',gx,physical_tensor(phys),gx),rtol=1e-12)
# Independently finite-difference divergence of the COMPLETE tensor flux.
eps=2e-5;t=.07
def flux(x):
    a,b=x.T;v=.15*np.exp(-t);p=np.pi
    g=v*p*np.c_[np.cos(p*a)*np.cos(p*b),-np.sin(p*a)*np.sin(p*b)]
    c=exact(x,t)[0]
    f=-np.einsum('nij,nj->ni',pulled_tensor(x),g)
    f[:,0]+=(1+.4*np.sin(2*p*b))*c
    return f
div=np.zeros(len(x))
for axis in (0,1):
    dx=np.zeros_like(x);dx[:,axis]=eps
    div+=(flux(x+dx)[:,axis]-flux(x-dx)[:,axis])/(2*eps)
c,source=exact(x,t);ct=-(c-1)
independent=J*(1+.5/np.sqrt(c))*ct+div+J*.2*c
assert np.max(abs(independent-source))<2e-8
op=build(16,True)
assert np.max(abs(op['p']-(1-op['x'][:,0])))<2e-13
A=op['AD']+op['Aq'];m=op['m']
assert np.min(np.asarray(A.sum(axis=0)))>-1e-12
assert np.min(np.asarray(A.sum(axis=1)))>-1e-12
assert op['meta']['darcy_divergence']<2e-13
g1=rng.uniform(0,1,len(op['bc']));g2=rng.uniform(0,1,len(op['Qb']));z=rng.uniform(0,1,len(m))
rhs=boundary_load(op,g1,g2)
assert abs(np.sum(A@z-rhs)-sum(boundary_exchange(op,z,g1,g2)))<1e-12
# Constant concentration is preserved including mapped boundary loads.
assert np.max(abs(A@np.ones(len(m))-boundary_load(op,np.ones(len(g1)),np.ones(len(g2)))))<2e-13
# Large-step BE: dry cells, unequal volumes, comparison, mass, entropy.
s=Sorption();m=np.array([.3,.7]);A=csr_matrix([[1.,-1.],[-1.,1.]])
solver=CertifiedHybrid(m,A,s);u=np.array([0.,1.]);dt=4*solver.limit
v,info=solver.step(u,dt,np.zeros(2));w,_=solver.step(u+.1,dt,np.zeros(2))
assert info['method']=='be' and min(v)>=0 and np.all(w>=v-1e-11)
assert abs(m@(v-u))<1e-11
assert m@(s.entropy(v)-s.entropy(u))+dt*info['g']@(A@info['g'])<1e-11
assert solver.method(.5*solver.limit)=='secant'
print('PASS: mapping energy, independent PDE source, Darcy exactness/divergence, boundary accounting, constant states, large-step hybrid positivity/comparison/mass/entropy')
