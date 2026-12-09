import numpy as np
from scipy.integrate import quad
from scipy.sparse import diags
from core import *
from baseline_solver import operator,step
for alpha in [.25,.5,.75]:
 s=Sorption(alpha=alpha);u=np.logspace(-200,2,100)
 mask=u>1e-60 # avoid underflow of c=u**(1/alpha), not a physical regularization
 assert max(abs(s.storage(s.concentration(u[mask]))/u[mask]-1))<1e-12
 for a,b in [(0,1),(.1,.3),(1,1.00001)]:
  ref=quad(lambda t:s.concentration(np.array([(1-t)*a+t*b]))[0],0,1,epsabs=1e-13)[0]
  assert abs(s.secant(np.array([a]),np.array([b]))[0][0]-ref)<1e-11
m=cartesian(8,.35);typ=np.array(['dirichlet']*len(m.bcell));o=Transport(m,.02,btypes=typ);s=Sorption();dt=1.5/max(o.A.diagonal()/m.m)
u=s.storage(1+.1*np.sin(m.xy[:,0]));w=u+.02*np.cos(5*m.xy[:,1]);rhs=o.rhs(np.ones(len(m.bcell)))
v,iv=solve_step(u,dt,m.m,o.A,s,rhs);z,iz=solve_step(w,dt,m.m,o.A,s,rhs)
assert m.m@abs(v-z)<=m.m@abs(u-w)+1e-10
g=iv['g'];Fb=o.boundary_flux(g,np.ones(len(m.bcell)))
assert abs(m.m@(v-u)+dt*Fb.sum())<1e-10
assert abs(m.m@(s.entropy(v)-s.entropy(u))+dt*g@(o.A@g-rhs))<1e-10
oo=Transport(m,.02,btypes=np.array(['flux']*len(m.bcell)));r=oo.rhs(0,total=-.1)
assert abs(r.sum()-.4)<1e-13 # outward negative total flux supplies mass exactly once
on=Transport(m,.02,btypes=np.array(['open']*len(m.bcell)));r=on.rhs(0,neumann=.1)
assert abs(r.sum()-.4)<1e-13
p,Q,Qb,div,lin=darcy(m,1+np.sin(m.xy[:,0])**2)
assert div<1e-12 and lin<1e-12
L=operator((12,),(.02,),(.2,));u=s.storage(1+.1*np.sin(np.arange(12)));dt=.01
v,_=step(u,dt,L,s,tol=3e-12);z,_=solve_step(u,dt,np.ones(12)/12,L/12,s,np.zeros(12))
assert max(abs(v-z))<1e-10
mv=voronoi(10,.4)
assert abs(mv.m.sum()-1)<1e-12 and min(mv.m)>0
print('PASS: inverses, independent secant quadrature, weighted contraction, boundary signs, mass, entropy, Darcy compatibility, baseline equivalence, Voronoi partition.')
