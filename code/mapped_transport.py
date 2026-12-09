"""Smooth mapped-domain full tensors and conservative Darcy transport.

This is a mapped structured graph, not an arbitrary polygonal FV scheme.
All transport boundary concentrations are prescribed. Darcy walls do not
imply impermeable solute boundaries. No concentration clipping is used.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from core import cartesian, darcy, PreparedResolvent
from tensor_extension import dirichlet_operator


def geometry(x):
    a,b=x.T
    p=np.pi
    physical=np.stack((a+.12*np.sin(p*b),b+.08*np.sin(2*p*a)),axis=-1)
    B=np.zeros((len(x),2,2),dtype=x.dtype)
    B[:,0,0]=B[:,1,1]=1
    B[:,0,1]=.12*p*np.cos(p*b)
    B[:,1,0]=.16*p*np.cos(2*p*a)
    J=1-B[:,0,1]*B[:,1,0]
    return physical,B,J


def physical_tensor(x,ratio=10):
    angle=.35+.5*np.sin(2*np.pi*x[:,0])*np.cos(np.pi*x[:,1])
    c,s=np.cos(angle),np.sin(angle)
    scale=.002*(1+.2*np.cos(2*np.pi*x[:,1]))
    D=np.empty((len(x),2,2),dtype=x.dtype)
    D[:,0,0]=scale*(ratio*c*c+s*s)
    D[:,1,1]=scale*(ratio*s*s+c*c)
    D[:,0,1]=D[:,1,0]=scale*(ratio-1)*c*s
    return D


def pulled_tensor(x):
    phys,B,J=geometry(x)
    inv=np.linalg.inv(B)
    return J[:,None,None]*(inv@physical_tensor(phys)@inv.transpose(0,2,1))


def advection(mesh,Q,Qb):
    i,j=mesh.i,mesh.j
    qp,qm=np.maximum(Q,0),np.maximum(-Q,0)
    A=coo_matrix((np.r_[qp,-qm,-qp,qm,np.maximum(Qb,0)],
        (np.r_[i,i,j,j,mesh.bcell],np.r_[i,j,i,j,mesh.bcell])),
        shape=(len(mesh.m),len(mesh.m))).tocsr()
    return A


def build(n, manufactured=False):
    mesh=cartesian(n,stretch=0)
    x,m,AD,bc,bx,bw,meta=dirichlet_operator(n,pulled_tensor,max_ratio=100)
    phys,B,J=geometry(x)
    if manufactured:
        k=1+.4*np.sin(2*np.pi*x[:,1])
    else:
        k=np.exp(.8*np.sin(2*np.pi*x[:,0])*np.sin(2*np.pi*x[:,1]))
        k*=np.where((x[:,0]>.36)&(x[:,0]<.58)&(x[:,1]>.25)&(x[:,1]<.8),.08,1.)
    p,Q,Qb,div,pres=darcy(mesh,k)
    Aq=advection(mesh,Q,Qb)
    m=m*J
    eig=np.linalg.eigvalsh(pulled_tensor(x))
    meta.update(darcy_divergence=div,pressure_residual=pres,
                jacobian_min=float(J.min()),jacobian_max=float(J.max()),
                transformed_ratio=float(np.max(eig[:,1]/eig[:,0])))
    return dict(mesh=mesh,x=x,physical=phys,B=B,J=J,m=m,AD=AD,Aq=Aq,
                bc=bc,bx=bx,bw=bw,p=p,Q=Q,Qb=Qb,k=k,meta=meta)


def boundary_load(op,gdiff,gadv):
    return (np.bincount(op['bc'],weights=op['bw']*gdiff,minlength=len(op['m']))+
            np.bincount(op['mesh'].bcell,weights=np.maximum(-op['Qb'],0)*gadv,
                        minlength=len(op['m'])))


def boundary_exchange(op,z,gdiff,gadv):
    diffusion=np.sum(op['bw']*(z[op['bc']]-gdiff))
    convection=np.sum(np.maximum(op['Qb'],0)*z[op['mesh'].bcell]-
                      np.maximum(-op['Qb'],0)*gadv)
    return float(diffusion),float(convection)


class CertifiedHybrid:
    """A-priori schedule: secant if tau*Aii <= 2mi, otherwise backward Euler.

    The fixed, state-independent selection preserves comparison. BE is first
    order; switching does not remove the secant restriction or preserve global
    second order when BE steps occupy a nonvanishing part of the interval.
    """
    def __init__(self,m,A,s,tol=3e-12):
        self.limit=float(np.min(2*m/A.diagonal()))
        self.secant=PreparedResolvent(m,A,s,'secant',tol)
        self.be=PreparedResolvent(m,A,s,'be',tol)

    def method(self,dt):
        return 'secant' if dt<=self.limit else 'be'

    def step(self,u,dt,rhs):
        method=self.method(dt)
        v,info=getattr(self,method).step(u,dt,rhs,maxiter=4000)
        info['method']=method
        return v,info
