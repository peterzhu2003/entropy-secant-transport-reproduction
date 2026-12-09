"""Conservative entropy-secant finite volumes. No sorption regularization.
Unknowns are storage densities at Cartesian cell centers; periodic boundaries.
Flux matrix L includes division by cell volume. D is grid-aligned.
"""
import numpy as np
from scipy.sparse import coo_matrix, eye, diags
from scipy.sparse.linalg import spsolve

class Sorption:
    def __init__(self, K=1., alpha=.5):
        assert K>0 and 0<alpha<1
        self.K,self.alpha=K,alpha
    def storage(self,c):
        return c+self.K*c**self.alpha
    def concentration(self,u):
        if np.min(u)<0: raise ValueError('negative storage')
        if self.alpha==.5:
            return (2*u/(self.K+np.sqrt(self.K**2+4*u)))**2
        lo=np.zeros_like(u); hi=np.minimum(u,(u/self.K)**(1/self.alpha))
        for _ in range(65):
            mid=(lo+hi)/2
            mask=self.storage(mid)<u
            lo=np.where(mask,mid,lo); hi=np.where(mask,hi,mid)
        return (lo+hi)/2
    def derivative(self,u):
        c=self.concentration(u)
        with np.errstate(divide='ignore'):
            return 1/(1+self.K*self.alpha*c**(self.alpha-1))
    def entropy(self,u):
        c=self.concentration(u); a=self.alpha
        return c*c/2+self.K*a/(a+1)*c**(a+1)
    def secant(self,u,v):
        a=self.concentration(u); b=self.concentration(v)
        if self.alpha==.5:
            s=np.sqrt(a); t=np.sqrt(b); k=self.K
            den=s+t+k
            num=.5*(s+t)*(s*s+t*t)+k/3*(s*s+s*t+t*t)
            g=num/den
            dn=.5*(s*s+t*t)+(s+t)*t+k/3*(s+2*t)
            dg=(dn*den-num)/(den*den*(2*t+k))
            return g,dg
        # Stable power differences, using symmetry to avoid cancellation.
        hi=np.maximum(a,b); lo=np.minimum(a,b)
        ratio=np.divide(lo,hi,out=np.ones_like(hi),where=hi>0)
        z=1-ratio; p=self.alpha
        def pdiff(power):
            with np.errstate(divide='ignore',invalid='ignore'):
                return -np.expm1(power*np.log1p(-z))
        den=hi*z+self.K*hi**p*pdiff(p)
        num=.5*hi**2*pdiff(2)+self.K*p/(p+1)*hi**(p+1)*pdiff(p+1)
        g=np.divide(num,den,out=(a+b)/2,where=den>0)
        close=np.abs(v-u)<=1e-6*np.maximum(u,v)
        dg=np.divide(b-g,v-u,out=self.derivative((u+v)/2)/2,where=~close)
        return g,dg

def operator(shape,D,q,kind='sg'):
    """Periodic conservative SG flux, or donor-cell baseline. Unit domain."""
    shape=tuple(shape); n=np.prod(shape); ids=np.arange(n).reshape(shape)
    rows=[]; cols=[]; vals=[]
    for axis,N in enumerate(shape):
        h=1/N
        d=np.broadcast_to(np.asarray(D[axis]),shape)
        dn=np.roll(d,-1,axis=axis); df=2*d*dn/(d+dn)
        vel=q[axis]; pe=vel*h/df
        if kind=='sg':
            def B(x):
                small=np.abs(x)<1e-5
                out=np.empty_like(x)
                out[small]=1-x[small]/2+x[small]**2/12
                out[~small]=x[~small]/np.expm1(x[~small])
                return out
            aa=df/h**2*B(-pe); bb=df/h**2*B(pe)
        else:
            aa=df/h**2+max(vel,0)/h; bb=df/h**2+max(-vel,0)/h
        i=ids.ravel(); j=np.roll(ids,-1,axis=axis).ravel()
        rows.extend([i,i,j,j]); cols.extend([i,j,i,j]); vals.extend([aa.ravel(),-bb.ravel(),-aa.ravel(),bb.ravel()])
    return coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr()

def step(u,dt,L,sorp,f=None,method='secant',tol=2e-13):
    f=np.zeros_like(u) if f is None else f
    v=u.copy(); ident=eye(len(u),format='csr');linearmax=0.
    for it in range(60):
        if method=='secant': g,dg=sorp.secant(u,v)
        else: g=sorp.concentration(v); dg=sorp.derivative(v)
        r=v-u+dt*(L@g-f)
        if np.max(np.abs(r))<tol:
            return v,dict(iterations=it,residual=float(np.max(np.abs(r))),g=g,linear_residual=linearmax)
        jac=ident+dt*L@diags(dg)
        dv=spsolve(jac,-r)
        linearmax=max(linearmax,float(np.max(abs(jac@dv+r))))
        # Active-set safeguard modifies the search direction, never the solution.
        # Acceptance still requires the original nonlinear residual tolerance.
        dv=np.where((v==0)&(dv<0),0,dv)
        lam=1.
        for _ in range(50):
            trial=v+lam*dv
            if trial.min()>=0:
                gg=sorp.secant(u,trial)[0] if method=='secant' else sorp.concentration(trial)
                rr=trial-u+dt*(L@gg-f)
                if np.max(np.abs(rr)) <= (1-1e-4*lam)*np.max(np.abs(r)):
                    v=trial; break
            lam*=.5
        else: raise RuntimeError('line search failed; no clipping is performed')
    fraction=np.divide(-v,dv,out=np.full_like(v,np.inf),where=dv<0)
    k=int(np.argmin(fraction))
    raise RuntimeError(f'nonlinear solve failed alpha={sorp.alpha}, residual={np.max(abs(r))}, step={dt}, damping={lam}, limiting_cell={k}, limiting_v={v[k]}, limiting_direction={dv[k]}, limiting_residual={r[k]}, feasible_fraction={fraction[k]}')
