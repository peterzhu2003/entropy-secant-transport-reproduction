"""Conservative wide-link diffusion on a fixed periodic square.

Positive smooth tensor weights are selected by an entropy moment problem.
No mesh mapping, normal-tensor substitution, or concentration clipping.
"""
import math
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.special import logsumexp
from core import Sorption

class HeterogeneousSorption:
    def __init__(self,K,alpha):
        self.K,self.alpha=np.broadcast_arrays(np.asarray(K,float),np.asarray(alpha,float))
        self.K=self.K.ravel();self.alpha=self.alpha.ravel()
        if np.any(self.K<=0) or np.any((self.alpha<=0)|(self.alpha>=1)):raise ValueError('invalid isotherm')
        self.groups=[]
        for a in np.unique(self.alpha):
            mask=self.alpha==a;s=Sorption(alpha=float(a));s.K=self.K[mask];self.groups.append((mask,s))
    def storage(self,c):return c+self.K*c**self.alpha
    def concentration(self,u):
        out=np.empty_like(u)
        for mask,s in self.groups:out[mask]=s.concentration(u[mask])
        return out
    def entropy(self,u):
        c=self.concentration(u);a=self.alpha
        return c*c/2+self.K*a/(a+1)*c**(a+1)
    def secant(self,u,v):
        g=np.empty_like(u);dg=np.empty_like(u)
        for mask,s in self.groups:g[mask],dg[mask]=s.secant(u[mask],v[mask])
        return g,dg

class PositiveTensorSplit:
    def __init__(self,max_ratio=100,margin=.002):
        if max_ratio<1 or not 0<margin<2/(max_ratio+1):
            raise ValueError('require ratio >= 1 and margin smaller than the distance to unit circle')
        rho=(max_ratio-1)/(max_ratio+1)
        for radius in range(1,31):
            vv=np.array([(a,b) for a in range(radius+1) for b in range(-radius,radius+1)
                         if (a>0 or b>0) and math.gcd(a,abs(b))==1],int)
            ll=np.sum(vv*vv,axis=1)
            features=np.c_[(vv[:,0]**2-vv[:,1]**2)/ll,2*vv[:,0]*vv[:,1]/ll]
            angles=np.sort(np.mod(np.arctan2(features[:,1],features[:,0]),2*np.pi))
            inradius=float(np.cos(np.max(np.diff(np.r_[angles,angles[0]+2*np.pi]))/2))
            if inradius>rho+margin:break
        else:raise ValueError('anisotropy exceeds configured stencil search')
        self.v=vv;self.length2=ll;self.features=features;self.radius=radius;self.inradius=inradius
        self.max_moment_error=0.;self.max_iterations=0
    def weights(self,D):
        D=np.asarray(D);trace=D[:,0,0]+D[:,1,1]
        if np.any(trace<=0) or not np.allclose(D[:,0,1],D[:,1,0],rtol=1e-13,atol=1e-15):
            raise ValueError('tensor must be symmetric positive definite')
        w=np.c_[(D[:,0,0]-D[:,1,1])/trace,2*D[:,0,1]/trace]
        if np.any(np.linalg.norm(w,axis=1)>=self.inradius-1e-8):raise ValueError('tensor outside certified cone')
        V=self.features;lam=np.zeros_like(w)
        # Globally damped Newton for strictly convex log-partition dual.
        for it in range(100):
            zz=lam@V.T;lz=logsumexp(zz,axis=1);p=np.exp(zz-lz[:,None]);mean=p@V;r=mean-w
            err=np.max(abs(r),axis=1)
            if err.max()<2e-13:break
            h00=p@(V[:,0]**2)-mean[:,0]**2;h11=p@(V[:,1]**2)-mean[:,1]**2;h01=p@(V[:,0]*V[:,1])-mean[:,0]*mean[:,1]
            det=h00*h11-h01*h01
            delta=np.c_[(h11*r[:,0]-h01*r[:,1])/det,(h00*r[:,1]-h01*r[:,0])/det]
            delta[err<2e-13]=0
            old=lz-np.sum(lam*w,axis=1);slope=np.sum(r*delta,axis=1);fac=np.ones(len(w))
            for _ in range(35):
                trial=lam-fac[:,None]*delta
                val=logsumexp(trial@V.T,axis=1)-np.sum(trial*w,axis=1)
                ok=val<=old-1e-4*fac*slope+2e-14
                if ok.all():break
                fac[~ok]*=.5
            lam=trial
        else:raise RuntimeError('tensor entropy moment solve did not converge')
        self.max_moment_error=max(self.max_moment_error,float(err.max()));self.max_iterations=max(self.max_iterations,it)
        return trace[:,None]*p/self.length2

def lattice_operator(n,tensor,max_ratio=100,split=None):
    """A is the integrated graph matrix, m=h². Midpoint weights shared per link."""
    split=PositiveTensorSplit(max_ratio) if split is None else split
    if n<=2*split.radius:raise ValueError('grid too coarse for stencil radius')
    h=1/n;i0,j0=np.meshgrid(np.arange(n),np.arange(n),indexing='ij');ids=np.arange(n*n).reshape(n,n)
    # Four half-grid parity classes suffice for all lattice-link midpoints.
    cache={}
    for px in [0,1]:
        for py in [0,1]:
            xy=np.c_[((i0+.5+px/2)*h).ravel()%1,((j0+.5+py/2)*h).ravel()%1]
            cache[px,py]=split.weights(tensor(xy)).reshape(n,n,-1)
    rows=[];cols=[];data=[];edge_i=[];edge_j=[];weights=[]
    for k,(a,b) in enumerate(split.v):
        # gamma(x_i+h*v/2); integrated weight in 2D is exactly gamma.
        gamma=cache[a%2,b%2][(i0+a//2)%n,(j0+b//2)%n,k].ravel()
        i=ids.ravel();j=ids[(i0+a)%n,(j0+b)%n].ravel()
        rows.extend([i,i,j,j]);cols.extend([i,j,i,j]);data.extend([gamma,-gamma,-gamma,gamma])
        edge_i.append(i);edge_j.append(j);weights.append(gamma)
    A=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(n*n,n*n)).tocsr()
    xy=np.c_[((i0+.5)*h).ravel(),((j0+.5)*h).ravel()]
    meta=dict(radius=split.radius,directions=len(split.v),moment_error=split.max_moment_error,moment_iterations=split.max_iterations,inradius=split.inradius)
    return xy,np.full(n*n,h*h),A,meta

def rotating_tensor(xy,ratio=10,variable=True):
    x,y=xy.T
    theta=np.pi/6+(.35*np.sin(2*np.pi*x)*np.sin(2*np.pi*y) if variable else 0*x)
    major=.02*(1+.2*np.cos(2*np.pi*x)) if variable else np.full(len(x),.02)
    minor=major/ratio;co=np.cos(theta);si=np.sin(theta)
    D=np.zeros((len(x),2,2));D[:,0,0]=major*co*co+minor*si*si;D[:,1,1]=major*si*si+minor*co*co
    D[:,0,1]=D[:,1,0]=(major-minor)*co*si
    return D

def tensor_divergence(xy,ratio=10,variable=True):
    """Analytic derivatives: return (d_x D11+d_y D12,d_x D12+d_y D22)."""
    x,y=xy.T;p=2*np.pi
    theta=np.pi/6+(.35*np.sin(p*x)*np.sin(p*y) if variable else 0*x)
    tx=.35*p*np.cos(p*x)*np.sin(p*y) if variable else 0*x
    ty=.35*p*np.sin(p*x)*np.cos(p*y) if variable else 0*x
    d=.02*(1+.2*np.cos(p*x)) if variable else np.full(len(x),.02)
    dx=-.004*p*np.sin(p*x) if variable else 0*x
    r=1/ratio;c=np.cos(theta);s=np.sin(theta)
    a11=c*c+r*s*s;a12=(1-r)*c*s
    return np.c_[dx*a11+d*(-2*(1-r)*c*s*tx+(1-r)*(c*c-s*s)*ty),dx*a12+d*((1-r)*(c*c-s*s)*tx+2*(1-r)*c*s*ty)]

def periodic_advection(n,velocity=(.1,.05)):
    """Integrated first-order donor-cell flux for constant divergence-free q."""
    ids=np.arange(n*n).reshape(n,n);rows=[];cols=[];data=[]
    for axis,q in enumerate(velocity):
        i=ids.ravel();j=np.roll(ids,-1,axis=axis).ravel();Q=q/n
        a=max(Q,0);b=max(-Q,0)
        rows.extend([i,i,j,j]);cols.extend([i,j,i,j])
        data.extend([np.full(n*n,a),np.full(n*n,-b),np.full(n*n,-a),np.full(n*n,b)])
    return coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(n*n,n*n)).tocsr()

def dirichlet_operator(n,tensor,max_ratio=100):
    """Positive cut-link operator on [0,1]^2 with prescribed concentration.

    Internal links are shared. A link cut at fraction theta has weight
    gamma(midpoint)/theta and a known concentration at its boundary hit.
    It is second order in the interior, bounded truncation error in an O(h)
    boundary strip. The proved global L1 order is at least one, not two.
    Return bcells,bpoints,bweights to assemble r_B by bincount.
    """
    split=PositiveTensorSplit(max_ratio);R=split.radius
    if n<=2*R:raise ValueError('grid too coarse for stencil radius')
    h=1/n;ii,jj=np.meshgrid(np.arange(n),np.arange(n),indexing='ij')
    ij=np.c_[ii.ravel(),jj.ravel()];xy=(ij+.5)*h;ids=np.arange(n*n)
    rows=[];cols=[];vals=[];bcell=[];bxy=[];bmid=[];btheta=[];bdir=[]
    # Evaluate all full-link midpoints in one batch, and all cut-link midpoints
    # in a second batch. Both endpoints reuse a single internal weight.
    ei=[];ej=[];em=[];ek=[]
    for k,v in enumerate(split.v):
        dest=ij+v;valid=np.all((dest>=0)&(dest<n),axis=1)
        ei.extend(ids[valid]);ej.extend((dest[valid,0]*n+dest[valid,1]));em.extend(xy[valid]+h*v/2);ek.extend([k]*sum(valid))
        for sign in [-1,1]:
            vv=sign*v;dest=ij+vv;cut=~np.all((dest>=0)&(dest<n),axis=1)
            cells=ids[cut];start=xy[cut];theta=np.full(len(cells),np.inf)
            for axis in range(2):
                if vv[axis]>0:theta=np.minimum(theta,(1-start[:,axis])/(h*vv[axis]))
                if vv[axis]<0:theta=np.minimum(theta,-start[:,axis]/(h*vv[axis]))
            hit=start+theta[:,None]*h*vv
            bcell.extend(cells);bxy.extend(hit);bmid.extend((start+hit)/2);btheta.extend(theta);bdir.extend([k]*len(cells))
    ei=np.array(ei,int);ej=np.array(ej,int);ek=np.array(ek,int)
    # Chunking avoids a large all-links by all-directions temporary array.
    def selected_weights(points,dirs):
        out=[]
        for begin in range(0,len(points),2000):
            pts=np.asarray(points[begin:begin+2000]);kk=np.asarray(dirs[begin:begin+2000],int)
            out.extend(split.weights(tensor(pts))[np.arange(len(pts)),kk])
        return np.array(out)
    gamma=selected_weights(em,ek);bcells=np.array(bcell,int);bpoints=np.array(bxy);bw=selected_weights(bmid,bdir)/np.array(btheta)
    rows=np.r_[ei,ei,ej,ej,bcells];cols=np.r_[ei,ej,ei,ej,bcells];vals=np.r_[gamma,-gamma,-gamma,gamma,bw]
    A=coo_matrix((vals,(rows,cols)),shape=(n*n,n*n)).tocsr()
    meta=dict(radius=R,directions=len(split.v),moment_error=split.max_moment_error,boundary_links=len(bcells))
    return xy,np.full(n*n,h*h),A,bcells,bpoints,bw,meta
