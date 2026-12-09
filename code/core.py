"""Volume-weighted conservative graph FV; explicit face and boundary records."""
import numpy as np
from dataclasses import dataclass
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from baseline_solver import Sorption as Base

class Sorption(Base):
    def concentration(self,u):
        if np.min(u)<0: raise ValueError('negative storage')
        if self.alpha==.5: return super().concentration(u)
        # Solve t**(1/alpha)+K*t=u, t=c**alpha, from an upper bound.
        p=1/self.alpha; t=np.minimum(u/self.K,u**self.alpha)
        for _ in range(35):
            new=t-(t**p+self.K*t-u)/(p*t**(p-1)+self.K)
            if np.max(abs(new-t)/np.maximum(t,1e-300))<3e-15:
                t=new;break
            t=new
        return t**p

@dataclass
class Mesh:
    xy: np.ndarray
    m: np.ndarray
    i: np.ndarray
    j: np.ndarray
    area: np.ndarray
    distance: np.ndarray
    bcell: np.ndarray
    bxy: np.ndarray
    barea: np.ndarray
    bdistance: np.ndarray
    bside: np.ndarray
    polygons: list

def cartesian(n,stretch=.25):
    z=np.linspace(0,1,n+1); x=z+stretch*np.sin(2*np.pi*z)/(2*np.pi)
    y=z+stretch*np.sin(2*np.pi*z)/(2*np.pi);xc=(x[:-1]+x[1:])/2;yc=(y[:-1]+y[1:])/2
    X,Y=np.meshgrid(xc,yc,indexing='ij');dx=np.diff(x);dy=np.diff(y)
    ids=np.arange(n*n).reshape(n,n); ii=[];jj=[];aa=[];dd=[];bc=[];bx=[];ba=[];bd=[];bs=[];polys=[]
    for a in range(n):
        for b in range(n):
            k=ids[a,b];polys.append(np.array([[x[a],y[b]],[x[a+1],y[b]],[x[a+1],y[b+1]],[x[a],y[b+1]]]))
            if a<n-1:ii.append(k);jj.append(ids[a+1,b]);aa.append(dy[b]);dd.append(xc[a+1]-xc[a])
            if b<n-1:ii.append(k);jj.append(ids[a,b+1]);aa.append(dx[a]);dd.append(yc[b+1]-yc[b])
            for yes,pt,ar,dist,side in [(a==0,[0,yc[b]],dy[b],dx[a]/2,0),(a==n-1,[1,yc[b]],dy[b],dx[a]/2,1),(b==0,[xc[a],0],dx[a],dy[b]/2,2),(b==n-1,[xc[a],1],dx[a],dy[b]/2,3)]:
                if yes:bc.append(k);bx.append(pt);ba.append(ar);bd.append(dist);bs.append(side)
    mesh=Mesh(np.c_[X.ravel(),Y.ravel()],np.outer(dx,dy).ravel(),*[np.asarray(v) for v in [ii,jj,aa,dd,bc,bx,ba,bd,bs]],polys)
    horizontal=abs(mesh.xy[mesh.j,0]-mesh.xy[mesh.i,0])>0
    wx=np.repeat(dx,n);wy=np.tile(dy,n)
    mesh.hi=.5*np.where(horizontal,wx[mesh.i],wy[mesh.i]);mesh.hj=.5*np.where(horizontal,wx[mesh.j],wy[mesh.j])
    return mesh

def voronoi(n,jitter=.3):
    from scipy.spatial import Voronoi
    from shapely.geometry import Polygon,box,LineString
    rng=np.random.default_rng(42);x=(np.arange(n)+.5)/n;X,Y=np.meshgrid(x,x,indexing='ij');pts=np.c_[X.ravel(),Y.ravel()]+rng.uniform(-jitter,jitter,(n*n,2))/n
    # Reflected sites make all original Voronoi regions bounded.
    allpts=[]
    for sx in [-1,0,1]:
        for sy in [-1,0,1]:
            p=pts.copy()
            if sx==-1:p[:,0]=-p[:,0]
            if sx==1:p[:,0]=2-p[:,0]
            if sy==-1:p[:,1]=-p[:,1]
            if sy==1:p[:,1]=2-p[:,1]
            allpts.append(p)
    allpts=np.vstack([pts]+[p for idx,p in enumerate(allpts) if idx!=4]);v=Voronoi(allpts);domain=box(0,0,1,1)
    polygons=[Polygon(v.vertices[v.regions[v.point_region[k]]]).intersection(domain) for k in range(len(pts))]
    ii=[];jj=[];aa=[];dd=[];bc=[];bx=[];ba=[];bd=[];bs=[]
    for (i,j),rv in zip(v.ridge_points,v.ridge_vertices):
        if i>=len(pts) or j>=len(pts) or -1 in rv:continue
        edge=LineString(v.vertices[rv]).intersection(domain)
        if edge.length>1e-12:ii.append(i);jj.append(j);aa.append(edge.length);dd.append(np.linalg.norm(pts[j]-pts[i]))
    sides=[LineString([(0,0),(0,1)]),LineString([(1,0),(1,1)]),LineString([(0,0),(1,0)]),LineString([(0,1),(1,1)])]
    for k,p in enumerate(polygons):
        for side,line in enumerate(sides):
            edge=p.intersection(line)
            if edge.length>1e-12:
                mid=np.array(edge.centroid.coords[0]);bc.append(k);bx.append(mid);ba.append(edge.length);bs.append(side);bd.append(abs(pts[k,0 if side<2 else 1]-(side%2)))
    return Mesh(pts,np.array([p.area for p in polygons]),*[np.asarray(v) for v in [ii,jj,aa,dd,bc,bx,ba,bd,bs]], [np.array(p.exterior.coords) for p in polygons])

def bern(x):
    out=np.empty_like(x);small=abs(x)<1e-5;out[small]=1-x[small]/2+x[small]**2/12
    with np.errstate(over='ignore'):out[~small]=x[~small]/np.expm1(x[~small])
    return out

class Transport:
    def __init__(self,mesh,d,Q=None,Qb=None,btypes=None):
        self.mesh=mesh;N=len(mesh.m);self.Q=np.zeros(len(mesh.i)) if Q is None else Q
        self.Qb=np.zeros(len(mesh.bcell)) if Qb is None else Qb
        d=np.broadcast_to(d,(N,));di=d[mesh.i];dj=d[mesh.j]
        hi=getattr(mesh,'hi',mesh.distance/2);hj=getattr(mesh,'hj',mesh.distance/2)
        self.T=mesh.area/(hi/di+hj/dj)
        pe=self.Q/self.T;a=self.T*bern(-pe);b=self.T*bern(pe)
        i=mesh.i;j=mesh.j
        self.internal=coo_matrix((np.r_[a,-b,-a,b],(np.r_[i,i,j,j],np.r_[i,j,i,j])),shape=(N,N)).tocsr()
        self.types=np.array(['wall']*len(mesh.bcell)) if btypes is None else np.array(btypes)
        tb=mesh.barea/mesh.bdistance*d[mesh.bcell];pb=self.Qb/tb
        self.ab=np.where(self.types=='dirichlet',tb*bern(-pb),np.where(self.types=='open',np.maximum(self.Qb,0),0))
        self.bb=np.where(self.types=='dirichlet',tb*bern(pb),np.where(self.types=='open',np.maximum(-self.Qb,0),0))
        diag=np.bincount(mesh.bcell,weights=self.ab,minlength=N)
        self.A=self.internal+diags(diag)
    def rhs(self,bc,total=None,neumann=None):
        """Boundary data: concentration, outward total flux density, outward D grad c.n.
        'flux' replaces both diffusion and advection; 'open' adds -gN once.
        """
        m=self.mesh;v=self.bb*np.broadcast_to(bc,self.bb.shape)
        if total is not None:v-=np.where(self.types=='flux',m.barea*np.broadcast_to(total,self.bb.shape),0)
        if neumann is not None:v+=np.where(self.types=='open',m.barea*np.broadcast_to(neumann,self.bb.shape),0)
        return np.bincount(m.bcell,weights=v,minlength=len(m.m))
    def boundary_flux(self,g,bc,total=None,neumann=None):
        m=self.mesh;v=self.ab*g[m.bcell]-self.bb*np.broadcast_to(bc,self.bb.shape)
        if total is not None:v+=np.where(self.types=='flux',m.barea*np.broadcast_to(total,v.shape),0)
        if neumann is not None:v-=np.where(self.types=='open',m.barea*np.broadcast_to(neumann,v.shape),0)
        return v

def darcy(mesh,k):
    typ=np.where(mesh.bside<2,'dirichlet','wall');op=Transport(mesh,k,btypes=typ)
    pb=(mesh.bside==0).astype(float);r=op.rhs(pb);p=spsolve(op.A,r)
    Q=op.T*(p[mesh.i]-p[mesh.j]);Qb=op.boundary_flux(p,pb)
    div=np.bincount(mesh.i,weights=Q,minlength=len(p))-np.bincount(mesh.j,weights=Q,minlength=len(p))+np.bincount(mesh.bcell,weights=Qb,minlength=len(p))
    return p,Q,Qb,float(max(abs(div))),float(max(abs(op.A@p-r)))

def solve_step(u,dt,m,A,s,rhs,method='secant',tol=3e-12,maxiter=500):
    """Monotone scalar-resolvent Jacobi, no clipping, original residual acceptance.
    rhs is integrated volume source plus boundary load. No global linear solve.
    """
    a=A.diagonal();W=diags(a)-A;base=m*u+dt*rhs
    fun=(lambda v:s.secant(u,v)[0]) if method=='secant' else s.concentration
    lower=fun(np.zeros_like(u))
    if np.min(base-dt*a*lower)<-2e-14:raise ValueError('positivity certificate failed')
    g=lower.copy();history=[];scalarmax=0.
    for it in range(maxiter):
        target=base+dt*(W@g)
        lo=np.zeros_like(u);hi=target/m
        if hi.min()<0:raise ValueError('negative scalar RHS')
        # Bisection solves m*v+dt*a*G(u,v)=target monotonically on a valid bracket.
        for _ in range(47):
            mid=(lo+hi)/2;fm=m*mid+dt*a*fun(mid)-target
            lo=np.where(fm<0,mid,lo);hi=np.where(fm>=0,mid,hi)
        v=(lo+hi)/2;gn=fun(v)
        scalarmax=max(scalarmax,float(max(abs(m*v+dt*a*gn-target)/m)))
        residual=v-u+dt*(A@gn-rhs)/m;err=float(max(abs(residual)));history.append(err)
        g=gn
        if err<tol:return v,dict(g=g,iterations=it+1,residual=err,scalar_residual=scalarmax,linear_residual=0.,history=history)
    raise RuntimeError(f'Jacobi failed: residual={history[-1]}')


class PreparedResolvent:
    """Reusable fixed-operator scalar resolvent with a safeguarded local solve.

    The outer map, positivity certificate and coupled residual are unchanged.
    ``solve_step`` above remains the 47-bisection reproduction baseline.
    No concentration clipping or global Newton system is used here.
    """
    def __init__(self, m, A, sorption, method='secant', tol=3e-12):
        if method not in ('secant', 'be'):
            raise ValueError('unknown temporal stage')
        self.m = np.asarray(m, float)
        self.A = A.tocsr(copy=True)
        self.a = self.A.diagonal()
        self.W = (diags(self.a) - self.A).tocsr()
        self.W.eliminate_zeros()
        if np.any(self.m <= 0) or np.any(self.a < 0) or np.any(self.W.data < 0):
            raise ValueError('positive volumes and nonpositive off-diagonals required')
        self.s, self.method, self.tol = sorption, method, tol

    def step(self, u, dt, rhs, maxiter=500):
        if dt <= 0 or np.any(u < 0):
            raise ValueError('positive step and nonnegative old storage required')
        m, A, a, W, s = self.m, self.A, self.a, self.W, self.s
        base = u + dt * rhs / m
        beta = dt * a / m

        def stage(v):
            if self.method == 'secant':
                return s.secant(u, v)
            c = s.concentration(v)
            with np.errstate(divide='ignore'):
                dc = 1 / (1 + s.K * s.alpha * c ** (s.alpha - 1))
            return c, dc

        lower = stage(np.zeros_like(u))[0]
        if np.min(m * (base - beta * lower)) < -2e-14:
            raise ValueError('positivity certificate failed')
        g = lower.copy()
        history = []
        scalarmax = 0.
        evaluations = 0
        fallbacks = 0
        # Normalized local residual target; final acceptance always uses A.
        scalar_tol = self.tol * .02
        for it in range(maxiter):
            target = base + dt * (W @ g) / m
            if np.min(target) < 0:
                raise ValueError('negative scalar RHS')
            lo = np.zeros_like(u)
            hi = target.copy()
            v = hi.copy()
            done = np.zeros(len(u), dtype=bool)
            # Each eighth proposal is a bisection. Between these, accept only
            # finite Newton proposals strictly inside the valid bracket.
            for inner in range(480):
                gn, dg = stage(v)
                evaluations += 1
                residual = v + beta * gn - target
                done |= np.abs(residual) <= scalar_tol
                if np.all(done):
                    break
                active = ~done
                lo = np.where(active & (residual < 0), v, lo)
                hi = np.where(active & (residual >= 0), v, hi)
                proposal = v - residual / (1 + beta * dg)
                safe = np.isfinite(proposal) & (proposal > lo) & (proposal < hi)
                if inner % 8 == 7:
                    safe[:] = False
                fallbacks += int(np.count_nonzero(active & ~safe))
                proposal = np.where(safe, proposal, (lo + hi) / 2)
                v = np.where(active, proposal, v)
            else:
                raise RuntimeError('local safeguarded solve did not meet residual target')
            scalarmax = max(scalarmax, float(np.max(np.abs(residual))))
            residual = v - u + dt * (A @ gn - rhs) / m
            err = float(np.max(np.abs(residual)))
            history.append(err)
            g = gn
            if err < self.tol:
                return v, dict(g=g, iterations=it+1, residual=err,
                               scalar_residual=scalarmax, linear_residual=0.,
                               history=history, stage_evaluations=evaluations,
                               bisection_fallbacks=fallbacks)
        raise RuntimeError(f'prepared Jacobi failed: residual={history[-1]}')
