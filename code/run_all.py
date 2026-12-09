from pathlib import Path
import json,csv,time,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from core import *
from baseline_solver import operator as old_operator,step as old_step,Sorption as OldSorption
OUT=Path(__file__).parent/'results';OUT.mkdir(exist_ok=True)

def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(name,rows,flush=True)

def exact(x,t,variable=True):
    X,Y=x.T;p=np.pi;v=.2*np.exp(-t);z=np.cos(p*X)*np.cos(p*Y);c=1+v*z;ct=-v*z
    d=.02*(1+.3*np.sin(2*p*X)*np.sin(2*p*Y)) if variable else np.full(len(x),.02)
    dx=.012*p*np.cos(2*p*X)*np.sin(2*p*Y) if variable else 0
    dy=.012*p*np.sin(2*p*X)*np.cos(2*p*Y) if variable else 0
    f=(1+.5/np.sqrt(c))*ct+2*p*p*d*v*z+v*p*(dx*np.sin(p*X)*np.cos(p*Y)+dy*np.cos(p*X)*np.sin(p*Y))
    return c,ct,d,f

def manufactured(mesh,dt=.002,T=.1,discrete=False,method='secant',variable=True,scale=1.):
    start=time.perf_counter();s=Sorption();c,_,d,_=exact(mesh.xy,0,variable);o=Transport(mesh,d);u=s.storage(c)
    mass=scale*mesh.m;matrix=scale*o.A
    ns=int(np.ceil(T/dt));dt=T/ns;its=0;maxr=0;scalar=0
    for j in range(ns):
        t=(j+.5)*dt if method=='secant' else (j+1)*dt;c,ct,_,f=exact(mesh.xy,t,variable)
        rhs=mass*f if not discrete else mass*(1+.5/np.sqrt(c))*ct+matrix@c
        u,info=solve_step(u,dt,mass,matrix,s,rhs,method)
        its+=info['iterations'];maxr=max(maxr,info['residual']);scalar=max(scalar,info['scalar_residual'])
    err=s.concentration(u)-exact(mesh.xy,T,variable)[0];w=mesh.m/mesh.m.sum()
    return dict(cells=len(u),dt=dt,L1=float(w@abs(err)),L2=float(np.sqrt(w@(err**2))),Linf=float(max(abs(err))),minimum=float(s.concentration(u).min()),iterations=its,seconds=time.perf_counter()-start,residual=maxr,scalar_residual=scalar),s.concentration(u)

def A():
    rows=[]
    for n in [8,16,32]:
        m=cartesian(n,.3);o=Transport(m,exact(m.xy,0)[2]);dt=min(.004,1/max(o.A.diagonal()/m.m))
        row,_=manufactured(m,dt);row['N']=n;row['order']=0 if not rows else np.log2(rows[-1]['L2']/row['L2']);rows.append(row)
    save('A_space',rows)
    for method in ['secant','be']:
        rows=[]
        for dt in [.04,.02,.01,.005]:
            row,_=manufactured(cartesian(8,.3),dt,.4,True,method);row['order']=0 if not rows else np.log2(rows[-1]['L2']/row['L2']);rows.append(row)
        save('A_time_'+method,rows)

def B():
    rows=[];fig,axes=plt.subplots(1,3,figsize=(12,3.4))
    for ax,ratio in zip(axes,[1,10,100]):
        angle=np.pi/6;R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        B=R@np.diag([np.sqrt(ratio),1]);det=np.linalg.det(B);D=.02*B@B.T
        m=cartesian(16,.25);row,c=manufactured(m,.002,variable=False,scale=det)
        # Check full tensor co-normal identity for physical face normals.
        delta=m.xy[m.j]-m.xy[m.i];nr=delta/np.linalg.norm(delta,axis=1)[:,None]
        cov=nr@np.linalg.inv(B);norm=np.linalg.norm(cov,axis=1);np_=cov/norm[:,None]
        dp=delta@B.T;ap=det*norm*m.area
        tfull=ap*np.einsum('ij,ij->i',np_@D,dp)/np.sum(dp*dp,axis=1)
        tref=det*.02*m.area/m.distance
        row.update(ratio=ratio,angle_degrees=30,D12=D[0,1],tensor_flux_defect=float(max(abs(tfull-tref))))
        rows.append(row);pc=PolyCollection([p@B.T for p in m.polygons],array=c,cmap='viridis',edgecolors='none');ax.add_collection(pc);ax.autoscale();ax.set_aspect('equal');ax.set_title(f'ratio={ratio}, angle=30 deg')
    fig.tight_layout();fig.savefig(OUT/'B_tensor.png');plt.close(fig);save('B_tensor',rows)

def evolve(mesh,o,s,T,dt,boundary,method='secant',initial=None):
    u=np.zeros(len(mesh.m)) if initial is None else s.storage(initial);start=time.perf_counter();hist=[];mass0=mesh.m@u;balance=0.;its=0;E=mesh.m@s.entropy(u)
    ns=int(np.ceil(T/dt));dt=T/ns
    for j in range(ns):
        t=(j+.5)*dt if method=='secant' else (j+1)*dt;bc=boundary(t);rhs=o.rhs(bc)
        v,info=solve_step(u,dt,mesh.m,o.A,s,rhs,method);g=info['g'];Fb=o.boundary_flux(g,bc);balance+=dt*Fb.sum();En=mesh.m@s.entropy(v)
        entropy=En-E+dt*(g@(o.A@g-rhs));out=mesh.bside==1;den=np.sum(np.maximum(o.Qb[out],0));bt=np.sum(Fb[out])/den if den>0 else 0
        hist.append([ (j+1)*dt,mesh.m@v-mass0+balance,entropy,float(s.concentration(v).min()),info['residual'],info['scalar_residual'],info['iterations'],bt,En])
        its+=info['iterations'];u=v;E=En
    h=np.array(hist)
    return s.concentration(u),h,dict(steps=ns,seconds=time.perf_counter()-start,iterations=its,min_c=float(h[:,3].min()),mass_defect=float(max(abs(h[:,1]))),entropy_defect=float(max(abs(h[:,2]))),residual=float(h[:,4].max()),scalar_residual=float(h[:,5].max()),failed_steps=0,rejected_steps=0)

def CD():
    m=cartesian(16,.3);x,y=m.xy.T;k=2*(.3+np.exp(.7*np.sin(2*np.pi*x)*np.sin(2*np.pi*y)));k[(x>.4)&(x<.6)&(y<.7)]*=.2
    p,Q,Qb,div,lin=darcy(m,k);typ=np.where(m.bside<2,'open','wall');o=Transport(m,.003,Q,Qb,typ);dt=min(.025,1.5/max(o.A.diagonal()/m.m))
    def boundary(t):return np.where(m.bside==0,np.sin(np.pi*t/.4)**2 if t<.4 else 0,0)
    rows=[];fig,ax=plt.subplots(1,3,figsize=(12,3.4))
    for method in ['secant','be']:
        c,h,r=evolve(m,o,Sorption(),2.,dt,boundary,method);r.update(method=method,darcy_divergence=div,darcy_linear_residual=lin);rows.append(r)
        np.savez_compressed(OUT/('CD_'+method+'.npz'),xy=m.xy,p=p,k=k,concentration=c,history=h,Q=Q,Qb=Qb,volumes=m.m)
        ax[2].plot(h[:,0],h[:,7],label=method)
        if method=='secant':
            for a,data,title in zip(ax[:2],[p,c],['Darcy pressure','concentration at t=2']):
                pc=PolyCollection(m.polygons,array=data,cmap='viridis');a.add_collection(pc);a.autoscale();a.set_aspect('equal');a.set_title(title);fig.colorbar(pc,ax=a)
    ax[2].set(xlabel='time',ylabel='flux-weighted outflow concentration');ax[2].legend();fig.tight_layout();fig.savefig(OUT/'CD_flow.png');plt.close(fig);save('CD_open',rows)

def E():
    n=40;x=(np.arange(n)+.5)/n;X,Y=np.meshgrid(x,x,indexing='ij');c=((abs(X-.3)<.12)&(abs(Y-.5)<.12)).astype(float).ravel()
    L=old_operator((n,n),(.008*(1+.6*np.sin(2*np.pi*X)),.0008*np.ones_like(X)),(.25,.1));m=np.full(n*n,1/(n*n));AA=diags(m)@L;rows=[];fail=[]
    for alpha in [.25,.5,.75]:
        for solver in ['baseline_Newton','monotone_resolvent']:
            s=OldSorption(alpha=alpha) if solver=='baseline_Newton' else Sorption(alpha=alpha);u=s.storage(c);t=0.;its=0;maxr=0.;start=time.perf_counter();status='complete';steps=0;mass0=m@u;entdef=0.;linmax=0.;scmax=0.
            try:
                while t<.3-1e-13:
                    H=s.entropy(u);mask=H>0;dt=min(.9*np.min(u[mask]**2/(L.diagonal()[mask]*H[mask])),.3-t)
                    if solver=='baseline_Newton':v,info=old_step(u,dt,L,s,tol=3e-12)
                    else:v,info=solve_step(u,dt,m,AA,s,np.zeros_like(u))
                    g=info['g'];entdef=max(entdef,abs(m@(s.entropy(v)-s.entropy(u))+dt*g@(AA@g)))
                    its+=info['iterations'];maxr=max(maxr,info['residual']);linmax=max(linmax,info.get('linear_residual',0));scmax=max(scmax,info.get('scalar_residual',0));u=v;t+=dt;steps+=1
            except (RuntimeError,ValueError) as e:
                status='failed';fail.append(dict(alpha=alpha,solver=solver,time=t,dt=dt,message=str(e)))
            rows.append(dict(alpha=alpha,solver=solver,status=status,reached_time=t,steps=steps,iterations=its,seconds=time.perf_counter()-start,min_c=float(s.concentration(u).min()),mass_defect=float(abs(m@u-mass0)),entropy_defect=entdef,residual=maxr,linear_residual=linmax,scalar_residual=scmax,failed_steps=int(status=='failed'),rejected_steps=0))
    save('E_vacuum',rows);(OUT/'failures.json').write_text(json.dumps(fail,indent=2))

def F():
    rows=[];fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,jitter in zip(axes,[0,.2,.4]):
        prev=None
        for n in [8,16,24]:
            m=voronoi(n,jitter);row,c=manufactured(m,.002,variable=False);row.update(N=n,jitter=jitter,volume_ratio=float(m.m.max()/m.m.min()),order=0 if prev is None else np.log(prev[1]/row['L2'])/np.log(n/prev[0]));prev=(n,row['L2']);rows.append(row)
        pc=PolyCollection(m.polygons,array=c,cmap='viridis',edgecolors='black',linewidths=.15);ax.add_collection(pc);ax.autoscale();ax.set_aspect('equal');ax.set_title(f'Voronoi jitter={jitter}')
    fig.tight_layout();fig.savefig(OUT/'F_mesh.png');plt.close(fig);save('F_mesh',rows)

if __name__=='__main__':
    started=time.perf_counter()
    for name in (sys.argv[1:] or ['A','B','CD','E','F']):globals()[name]()
    (OUT/'run_summary.json').write_text(json.dumps(dict(elapsed_seconds=time.perf_counter()-started,experiments=sys.argv[1:] or ['A','B','CD','E','F']),indent=2))
