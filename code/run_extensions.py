"""G: full-tensor consistency; H: periodic reactive heterogeneous medium;
I: open Darcy remediation comparison. All quantities are nondimensional.
Run: python run_extensions.py [G H I]. Files are written only under code/results.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
from matplotlib.collections import PolyCollection
from scipy.sparse import diags
from core import Sorption,Transport,cartesian,darcy,solve_step
from tensor_extension import *
from run_all import save,OUT
import time,sys,json

def tensor_exact(xy,t,ratio):
    x,y=xy.T;p=2*np.pi;v=.2*np.exp(-t)
    z=np.sin(p*x)*np.cos(p*y);c=1+v*z;ct=-v*z
    cx=v*p*np.cos(p*x)*np.cos(p*y);cy=-v*p*np.sin(p*x)*np.sin(p*y)
    cxx=-v*p*p*z;cyy=cxx;cxy=-v*p*p*np.cos(p*x)*np.sin(p*y)
    D=rotating_tensor(xy,ratio);div=tensor_divergence(xy,ratio)
    f=(1+.5/np.sqrt(c))*ct-(D[:,0,0]*cxx+2*D[:,0,1]*cxy+D[:,1,1]*cyy+div[:,0]*cx+div[:,1]*cy)
    return c,f

def G():
    rows=[]
    for ratio in [10,100]:
        for model in ['full_tensor','diagonal_control']:
            for n in ([16,32,64,128] if ratio==100 and model=='full_tensor' else [16,32,64]):
                start=time.perf_counter()
                def tensor(x):
                    D=rotating_tensor(x,ratio)
                    if model=='diagonal_control':D[:,0,1]=D[:,1,0]=0
                    return D
                xy,m,A,meta=lattice_operator(n,tensor,ratio)
                s=Sorption();u=s.storage(tensor_exact(xy,0,ratio)[0]);T=.1
                ns=int(np.ceil(T/min(.002,1/max(A.diagonal()/m))));dt=T/ns;res=0;its=0
                for j in range(ns):
                    rhs=m*tensor_exact(xy,(j+.5)*dt,ratio)[1]
                    u,info=solve_step(u,dt,m,A,s,rhs)
                    res=max(res,info['residual']);its+=info['iterations']
                err=s.concentration(u)-tensor_exact(xy,T,ratio)[0]
                row=dict(ratio=ratio,model=model,N=n,dt=dt,L1=float(m@abs(err)),L2=float(np.sqrt(m@(err*err))),Linf=float(max(abs(err))),order=0,
                         residual=res,iterations=its,seconds=time.perf_counter()-start,**meta)
                if n>16:row['order']=float(np.log2(rows[-1]['L2']/row['L2']))
                rows.append(row);print(row,flush=True)
    save('G_full_tensor',rows)
    fig,axs=plt.subplots(1,2,figsize=(10,3.8))
    for ax,ratio in zip(axs,[10,100]):
        for model in ['full_tensor','diagonal_control']:
            rr=[r for r in rows if r['ratio']==ratio and r['model']==model]
            ax.loglog([r['N'] for r in rr],[r['L2'] for r in rr],'o-',label=model.replace('_',' '))
        ax.set(xlabel='cells per direction',ylabel='L2 error',title=f'Rotating variable tensor, ratio {ratio}');ax.legend();ax.grid(alpha=.2)
        if ratio == 100:
            ax.xaxis.set_major_locator(FixedLocator([16, 32, 64, 128]))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout();fig.savefig(OUT/'G_full_tensor.png',dpi=180);plt.close(fig)
    from publication_figures import tensor as redraw
    redraw()

def H():
    n=24;xy,m,AD,meta=lattice_operator(n,lambda x:rotating_tensor(x,100),100);x,y=xy.T
    # Spatially varying isotherms, including three different singular exponents.
    K=.4+1.2*((x>.4)&(x<.6));alpha=np.where(x<1/3,.25,np.where(x<2/3,.5,.75))
    s=HeterogeneousSorption(K,alpha);lam=.15+1.5*((x>.6)&(x<.8));A=AD+periodic_advection(n)+diags(m*lam)
    # Compact C-infinity source; exact vacuum outside its support at t=0.
    r2=((x-.25)/.1)**2+((y-.5)/.13)**2;source=np.zeros(n*n);inside=r2<1
    source[inside]=np.exp(1-1/(1-r2[inside]));source/=m@source
    T=1.;ns=int(np.ceil(T/min(.02,1.5/max(A.diagonal()/m))));dt=T/ns
    u=np.zeros(n*n);E=0.;input_mass=0.;removed=0.;hist=[];snap=[];start=time.perf_counter()
    for j in range(ns):
        tm=(j+.5)*dt;rhs=m*source*(np.sin(np.pi*tm/.3)**2 if tm<.3 else 0)
        v,info=solve_step(u,dt,m,A,s,rhs);g=info['g'];En=m@s.entropy(v)
        input_mass+=dt*rhs.sum();removed+=dt*(m*lam)@g
        c=s.concentration(v)
        hist.append([(j+1)*dt,m@v,input_mass,removed,m@v+removed-input_mass,En-E+dt*g@(A@g-rhs),c.min(),info['residual'],info['iterations']])
        if j in [ns//4-1,ns//2-1,ns-1]:snap.append(((j+1)*dt,c.copy()))
        u=v;E=En
    hist=np.array(hist);np.savez_compressed(OUT/'H_heterogeneous.npz',xy=xy,volumes=m,K=K,alpha=alpha,decay=lam,history=hist,snapshot_times=[t for t,c in snap],snapshots=[c for t,c in snap])
    row=dict(N=n,dt=dt,steps=ns,minimum=float(hist[:,6].min()),mass_defect=float(max(abs(hist[:,4]))),entropy_defect=float(max(abs(hist[:,5]))),residual=float(hist[:,7].max()),input_mass=input_mass,stored_mass=float(m@u),removed_mass=removed,seconds=time.perf_counter()-start,**meta)
    save('H_heterogeneous',[row])
    fig,axs=plt.subplots(1,4,figsize=(13,3.2));cm=max(c.max() for t,c in snap)
    for ax,(t,c) in zip(axs[:3],snap):
        im=ax.imshow(c.reshape(n,n).T,origin='lower',extent=[0,1,0,1],vmin=0,vmax=cm,cmap='viridis');ax.set_title(f'c at t={t:.3f}');ax.set(xlabel='x',ylabel='y');fig.colorbar(im,ax=ax,fraction=.045)
    axs[3].plot(hist[:,0],hist[:,2],label='input');axs[3].plot(hist[:,0],hist[:,1],label='stored');axs[3].plot(hist[:,0],hist[:,3],label='removed');axs[3].legend();axs[3].set(xlabel='time',ylabel='mass');fig.tight_layout();fig.savefig(OUT/'H_heterogeneous.png',dpi=180);plt.close(fig)
    from publication_figures import heterogeneous as redraw
    redraw()

def remediation(n=24,method='secant',reactive=True,T=3.):
    mesh=cartesian(n,.2);x,y=mesh.xy.T;m=mesh.m
    k=2*(.3+np.exp(.7*np.sin(2*np.pi*x)*np.sin(2*np.pi*y)))
    k[(x>.4)&(x<.6)&(y<.7)]*=.2
    p,Q,Qb,div,lin=darcy(mesh,k);typ=np.where(mesh.bside<2,'open','wall');op=Transport(mesh,.003,Q,Qb,typ)
    K=.3+1.2*((x>.45)&(x<.65));s=HeterogeneousSorption(K,np.full(n*n,.5))
    lam=2.*((x>.55)&(x<.75)) if reactive else np.zeros(n*n);A=op.A+diags(m*lam)
    # Use the same step in both scenarios. Align the .4 pulse with the grid;
    # both midpoint and endpoint sums of sin^2 then inject exactly .2*flow.
    max_diag=op.A.diagonal()+m*2.*((x>.55)&(x<.75))
    dtmax=min(.02,1.5/max(max_diag/m));ns=15*int(np.ceil(T/(15*dtmax)));dt=T/ns
    u=np.zeros(n*n);input_mass=0.;outmass=0.;removed=0.;hist=[];snap=[];start=time.perf_counter();E=0.
    out=mesh.bside==1;inlet=mesh.bside==0;flow=Qb[out].sum()
    for j in range(ns):
        tm=(j+.5)*dt if method=='secant' else (j+1)*dt
        bc=np.where(inlet,np.sin(np.pi*tm/.4)**2 if tm<.4 else 0,0)
        rhs=op.rhs(bc);v,info=solve_step(u,dt,m,A,s,rhs,method);g=info['g'];fb=op.boundary_flux(g,bc)
        input_mass-=dt*fb[inlet].sum();outmass+=dt*fb[out].sum();removed+=dt*(m*lam)@g
        c=s.concentration(v);En=m@s.entropy(v)
        hist.append([(j+1)*dt,m@v,input_mass,outmass,removed,m@v+outmass+removed-input_mass,float(fb[out].sum()/flow),float(c.min()),info['residual'],info['iterations'],En-E+dt*g@(A@g-rhs)])
        if j in [ns//3-1,2*ns//3-1,ns-1]:snap.append(((j+1)*dt,c.copy()))
        u=v;E=En
    hist=np.array(hist);name=f'I_{n}_{method}_'+('reactive' if reactive else 'passive')
    np.savez_compressed(OUT/(name+'.npz'),xy=mesh.xy,volumes=m,permeability=k,K=K,decay=lam,history=hist,snapshot_times=[t for t,c in snap],snapshots=[c for t,c in snap],pressure=p)
    row=dict(N=n,method=method,reactive=reactive,dt=dt,steps=ns,input_mass=input_mass,stored_mass=float(m@u),outflow_mass=outmass,removed_mass=removed,peak_outflow=float(max(hist[:,6])),outflow_dose=outmass/flow,mass_defect=float(max(abs(hist[:,5]))),entropy_chain_defect=float(max(abs(hist[:,10]))),minimum=float(min(hist[:,7])),residual=float(max(hist[:,8])),iterations=int(sum(hist[:,9])),darcy_divergence=div,seconds=time.perf_counter()-start)
    print(row,flush=True)
    return row,mesh,hist,snap

def I():
    rows=[];data={}
    # Same adsorption and transport data in passive and reactive cases.
    # BE uses the same matrix/grid, and a source sample appropriate to BE.
    for n,method,reactive in [(24,'secant',False),(24,'secant',True),(24,'be',True),(40,'secant',False),(40,'secant',True)]:
        r,mesh,hist,snap=remediation(n,method,reactive);rows.append(r);data[n,method,reactive]=(mesh,hist,snap)
    save('I_remediation',rows)
    fig,axs=plt.subplots(1,3,figsize=(12,3.4))
    for (n,method,reactive),(mesh,h,snap) in data.items():
        axs[0].plot(h[:,0],h[:,6],label=f'{n}, {method}, '+('reactive' if reactive else 'passive'))
    axs[0].set(xlabel='time',ylabel='outflow concentration');axs[0].legend(fontsize=6.5)
    mesh,h,snap=data[40,'secant',True]
    for col,label in [(2,'input'),(1,'stored'),(3,'outflow'),(4,'removed')]:axs[1].plot(h[:,0],h[:,col],label=label)
    axs[1].legend(fontsize=8);axs[1].set(xlabel='time',ylabel='mass (reactive, N=40)')
    pc=PolyCollection(mesh.polygons,array=snap[-1][1],cmap='viridis',edgecolors='none');axs[2].add_collection(pc);axs[2].autoscale();axs[2].set_aspect('equal');axs[2].set_title('Reactive concentration, t=3');fig.colorbar(pc,ax=axs[2]);fig.tight_layout();fig.savefig(OUT/'I_remediation.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(10,6));cm=max(c.max() for flag in [False,True] for t,c in data[40,'secant',flag][2])
    for aa,flag in zip(axs,[False,True]):
        mesh,h,snap=data[40,'secant',flag]
        for ax,(t,c) in zip(aa,snap):
            pc=PolyCollection(mesh.polygons,array=c,cmap='viridis',clim=(0,cm),edgecolors='none');ax.add_collection(pc);ax.autoscale();ax.set_aspect('equal');ax.set_title(('Reactive' if flag else 'Passive')+f', t={t:.2f}');fig.colorbar(pc,ax=ax)
    fig.tight_layout();fig.savefig(OUT/'I_snapshots.png',dpi=180);plt.close(fig)

def G2():
    rows=[];ratio=100
    for n in [16,32,64]:
        start=time.perf_counter();xy,m,A,bcells,bpoints,bw,meta=dirichlet_operator(n,lambda x:rotating_tensor(x,ratio),ratio)
        s=Sorption();u=s.storage(tensor_exact(xy,0,ratio)[0]);T=.1
        ns=int(np.ceil(T/min(.002,1/max(A.diagonal()/m))));dt=T/ns;maxr=0;its=0
        for j in range(ns):
            # Endpoint entropy-secant boundary stage matches the same smooth
            # space-time stage used in the interior, including time remainders.
            ub=s.storage(tensor_exact(bpoints,j*dt,ratio)[0]);vb=s.storage(tensor_exact(bpoints,(j+1)*dt,ratio)[0])
            zb=s.secant(ub,vb)[0];rhs=m*tensor_exact(xy,(j+.5)*dt,ratio)[1]+np.bincount(bcells,weights=bw*zb,minlength=n*n)
            u,info=solve_step(u,dt,m,A,s,rhs);maxr=max(maxr,info['residual']);its+=info['iterations']
        err=s.concentration(u)-tensor_exact(xy,T,ratio)[0]
        row=dict(N=n,ratio=ratio,dt=dt,L1=float(m@abs(err)),L2=float(np.sqrt(m@(err*err))),Linf=float(max(abs(err))),order_L1=0,order_L2=0,residual=maxr,iterations=its,seconds=time.perf_counter()-start,**meta)
        if rows:
            row['order_L1']=float(np.log2(rows[-1]['L1']/row['L1']));row['order_L2']=float(np.log2(rows[-1]['L2']/row['L2']))
        rows.append(row);print(row,flush=True)
    save('G2_dirichlet',rows)

if __name__=='__main__':
    for name in (sys.argv[1:] or ['G','G2','H','I']):globals()[name]()
