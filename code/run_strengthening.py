"""O: continuous manufactured mapped PDE; P: coupled mapped Darcy release.
Run serially; reported setup/advance times are single observations, not rankings.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import time,json,platform,sys,csv
import numpy as np
from scipy.sparse import diags
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import Sorption,PreparedResolvent
from tensor_extension import HeterogeneousSorption
from mapped_transport import *

OUT=Path(__file__).resolve().parent/'results'

def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def exact(x,t):
    a,b=x.T;p=np.pi;v=.15*np.exp(-t)
    s=np.sin(p*a)*np.cos(p*b)
    c=1+v*s;ct=-v*s
    grad=v*p*np.stack((np.cos(p*a)*np.cos(p*b),-np.sin(p*a)*np.sin(p*b)),axis=-1)
    cross=-v*p*p*np.cos(p*a)*np.sin(p*b)
    D=pulled_tensor(x)
    div=np.zeros((len(x),2))
    for axis in (0,1):
        z=x.astype(complex);z[:,axis]+=1e-25j
        div+=np.imag(pulled_tensor(z)[:,axis,:])/1e-25
    _,_,J=geometry(x)
    source=J*(1+.5/np.sqrt(c))*ct+(1+.4*np.sin(2*p*b))*grad[:,0]
    source-=np.sum(div*grad,axis=1)-v*p*p*s*(D[:,0,0]+D[:,1,1])+2*D[:,0,1]*cross
    source+=J*.2*c
    return c,source

def O():
    rows=[]
    for n in [16,32,64]:
        start=time.perf_counter();op=build(n,True);m=op['m'];s=Sorption()
        A=op['AD']+op['Aq']+diags(.2*m)
        solver=PreparedResolvent(m,A,s)
        setup=time.perf_counter()-start
        ns=int(np.ceil(.1/min(.001,.8*np.min(2*m/A.diagonal()))));dt=.1/ns
        u=s.storage(exact(op['x'],0)[0]);res=0;its=0;minimum=np.inf
        start=time.perf_counter()
        for j in range(ns):
            t=j*dt
            gd=s.secant(s.storage(exact(op['bx'],t)[0]),s.storage(exact(op['bx'],t+dt)[0]))[0]
            ga=s.secant(s.storage(exact(op['mesh'].bxy,t)[0]),s.storage(exact(op['mesh'].bxy,t+dt)[0]))[0]
            rhs=exact(op['x'],t+dt/2)[1]/(n*n)+boundary_load(op,gd,ga)
            u,info=solver.step(u,dt,rhs)
            res=max(res,info['residual']);its+=info['iterations'];minimum=min(minimum,float(s.concentration(u).min()))
        err=s.concentration(u)-exact(op['x'],.1)[0]
        row=dict(N=n,steps=ns,L1=float(m@abs(err)),L2=float(np.sqrt(m@(err*err))),order=0,
                 minimum=minimum,residual=res,iterations=its,setup_seconds=setup,
                 advance_seconds=time.perf_counter()-start,nnz=A.nnz,
                 csr_MiB=(A.data.nbytes+A.indices.nbytes+A.indptr.nbytes)/2**20,**op['meta'])
        if rows:row['order']=float(np.log2(rows[-1]['L2']/row['L2']))
        rows.append(row);print('O',row,flush=True)
        save('O_mapped_refinement',rows)
    return rows

def inlet(x,t):
    return np.where(x[:,0]<1e-10,np.exp(-((x[:,1]-.45)/.13)**2)*(t<=.4),0.)

def P():
    rows=[]
    for n,dt in [(16,.004),(24,.004),(32,.004),(24,.02),(24,.04)]:
        start=time.perf_counter();op=build(n);m=op['m'];x=op['x']
        s=HeterogeneousSorption(np.where(x[:,0]>.5,1.2,.5),np.full(n*n,.5))
        lam=np.where((x[:,0]>.2)&(x[:,0]<.35),1.5,0.)
        A=op['AD']+op['Aq']+diags(m*lam);solver=CertifiedHybrid(m,A,s)
        setup=time.perf_counter()-start
        u=np.zeros(n*n);history=[];diff=adv=removed=0.;res=massdef=entdef=0.;its=be=0;minimum=np.inf
        ns=round(2./dt);start=time.perf_counter()
        for j in range(ns):
            # Pulse endpoint is a time event. A stagewise constant boundary is
            # used on each side of that event; no interval straddles the jump.
            t=(j+.5)*dt;gd=inlet(op['bx'],t);ga=inlet(op['mesh'].bxy,t)
            rhs=boundary_load(op,gd,ga);old=u.copy();u,info=solver.step(u,dt,rhs);z=info['g']
            fd,fa=boundary_exchange(op,z,gd,ga);diff+=dt*fd;adv+=dt*fa;removed+=dt*(m*lam)@z
            defect=float(m@u+diff+adv+removed)
            entropy=float(m@(s.entropy(u)-s.entropy(old))+dt*z@(A@z-rhs))
            # BE gives a nonpositive chain defect; secant gives equality.
            entdef=max(entdef,abs(entropy) if info['method']=='secant' else max(0,entropy))
            res=max(res,info['residual']);its+=info['iterations'];be+=info['method']=='be'
            minimum=min(minimum,float(s.concentration(u).min()));massdef=max(massdef,abs(defect))
            history.append([t+dt/2,float(m@u),diff,adv,removed,defect])
        elapsed=time.perf_counter()-start
        row=dict(N=n,dt=dt,steps=ns,be_steps=be,secant_limit=solver.limit,
                 minimum=minimum,stored=float(m@u),diffusive_out=diff,advective_out=adv,
                 removed=removed,mass_defect=massdef,entropy_violation=entdef,residual=res,
                 iterations=its,setup_seconds=setup,advance_seconds=elapsed,nnz=A.nnz,
                 csr_MiB=(A.data.nbytes+A.indices.nbytes+A.indptr.nbytes)/2**20,**op['meta'])
        rows.append(row);print('P',row,flush=True);save('P_mapped_coupling',rows)
        np.savez(OUT/f'P_{n}_{dt:g}.npz',reference=x,physical=op['physical'],c=s.concentration(u),
                 pressure=op['p'],permeability=op['k'],history=np.array(history))
        if n==32:
            fig,axs=plt.subplots(1,3,figsize=(11,3.3),constrained_layout=True)
            # Plot exact mapped corners, preserving the bent physical boundary.
            a,b=np.meshgrid(np.linspace(0,1,n+1),np.linspace(0,1,n+1),indexing='ij')
            verts=geometry(np.c_[a.ravel(),b.ravel()])[0].reshape(n+1,n+1,2)
            for ax,values,title in zip(axs,[op['k'],op['p'],s.concentration(u)],['Reference conductivity k','Computed Darcy pressure','Concentration at T=2']):
                im=ax.pcolormesh(verts[:,:,0],verts[:,:,1],values.reshape(n,n),shading='flat',cmap='viridis',rasterized=True)
                for k in range(0,n+1,4):
                    ax.plot(verts[k,:,0],verts[k,:,1],color='white',lw=.35,alpha=.5)
                    ax.plot(verts[:,k,0],verts[:,k,1],color='white',lw=.35,alpha=.5)
                ax.set(title=title,xlabel='x',ylabel='y',aspect='equal');fig.colorbar(im,ax=ax,shrink=.8)
            fig.savefig(OUT/'P_mapped_coupling.png',dpi=180);plt.close(fig)
    return rows

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    (OUT/'strengthening_environment.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),threads=1),indent=2))
    for test in (sys.argv[1:] or ['O','P']):globals()[test]()
