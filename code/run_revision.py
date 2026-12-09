"""J--M: angle sensitivity, measured work/precision and solver efficiency.

Run sequentially for meaningful wall-clock samples; three repeats for timings.
Existing A--I data and baseline failures are preserved.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import csv
import json
import platform
import sys
import time
import numpy as np
import scipy
from scipy.sparse import diags
from core import Sorption, PreparedResolvent, solve_step, cartesian, Transport, darcy
from baseline_solver import operator
from tensor_extension import lattice_operator, rotating_tensor, PositiveTensorSplit, HeterogeneousSorption

OUT = Path(__file__).resolve().parent/'results'
REPEATS = 3

def save(name, rows):
    with (OUT/(name+'.csv')).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{name}: {len(rows)} rows', flush=True)

def exact(xy, t):
    x, y = xy.T
    z = .2*np.exp(-t)*np.sin(2*np.pi*x)*np.cos(2*np.pi*y)
    c = 1+z
    ct = -z
    cxx = -4*np.pi**2*z
    cxy = -4*np.pi**2*.2*np.exp(-t)*np.cos(2*np.pi*x)*np.sin(2*np.pi*y)
    return c, ct, cxx, cxy

def integrate(xy, m, A, ns, T=.4, method='secant', solver='fast', source=None):
    start = time.perf_counter()
    sorp = Sorption()
    u = sorp.storage(exact(xy, 0)[0])
    dt = T/ns
    fast = PreparedResolvent(m, A, sorp, method) if solver == 'fast' else None
    its = 0
    maxres = 0.
    maxscalar = 0.
    evaluations = 0
    for j in range(ns):
        t = (j+.5)*dt if method == 'secant' else (j+1)*dt
        c, ct, _, _ = exact(xy, t)
        rhs = m*(1+.5/np.sqrt(c))*ct + A@c if source is None else m*source(xy, t)
        u, info = (fast.step(u, dt, rhs) if fast is not None else
                   solve_step(u, dt, m, A, sorp, rhs, method))
        its += info['iterations']
        maxres = max(maxres, info['residual'])
        maxscalar = max(maxscalar, info['scalar_residual'])
        evaluations += info.get('stage_evaluations', 48*info['iterations'])
    seconds = time.perf_counter()-start
    c = sorp.concentration(u)
    err = c-exact(xy, T)[0]
    return dict(dt=dt, steps=ns, L1=float(m@abs(err)),
                L2=float(np.sqrt(m@(err*err))), minimum=float(c.min()),
                residual=maxres, scalar_residual=maxscalar, iterations=its,
                stage_evaluations=evaluations, seconds=seconds), c

def J():
    rows = []
    for ratio in (10, 100):
        for angle in range(0, 180, 15):
            t = np.deg2rad(angle)
            R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            D = R@np.diag([.02, .02/ratio])@R.T
            tensor = lambda x: np.broadcast_to(D, (len(x), 2, 2))
            def source(x, t):
                c, ct, cxx, cxy = exact(x, t)
                return (1+.5/np.sqrt(c))*ct-(D[0,0]+D[1,1])*cxx-2*D[0,1]*cxy
            previous = None
            for n in (32, 64):
                xy, m, A, meta = lattice_operator(n, tensor, ratio)
                row, _ = integrate(xy, m, A, 50, .1, source=source)
                order = np.log2(previous/row['L2']) if previous else 0.
                previous = row['L2']
                rows.append(dict(ratio=ratio, angle=angle, N=n, order=order, **row, **meta))
            print(f'J ratio={ratio} angle={angle}: L2={row["L2"]:.3e}', flush=True)
    save('J_angles', rows)
    scope = []
    for ratio in (1, 10, 100, 1000):
        try:
            s = PositiveTensorSplit(ratio)
            scope.append(dict(ratio=ratio, status='accepted', radius=s.radius,
                              directions=len(s.v), margin=s.inradius-(ratio-1)/(ratio+1)))
        except ValueError:
            scope.append(dict(ratio=ratio, status='default_margin_rejected', radius='', directions='', margin=''))
    save('J_scope', scope)

def K():
    xy, m, A, _ = lattice_operator(16, lambda x: rotating_tensor(x, 100), 100)
    raw = []
    for method in ('secant', 'be'):
        for ns in ((10, 20, 40, 80) if method == 'secant' else (10,20,40,80,160,320,640,1280)):
            for repeat in range(REPEATS):
                row, _ = integrate(xy, m, A, ns, method=method)
                raw.append(dict(method=method, repeat=repeat, **row))
            print(f'K {method} ns={ns}: L2={row["L2"]:.3e}', flush=True)
    save('K_work_precision_raw', raw)
    summary = []
    for method in ('secant', 'be'):
        previous = None
        for ns in sorted({r['steps'] for r in raw if r['method']==method}):
            rr = [r for r in raw if r['method']==method and r['steps']==ns]
            r = rr[0]
            times = [r['seconds'] for r in rr]
            order = np.log2(previous/r['L2']) if previous else 0.
            previous = r['L2']
            summary.append(dict(method=method, steps=ns, dt=r['dt'], L2=r['L2'], order=order,
                                median_seconds=float(np.median(times)), min_seconds=min(times),
                                max_seconds=max(times), residual=max(r['residual'] for r in rr)))
    save('K_work_precision', summary)
    targets = []
    for target in (1e-4, 3e-5, 1e-5):
        for method in ('secant', 'be'):
            eligible = [r for r in summary if r['method']==method and r['L2']<=target]
            best = min(eligible, key=lambda r:r['median_seconds']) if eligible else None
            targets.append(dict(target=target, method=method, status='measured' if best else 'not_reached',
                                steps=best['steps'] if best else '', error=best['L2'] if best else '',
                                median_seconds=best['median_seconds'] if best else ''))
    save('K_targets', targets)

def L():
    from run_extensions import tensor_exact
    raw = []
    summaries = []
    for ratio in (10, 100):
        for n in (16, 32, 64):
            setup = []
            for _ in range(REPEATS):
                start = time.perf_counter()
                xy, m, A, meta = lattice_operator(n, lambda x: rotating_tensor(x, ratio), ratio)
                setup.append(time.perf_counter()-start)
            runs = {'bisection': [], 'fast': []}
            final = {}
            # Alternate execution order so warm-up/order effects are visible.
            for repeat in range(REPEATS):
                for solver in (('bisection','fast') if repeat%2==0 else ('fast','bisection')):
                    row, c = integrate(xy, m, A, 50, .1, solver=solver,
                                       source=lambda x,t:tensor_exact(x,t,ratio)[1])
                    raw.append(dict(ratio=ratio, N=n, solver=solver, repeat=repeat, **row))
                    runs[solver].append(row['seconds'])
                    final[solver] = c
            baseline = float(np.median(runs['bisection']))
            fast = float(np.median(runs['fast']))
            summaries.append(dict(ratio=ratio, N=n, cells=n*n, nnz=A.nnz,
                csr_MiB=(A.data.nbytes+A.indices.nbytes+A.indptr.nbytes)/2**20,
                radius=meta['radius'], directions=meta['directions'],
                setup_median=float(np.median(setup)), setup_min=min(setup), setup_max=max(setup),
                baseline_median=baseline, baseline_min=min(runs['bisection']), baseline_max=max(runs['bisection']),
                fast_median=fast, fast_min=min(runs['fast']), fast_max=max(runs['fast']),
                speedup=baseline/fast, solution_difference=float(np.max(abs(final['bisection']-final['fast'])))))
            print(f'L ratio={ratio} N={n}: march speedup {baseline/fast:.2f}', flush=True)
    save('L_efficiency_raw', raw)
    save('L_efficiency', summaries)

def M():
    # Repeat the dry-patch problem E with exactly the same step schedule in a pair.
    n=40
    x=(np.arange(n)+.5)/n
    X,Y=np.meshgrid(x,x,indexing='ij')
    c=((abs(X-.3)<.12)&(abs(Y-.5)<.12)).astype(float).ravel()
    L=operator((n,n),(.008*(1+.6*np.sin(2*np.pi*X)),.0008*np.ones_like(X)),(.25,.1))
    m=np.full(n*n,1/(n*n)); A=diags(m)@L
    rows=[]
    for alpha in (.25,.5,.75):
        schedule=None
        for repeat in range(REPEATS):
            for solver in ('bisection','fast'):
                s=Sorption(alpha=alpha); u=s.storage(c); t=0.; start=time.perf_counter()
                fast=PreparedResolvent(m,A,s) if solver=='fast' else None
                local_schedule=[]; its=0; maxres=0.; mass0=m@u; entropy=0.
                while t < .3-1e-13:
                    if schedule is None:
                        H=s.entropy(u); mask=H>0
                        dt=min(.9*np.min(u[mask]**2/(L.diagonal()[mask]*H[mask])),.3-t)
                    else:
                        dt=schedule[len(local_schedule)]
                    v,info=(fast.step(u,dt,np.zeros_like(u)) if fast else
                            solve_step(u,dt,m,A,s,np.zeros_like(u)))
                    g=info['g']
                    entropy=max(entropy,abs(m@(s.entropy(v)-s.entropy(u))+dt*g@(A@g)))
                    its+=info['iterations']; maxres=max(maxres,info['residual'])
                    u=v;t+=dt;local_schedule.append(dt)
                if schedule is None:
                    schedule=local_schedule
                rows.append(dict(alpha=alpha,solver=solver,repeat=repeat,steps=len(local_schedule),
                    seconds=time.perf_counter()-start,iterations=its,residual=maxres,
                    minimum=float(s.concentration(u).min()),mass_defect=float(abs(m@u-mass0)),entropy_defect=float(entropy)))
        print(f'M alpha={alpha}: both solvers completed all repeated runs',flush=True)
    save('M_vacuum_speed',rows)

def N():
    """Fixed spatial operator, common endpoint observations, refined time reference."""
    mesh=cartesian(40,.2); x,y=mesh.xy.T; m=mesh.m
    permeability=2*(.3+np.exp(.7*np.sin(2*np.pi*x)*np.sin(2*np.pi*y)))
    permeability[(x>.4)&(x<.6)&(y<.7)]*=.2
    _,Q,Qb,_,_=darcy(mesh,permeability)
    op=Transport(mesh,.003,Q,Qb,np.where(mesh.bside<2,'open','wall'))
    s=HeterogeneousSorption(.3+1.2*((x>.45)&(x<.65)),np.full(len(m),.5))
    lam=2.*((x>.55)&(x<.75)); A=op.A+diags(m*lam)
    inlet=mesh.bside==0; outlet=mesh.bside==1; flow=Qb[outlet].sum()
    rows=[]; finals={}; histories={}
    for method,ns in [('secant',480),('secant',960),('secant',1920),('secant',3840),('be',480),('be',960),('be',1920)]:
        solver=PreparedResolvent(m,A,s,method); u=np.zeros(len(m)); dt=3/ns
        start=time.perf_counter(); incoming=0.; outgoing=0.; removed=0.; maxres=0.; maxmass=0.; hist=[]
        for j in range(ns):
            t=(j+.5)*dt if method=='secant' else (j+1)*dt
            bc=np.where(inlet,np.sin(np.pi*t/.4)**2 if t<.4 else 0,0)
            v,info=solver.step(u,dt,op.rhs(bc)); g=info['g']; fb=op.boundary_flux(g,bc)
            incoming-=dt*fb[inlet].sum(); outgoing+=dt*fb[outlet].sum(); removed+=dt*(m*lam)@g
            maxmass=max(maxmass,abs(m@v+outgoing+removed-incoming));maxres=max(maxres,info['residual'])
            u=v
            if (j+1)%(ns//480)==0:
                # Identical endpoint times and identical concentration functional.
                c=s.concentration(u)
                endpoint=float((op.ab[outlet]*c[mesh.bcell[outlet]]).sum()/flow)
                hist.append(endpoint)
        c=s.concentration(u); key=method,ns; finals[key]=c; histories[key]=np.array(hist)
        rows.append(dict(method=method,steps=ns,dt=dt,peak_endpoint=max(hist),outgoing=outgoing,
                         input_mass=incoming,removed=removed,stored=float(m@u),
                         mass_defect=maxmass,residual=maxres,minimum=float(c.min()),seconds=time.perf_counter()-start))
        print(f'N {method} ns={ns}: common-grid endpoint peak {max(hist):.8f}',flush=True)
    reference=('secant',3840)
    for row in rows:
        key=row['method'],row['steps']; e=finals[key]-finals[reference]
        row['L2_to_reference']=float(np.sqrt(m@(e*e)))
        row['outlet_Linf_to_reference']=float(np.max(abs(histories[key]-histories[reference])))
    save('N_application_time',rows)
    np.savez_compressed(OUT/'N_application_time.npz',times=np.arange(1,481)*3/480,
                        **{f'{k[0]}_{k[1]}':h for k,h in histories.items()})

if __name__=='__main__':
    # Warm imports and numeric kernels; exclude this short warm-up from samples.
    xy,m,A,_=lattice_operator(16,lambda x:rotating_tensor(x,10),10)
    integrate(xy,m,A,2,.002)
    names=sys.argv[1:] or ['J','K','L','M','N']
    for name in names:
        globals()[name]()
    environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                     platform=platform.platform(),processor=platform.processor(),repeats=REPEATS,
                     threads={k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')},
                     note='Wall-clock seconds; sequential repeats; A CSR bytes exclude W, temporaries and process overhead.')
    (OUT/'revision_environment.json').write_text(json.dumps(environment,indent=2),encoding='utf-8')
