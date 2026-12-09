"""Publication-size figures from saved numerical arrays; no recomputation."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
OUT=Path(__file__).resolve().parent/'results'

def render(only_tensor=False):
    from publication_figures import tensor, heterogeneous
    tensor()
    if only_tensor:
        return
    heterogeneous()
    # The final manuscript uses G/H; older optional I datasets may be absent.
    if not (OUT/'I_40_secant_reactive.npz').exists():
        return
    scenarios=[(24,'secant','passive'),(24,'secant','reactive'),(24,'be','reactive'),(40,'secant','passive'),(40,'secant','reactive')]
    data={s:np.load(OUT/('I_%s_%s_%s.npz'%s)) for s in scenarios}
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.8));ax=axs[0,0]
    for (n,method,case),d in data.items():
        h=d['history'];ax.plot(h[:,0],h[:,6],label=f'{n}, '+('AVF' if method=='secant' else 'BE')+', '+case)
    ax.set(xlabel='time',ylabel='outlet concentration');ax.legend(fontsize=8)
    d=data[40,'secant','reactive'];h=d['history'];ax=axs[0,1]
    for col,label in [(2,'input'),(1,'stored'),(3,'outgoing'),(4,'removed')]:ax.plot(h[:,0],h[:,col],label=label)
    ax.legend();ax.set(xlabel='time',ylabel='mass',title='Reactive budget, N=40')
    for ax,values,title in [(axs[1,0],d['permeability'],'Permeability'),(axs[1,1],d['snapshots'][-1],'Reactive concentration, t=3')]:
        z=np.linspace(0,1,41);edges=z+.2*np.sin(2*np.pi*z)/(2*np.pi)
        im=ax.pcolormesh(edges,edges,values.reshape(40,40).T,shading='flat',cmap='viridis');ax.set_aspect('equal');ax.set(xlabel='x',ylabel='y',title=title);fig.colorbar(im,ax=ax,fraction=.045)
    fig.tight_layout();fig.savefig(OUT/'I_remediation.png',dpi=240);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(7.2,4.8));cm=max(data[40,'secant',case]['snapshots'].max() for case in ['passive','reactive'])
    for aa,case in zip(axs,['passive','reactive']):
        d=data[40,'secant',case]
        for ax,t,c in zip(aa,d['snapshot_times'],d['snapshots']):
            im=ax.pcolormesh(edges,edges,c.reshape(40,40).T,vmin=0,vmax=cm,shading='flat',cmap='viridis');ax.set_aspect('equal');ax.set_title(case.capitalize()+f', t={t:.2f}',fontsize=10);fig.colorbar(im,ax=ax,fraction=.045)
    fig.tight_layout();fig.savefig(OUT/'I_snapshots.png',dpi=240);plt.close(fig)

if __name__=='__main__':render()
