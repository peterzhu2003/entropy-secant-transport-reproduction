"""Native Origin diagram of the exact Case 1/2 constitutive model."""
from pathlib import Path
import csv
import shutil
import numpy as np
import originpro as op

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'code'/'results'
op.set_show(True)
g = op.new_graph(lname='Physical model', template='LINE')
layers = [g[0], g.add_layer(), g.add_layer()]
colors = ['#166A85', '#C76B3A', '#6675A5']
font = int(op.lt_float('font(Times New Roman)'))

def layout(layer, box, xlabel, ylabel, title):
    for key, value in zip(['left', 'top', 'width', 'height'], box):
        layer.set_float(key, value)
    layer.axis('x').title = xlabel
    layer.axis('y').title = ylabel
    for a in ['x', 'y']:
        layer.lt_exec(f'layer.{a}.label.font=font(Times New Roman);')
        layer.set_int(f'{a}.label.pt', 30)
        layer.set_int(f'{a}.label.bold', 0)
    for name in ['XB', 'YL']:
        label = layer.label(name)
        label.set_int('font', font)
        label.set_int('fsize', 30)
    layer.lt_exec(f'label -n modeltitle {title};')
    label = layer.label('modeltitle')
    label.set_int('font', font)
    label.set_int('fsize', 19)
    label.set_float('x', (layer.get_float('x.from') + layer.get_float('x.to'))/2)
    label.set_float('y', layer.get_float('y.to') +
                    .14*(layer.get_float('y.to') - layer.get_float('y.from')))

def curve(layer, name, x, y, color, dashed=False):
    ws = op.new_sheet(lname=name)
    ws.from_list(0, x.tolist(), lname='x', axis='X')
    ws.from_list(1, y.tolist(), lname=name, axis='Y')
    p = layer.add_plot(ws, 1, 0, type=200)
    p.color = color
    p.set_float('line.width', 3)
    if dashed:
        p.set_cmd('-d 1')
    return p

def legend(layer, text, x, y):
    lb = layer.label('Legend')
    if lb is None:
        layer.lt_exec('legend;')
        lb = layer.label('Legend')
    lb.text = text
    lb.set_int('font', font)
    lb.set_int('fsize', 25)
    lb.set_int('showframe', 0)
    lb.set_float('x', x)
    lb.set_float('y', y)

# At (x,y)=(1/2,1/2), theta=pi/6 and d=0.016.
# Normalize distances by sqrt(d); plot z^T(D/d)^(-1)z=1.
theta = np.pi/6
t = np.linspace(0, 2*np.pi, 361)
ax = layers[0]
for j, ratio in enumerate([10, 100]):
    x = np.cos(theta)*np.cos(t) - np.sin(theta)*np.sin(t)/np.sqrt(ratio)
    y = np.sin(theta)*np.cos(t) + np.cos(theta)*np.sin(t)/np.sqrt(ratio)
    curve(ax, f'chi={ratio}', x, y, colors[j], dashed=bool(j))
ax.set_xlim(-1.05, 1.05, .5)
# Equal physical axis units for the Origin page (772 x 548 pt).
yrange = 1.05*(36/34)*(548/772)
ax.set_ylim(-yrange, yrange, .5)
layout(ax, [13, 12, 34, 36], 'Normalized displacement X', 'Normalized displacement Y',
       '(a) Local diffusion ellipses')
legend(ax, r'\l(1) \g(c)=10'+'\n'+r'\l(2) \g(c)=100', -.55, .60)

ax = layers[1]
c = np.linspace(0, 1, 401)
for j, (K, alpha) in enumerate([(.4, .25), (1.6, .5), (.4, .75)]):
    curve(ax, f'Zone {j+1}: K={K}, alpha={alpha}', c, c+K*c**alpha,
          colors[j], dashed=j==1)
ax.set_xlim(0, 1, .25)
ax.set_ylim(0, 2.8, 1)
layout(ax, [63, 12, 32, 36], 'Concentration c', 'Storage b(c)', '(b) Freundlich storage')
legend(ax, r'\l(1) x = 0.2'+'\n'+r'\l(2) x = 0.5'+'\n'+r'\l(3) x = 0.9', .24, 2.25)

ax = layers[2]
# Duplicate jump coordinates to represent discontinuities as vertical segments.
breaks = np.array([0, 1/3, .4, .6, 2/3, .8, 1.])
x, evaluation = [], []
for left, right in zip(breaks[:-1], breaks[1:]):
    x.extend([left, right])
    evaluation.extend([(left+right)/2]*2)
x = np.array(x); evaluation = np.array(evaluation)
parameters = [.4+1.2*((evaluation>.4)&(evaluation<.6)),
              np.where(evaluation<1/3, .25, np.where(evaluation<2/3, .5, .75)),
              .15+1.5*((evaluation>.6)&(evaluation<.8))]
for j, (name, values) in enumerate(zip(['K', 'alpha', 'lambda'], parameters)):
    curve(ax, name, x, values, colors[j], dashed=j==1)
ax.set_xlim(0, 1, .2)
ax.set_ylim(0, 1.85, .5)
layout(ax, [13, 71, 82, 20], 'Position x', 'Coefficient value',
       '(c) Heterogeneous medium (Case 2)')
legend(ax, r'\l(1) K'+'\n'+r'\l(2) \g(a)'+'\n'+r'\l(3) \g(l)', .91, 1.40)
with (OUT/'Physical_model_parameters.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['x','K','alpha','lambda'])
    w.writerows(zip(x,*parameters))
for ext in ['pdf','png']:
    path = OUT/f'Physical_model_origin.{ext}'
    print(g.save_fig(str(path), width=2600 if ext=='png' else 0), flush=True)
    if not path.exists():
        raise RuntimeError(f'Missing Origin export: {path}')
    shutil.copy2(path, ROOT/'manuscript'/path.name)
op.save(str(OUT/'Physical_model.opju'))
print('Saved Physical_model.opju', flush=True)
op.exit()
