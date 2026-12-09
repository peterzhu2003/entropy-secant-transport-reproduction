"""Use installed Origin to author editable temporal-convergence/work-precision graphs."""
from pathlib import Path
import csv
import shutil
import originpro as op

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'code' / 'results'
rows = list(csv.DictReader((OUT / 'K_work_precision.csv').open()))
op.set_show(True)
# A fresh automation instance: do not attach to or replace an existing user project.
graphs = []
for name, column, xlabel in [('K_time_origin', 'dt', 'Time step, dt'),
                              ('K_work_origin', 'median_seconds', 'Marching time (s)')]:
    graph = op.new_graph(lname=name, template='LINESYMB')
    layer = graph[0]
    for method, label, color, symbol in [('secant', 'AVF', '#24649B', 2),
                                          ('be', 'Backward Euler', '#CE7434', 1)]:
        rr = [r for r in rows if r['method'] == method]
        rr.sort(key=lambda r: float(r[column]))
        sheet = op.new_sheet(lname=f'{name}_{method}')
        sheet.from_list(0, [float(r[column]) for r in rr], lname=xlabel, axis='X')
        sheet.from_list(1, [float(r['L2']) for r in rr], lname=label, axis='Y')
        for j, key in enumerate(['steps', 'dt', 'median_seconds', 'min_seconds', 'max_seconds'], 2):
            sheet.from_list(j, [float(r[key]) for r in rr], lname=key)
        plot = layer.add_plot(sheet, coly=1, colx=0, type=202)
        plot.color = color
        plot.symbol_kind = symbol
        plot.symbol_size = 6
        plot.set_float('line.width', 2)
        if method == 'be':
            plot.set_int('line.style', 1)
    layer.axis('x').scale = 'log10'
    layer.axis('y').scale = 'log10'
    layer.rescale()
    if column == 'median_seconds':
        layer.set_xlim(.01, 1)
    layer.axis('x').title = xlabel
    layer.axis('y').title = r'L\+(2) error'
    layer.set_int('x.opposite', 1)
    layer.set_int('y.opposite', 1)
    layer.set_int('x.showgrids', 0)
    layer.set_int('y.showgrids', 0)
    layer.set_float('left', 19)
    layer.set_float('top', 9)
    layer.set_float('width', 74)
    layer.set_float('height', 71)
    for axis in ('x', 'y'):
        layer.lt_exec(f'layer.{axis}.label.font=font(Times New Roman);')
        layer.set_int(f'{axis}.label.pt', 28)
    legend = layer.label('Legend')
    legend.text = '\\l(1) AVF\n\\l(2) Backward Euler'
    legend.set_int('fsize', 26)
    legend.set_int('font', int(op.lt_float('font(Times New Roman)')))
    legend.set_int('showframe', 0)
    # Put the legend inside the unused upper-left part of the log-error range.
    legend.set_float('x', .0015 if column == 'dt' else .35)
    legend.set_float('y', .0005)
    for key in ('XB', 'YL'):
        label = layer.label(key)
        if label:
            label.set_int('fsize', 32)
            label.set_int('font', int(op.lt_float('font(Times New Roman)')))
    graphs.append(graph)
    for ext in ('pdf', 'png'):
        target = OUT / f'{name}.{ext}'
        result = graph.save_fig(str(target), width=1800 if ext == 'png' else 0)
        print('Exported', result, flush=True)
        if not target.exists():
            raise RuntimeError(f'Origin did not export {target}')
        shutil.copy2(target, ROOT / 'manuscript' / target.name)
project = OUT / 'Publication_temporal.opju'
op.save(str(project))
print('Saved editable Origin project:', project, flush=True)
