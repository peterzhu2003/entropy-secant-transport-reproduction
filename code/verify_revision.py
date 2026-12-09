"""Checks for the accelerated implementation against independent identities."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from scipy.sparse import diags
from core import Sorption, PreparedResolvent, solve_step
from tensor_extension import (HeterogeneousSorption, PositiveTensorSplit,
                              lattice_operator, dirichlet_operator,
                              rotating_tensor, periodic_advection)

rng = np.random.default_rng(819)
xy, m, AD, _ = lattice_operator(16, lambda x: rotating_tensor(x, 100), 100)
A = AD + periodic_advection(16) + diags(.2*m)
largest_difference = 0.
for alpha in (.25, .5, .75):
    s = Sorption(alpha=alpha)
    for method in ('secant', 'be'):
        for dry in (False, True):
            c = rng.uniform(.2, 1., len(m))
            if dry:
                c[xy[:, 0] < .5] = 0.
                c[::17] = 1e-65
            u = s.storage(c)
            rhs = .1*m
            dt = 1.5 / np.max(A.diagonal()/m)
            ref, _ = solve_step(u, dt, m, A, s, rhs, method)
            v, info = PreparedResolvent(m, A, s, method).step(u, dt, rhs)
            difference = float(np.max(np.abs(ref-v)))
            largest_difference = max(largest_difference, difference)
            assert difference < 2e-11
            assert v.min() >= 0 and info['residual'] < 3e-12
            g = info['g']
            assert abs(m@(v-u) + dt*(.2*m)@g - dt*rhs.sum()) < 4e-12
            chain = m@(s.entropy(v)-s.entropy(u)) + dt*g@(A@g-rhs)
            assert abs(chain) < 5e-12 if method == 'secant' else chain < 5e-12

tensor = lambda x: np.tile([[.04, .015], [.015, .02]], (len(x), 1, 1))
xy, m, A, bc, bp, bw, _ = dirichlet_operator(16, tensor, 10)
s = HeterogeneousSorption(.5+xy[:,0], np.where(xy[:,1] < .5, .25, .75))
u = s.storage(np.full(len(m), .4))
rhs = np.bincount(bc, weights=.4*bw, minlength=len(m))
v, info = PreparedResolvent(m, A, s).step(u, .001, rhs)
assert np.max(abs(v-u)) < 1e-11

for ratio in (1, 10, 100):
    split = PositiveTensorSplit(ratio)
    angles = np.linspace(0, np.pi, 181)
    co, si = np.cos(angles), np.sin(angles)
    D = np.empty((len(angles), 2, 2))
    D[:,0,0] = co*co + si*si/ratio
    D[:,1,1] = si*si + co*co/ratio
    D[:,0,1] = D[:,1,0] = (1-1/ratio)*co*si
    weights = split.weights(D)
    reconstructed = np.einsum('nk,ka,kb->nab', weights, split.v, split.v)
    assert weights.min() > 0 and np.max(abs(D-reconstructed)) < 5e-13

try:
    PositiveTensorSplit(1000)  # default margin .002 is too large for this ratio
except ValueError:
    pass
else:
    raise AssertionError('unsupported default cone margin was silently accepted')
try:
    PreparedResolvent(m, A, s).step(np.zeros(len(m)), .1, -m)
except ValueError:
    pass
else:
    raise AssertionError('negative dry-cell extraction was silently accepted')
print(f'PASS: accelerated/bisection agreement {largest_difference:.3e}; '
      'vacuum, heterogeneous boundaries, mass/entropy, BE inequality, '
      '181 tensor angles and rejection checks.')
