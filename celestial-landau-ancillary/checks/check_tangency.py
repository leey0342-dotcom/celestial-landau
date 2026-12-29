"""Tangency of the circles (123) and (456) at n = 6 (sections 3.3.2, 4.1 and 4.2).

1. The energy integral on both sides of the tangency is fitted to f + |D|^(-1/2) (c + c' D + ...), and
   c is compared with the coefficient of section 3.3.2.
2. The cut, i.e. half the difference of the integrals with s_123 + i0 and s_123 - i0, is compared with the
   sum over the two common points of the circles (section 4.2)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from itertools import combinations
import numpy as np
from amplitudes import exchange, gluon, graviton, residue
from coefficients import tangency_coefficient
from kinematics import q
from line_integral import amplitude6
from networks import D_tangency, move_onto, pinch

A, B = (1, 2, 3), (4, 5, 6)
ANGLES = np.exp(1j*np.array([2.0, 3.9, 5.2])), np.exp(1j*np.array([1.3, 2.6, 4.4]))
R = 0.85
ALL = [(1,) + c for c in combinations(range(2, 7), 2)]


def positions(gap):
    """Unit circle and a circle of radius R whose centre is at distance 1 + R + gap."""
    return np.append(ANGLES[0], 1 + R + gap + R*ANGLES[1])


def run(name, M, res, weights, channels, cut):
    z0 = positions(0.0); p = pinch(z0, (A, B)); w = np.array(weights)
    sigma = np.array([p['sigma'][i] for i in range(1, 7)]); eps = np.sign(sigma)
    gaps = np.geomspace(1e-3, 5e-2, 12); gaps = np.concatenate([-gaps, gaps])
    D = np.array([D_tangency(positions(g), A, B) for g in gaps])
    I = np.array([amplitude6(positions(g), eps, w, M, channels, cut) for g in gaps])
    x = D/np.abs(D).max(); side = [(x > 0), (x < 0)]
    cols = [x**j for j in range(7)] + [s*np.abs(x)**(j - 0.5) for s in side for j in range(7)]
    sol = np.linalg.lstsq(np.array(cols).T.astype(complex), I.astype(complex), rcond=None)[0]
    c = sol[[7, 14]]*np.abs(D).max()**0.5
    pred = [tangency_coefficient(sigma, w, res(sigma, z0, p['touch'][0]), s) for s in (1, -1)]
    ok = p['present'] and abs(p['touch'][0] - 1) < 1e-12
    print(f'{name}: channel {eps.astype(int)}')
    for s, a, b in zip(('crossing', 'disjoint'), c, pred):
        ok &= abs(a - b) < 1e-3*abs(b)
        print(f'   {s:8s}: integral {a:.7g}   prediction {b:.7g}')
    z = positions(-0.15)                                                       # crossing circles
    cutI = (amplitude6(z, eps, w, M, channels, cut) - amplitude6(z, eps, w, M, channels, cut, minus=(A,)))/2
    a = 1 + R - 0.15; x0 = (1 + a*a - R*R)/(2*a); tot = 0
    eta = np.sign(np.sum(sigma[:3, None]*q(z0[:3]), axis=0)[0])
    for zc in (x0 + 1j*np.sqrt(1 - x0**2), x0 - 1j*np.sqrt(1 - x0**2)):       # common points
        s = np.append(np.linalg.lstsq(q(z[:3]).T, eta*q(zc), rcond=None)[0], np.linalg.lstsq(q(z[3:]).T, -eta*q(zc), rcond=None)[0])
        # Both intersections must be allowed for this example, see (4.13).
        if not (np.all(eps*s > 0) and np.linalg.norm(s @ q(z)) < 1e-11):
            raise ValueError('Unexpected channel or momentum residual at a cut root')
        tot += res(s, z, zc)*np.prod(np.abs(s)**(w - 1))
    glued = -0.5j*np.pi/np.sqrt(D_tangency(z, A, B))*tot
    ok &= abs(cutI - glued) < 1e-5*abs(glued)
    print(f'   cut     : integral {cutI:.7g}   sum over the two common points {glued:.7g}')
    return ok


def check_geometry():
    """Exercise the exact grid root and the parallel lines in Appendix B."""
    w = move_onto([0, 1, 2, 3-1j, 5], ((1, 2, 3, 4),), 4, 2j, samples=3)
    grid = w is not None and abs(w[3] - 3) < 1e-13
    z = np.array([-1, 0, 1, -1+1j, 1j, 1+1j])
    p = pinch(z, (A, B))
    s = np.array([p['sigma'][i] for i in range(1, 7)])
    parallel = (np.isinf(p['touch'][0]) and p['present']
                and np.allclose(s/s[0], [1,-2,1,-1,2,-1], rtol=0, atol=1e-12)
                and np.linalg.norm(s @ q(z)) < 1e-12)
    print(f'grid root: {grid}, contact at infinity: {parallel}')
    z = np.array([-2-4j,-4-4j,-6-4j,-2-6j,-4-6j,-6-6j])
    translated = np.isinf(pinch(z, (A, B))['touch'][0])
    # A middle line whose common root lies close to a coordinate axis.
    # Rotate the whole chain to exercise both charts of the pencil.
    z = .171j + np.r_[-1+1j, 2j, 1+1j, 1-1j, 2-2j, 3-1j, -1, 1]
    for factor in (1., 1j):
        p = pinch(factor*z, (A, (7,8), B))
        s = np.array([p['sigma'][i] for i in range(1,9)])
        if (np.linalg.norm(s @ q(factor*z)) > 1e-11 or
                not np.allclose(p['touch'], factor*np.array([.171j,2+.171j]), atol=1e-11, rtol=0)):
            raise ValueError('Failure in the middle-circle coordinates')
    # Invert about the first contact. The second must stay finite.
    w = 1 + .5j + .4/(z - .171j)
    a, b = pinch(w, (A, (7,8), B))['touch']
    if not np.isinf(a) or not abs(b - (1.2 + .5j)) < 1e-11:
        raise ValueError('Failure after mapping a chain contact to infinity')
    return grid and parallel and translated


def main():
    ok = check_geometry()
    ok &= run('scalar exchange', exchange(A), lambda s, z, zK: 1.0, [1.3, .7, .9, 1.1, .8, 1.2], (A,), 0.0)
    h = (-1, 1, -1, 1, 1, -1)
    ok &= run('NMHV gluons', gluon(h), lambda s, z, zK: residue(gluon, h, s, z, zK, A), WG, [(1, 2, 3), (2, 3, 4), (3, 4, 5)], 1e-10)
    ok &= run('NMHV gravitons', graviton(h), lambda s, z, zK: residue(graviton, h, s, z, zK, A), WH, ALL, 1e-9)
    return ok


WG = [2.3, 2.4, -2.2, 2.2, -1.0, 2.3]
WH = [2.3, 2.4, -4.2, 2.2, -3.0, 2.3]
if __name__ == '__main__':
    sys.exit(0 if main() else 1)
