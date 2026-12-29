"""Walls at n = 6 (sections 3.3.1 and 3.3.2).

Particles 1,...,4 lie on the unit circle at the wall, 5 and 6 are off the circle. Particle 4 crosses the
circle. If the channel is closed on one side, check the vanishing integral there and extrapolate
A/|D|^e on the open side. For opposite sides of the circle fit the two branches together to

    f_0 + f_1 D + ... + |D|^e (c + c' D + ...),     f_j common to both sides,

with e of the paper, and the two coefficients c are compared with the prediction."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from itertools import combinations
import numpy as np
from numerics import bracketed_root
from amplitudes import contact, phi3, gluon, graviton, soft_gluon, soft_graviton
from coefficients import exponent, soft_degree, wall_coefficient, wall_data
from kinematics import q
from line_integral import amplitude6, _tanh_sinh

H, M4 = (1, 2, 3, 4), 4
CIRCLE = np.exp(1j*np.array([0.3, 1.7, 3.4, 5.0]))
TRIPLES = [(1,) + c for c in combinations(range(2, 7), 2)]
SAME, OPPOSITE = (0.4 + 0.2j, -0.3 - 0.5j), (0.4 + 0.2j, 1.6 - 0.9j)


def positions(u, off):
    return np.append(CIRCLE*np.array([1, 1, 1, 1 + u]), off)


def fit(off, eps, w, M, channels, e, cut):
    us = np.geomspace(1e-3, 6e-2, 14); us = np.concatenate([-us, us])
    points = [positions(u, off) for u in us]
    D = np.array([wall_data(z, H, M4)[2] for z in points])
    A = np.array([amplitude6(z, eps, w, M, channels, cut) for z in points])
    if np.count_nonzero(D > 0) != 14 or np.count_nonzero(D < 0) != 14:
        raise ValueError('expected 14 samples on each side of the wall')

    # Sum_s eps_m eps_s gamma_s omega_s = -D omega_m. Equal signs forbid
    # one branch, so there is no common analytic background to fit.
    gam = wall_data(positions(0.0, off), H, M4)[1]
    signs = [np.sign(eps[M4-1]*eps[s-1]*gam[s]) for s in (5, 6)]
    if signs[0] == signs[1] != 0:
        closed = signs[0]*D > 0
        if np.any(A[closed] != 0):
            raise ValueError(f'nonzero integral on the closed side: max |A| = {np.max(abs(A[closed]))}')
        r = np.abs(D[~closed])
        c = np.polynomial.polynomial.polyfit(r/r.max(), A[~closed]/r**e, 5)[0]
        return (0.0, c) if signs[0] > 0 else (c, 0.0)

    x = D/np.abs(D).max(); side = [(x > 0), (x < 0)]
    cols = [x**j for j in range(7)] + [s*np.abs(x)**(e + j) for s in side for j in range(5)]
    sol = np.linalg.lstsq(np.array(cols).T.astype(complex), A.astype(complex), rcond=None)[0]
    return sol[7]/np.abs(D).max()**e, sol[12]/np.abs(D).max()**e


def double_soft_integral(off, eps, w, M, d, side):
    """The integral over the rescaled soft energies for a soft factor that is not a monomial. Both
    particles must lie on the same side, so that the region is a finite interval on one side of the wall.
    The soft factor times M_H is the limit lam -> 0 of lam^(-d) M at soft energies lam*tau and D_H = +-lam."""
    u, gam, _ = wall_data(positions(0.0, off), H, M4)
    c = [eps[s-1]*gam[s] for s in (5, 6)]; rhs = -side*eps[3]
    if rhs*c[0] < 0:
        return 0.0
    x, y, wt = _tanh_sinh(); keep = np.minimum(x, y) > 1e-6; x, y, wt = x[keep], y[keep], wt[keep]
    tau = np.stack([rhs/c[0]*x, rhs/c[1]*y], axis=-1)

    def scaled(lam):
        D = lambda v: wall_data(positions(v, off), H, M4)[2]
        z = positions(bracketed_root(lambda v: D(v) - side*lam, -0.05, 0.05, xtol=1e-16), off); Q = q(z).T
        s = np.zeros((len(x), 6)); s[:, 3] = eps[3]; s[:, 4:] = lam*tau*eps[4:]
        s[:, :3] = -np.linalg.lstsq(Q[:, :3], Q[:, 3:] @ s[:, 3:].T, rcond=None)[0].T
        return M(s, z)*lam**(-d)
    val = 2*scaled(1e-4) - scaled(2e-4)
    F = np.prod([abs(u[h])**(w[h-1] - 1) for h in H])
    return F*np.sum(wt*tau[:, 0]**(w[4] - 1)*tau[:, 1]**(w[5] - 1)*val)*abs(rhs/c[1])/abs(c[0])


def run(name, theory, M, M_hard, soft, off, w, channels, comp=4, *, alternate_klt=None):
    eps = np.array([1, -1, 1, -1, -1, -1.0]); z = positions(0.0, off)
    d = soft_degree(theory, 2); w = np.array(w); w[comp-1] = 0
    w[comp-1] = {'contact': 4, 'phi3': 10, 'gluon': 6, 'graviton': 2}[theory] - w.sum()   # weight condition of section 2.1
    e = exponent(1, w[4:], d)
    cut = {'contact': 0.0, 'graviton': 1e-8}.get(theory, 1e-10)
    c = fit(off, eps, w, M, channels, e, cut)
    u = wall_data(z, H, M4)[0]; sh = eps[3]*np.array([u[h] for h in H]); hard = M_hard(sh, z[:4])
    pred = []
    for side in (1, -1):
        if soft is None:
            pred.append(double_soft_integral(off, eps, w, M, d, side))
        else:
            S = soft(np.append(sh, eps[4:]), z)
            pred.append(wall_coefficient(z, eps, H, M4, w, hard, S, {5: d/2, 6: d/2}, side))
    tol = 5e-3*max(map(abs, pred))
    ok = True
    print(f'{name}: exponent {e:.2f}')
    for s, a, b in zip('+-', c, pred):
        ok &= abs(a - b) < tol
        print(f'   side {s}: integral {a:.6g}   prediction {b:.6g}')
    if theory == 'graviton':
        # Compare all four fits both with the prediction and with one another.
        fits = [c]
        for tree, cutoff in [(M, 1e-9), (alternate_klt, cut), (alternate_klt, 1e-9)]:
            fits.append(fit(off, eps, w, tree, channels, e, cutoff))
        err = np.max(np.abs(np.asarray(fits) - pred))
        spread = max(np.max(np.abs(np.subtract(a, b))) for a, b in combinations(fits, 2))
        ok &= err < tol and spread < tol
        print(f'   KLT 123456, 561234 at cuts {cut:.0e}, 1e-09: max error {err:.3g}, spread {spread:.3g}')
    return ok


def main():
    ok = True
    ok &= run('scalar contact, 5 and 6 on the same side', 'contact', contact, contact, contact, SAME, [1.7, 1.9, 1.7, 0, .25, .35], ())
    ok &= run('scalar contact, 5 and 6 on opposite sides', 'contact', contact, contact, contact, OPPOSITE, [0, 1.9, 1.7, 1.7, .25, .35], (), 1)
    h = (-1, 1, -1, 1); pl = (1, 5, 2, 3, 6, 4); w = [2.7, 2.9, 2.7, 0, 2.15, 2.25]
    G = lambda s5, s6: (lambda s, z: soft_gluon(5, 1, 2, h + (s5, s6), s, z)*soft_gluon(6, 3, 4, h + (s5, s6), s, z))
    tri = [(1, 5, 2), (5, 2, 3), (2, 3, 6)]
    ok &= run('MHV gluons', 'gluon', gluon(h + (1, 1), pl), gluon(h), G(1, 1), SAME, w, tri)
    ok &= run('NMHV gluons', 'gluon', gluon(h + (-1, 1), pl), gluon(h), G(-1, 1), SAME, w, tri)
    ok &= run('NMHV gluons, 5 and 6 on opposite sides', 'gluon', gluon(h + (-1, 1), pl), gluon(h), G(-1, 1), OPPOSITE, [0, 2.9, 2.7, 2.7, 2.15, 2.25], tri, 1)
    ok &= run('NMHV gluons, 5 and 6 adjacent', 'gluon', gluon(h + (-1, 1)), gluon(h), None, SAME, w, [(1, 2, 3), (2, 3, 4), (3, 4, 5)])
    g = lambda s, z: soft_graviton(5, H, h + (-1, 1), s, z)*soft_graviton(6, H, h + (-1, 1), s, z)
    # Relabel helicities, energies and positions together inside the KLT sum.
    hel = h + (-1, 1)
    p = np.array([5, 6, 1, 2, 3, 4]) - 1
    alt = graviton(tuple(hel[i] for i in p))
    ok &= run('NMHV gravitons', 'graviton', graviton(hel), graviton(h), g, SAME, w, TRIPLES,
              alternate_klt=lambda s, z: alt(s[..., p], z[p]))
    ok &= run('phi^3', 'phi3', phi3, phi3, None, SAME, [2.7, 2.9, 2.7, 0, 2.7, 2.6], TRIPLES)
    return ok


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
