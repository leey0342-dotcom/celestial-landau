"""Energy integral at n = 6 (Example 2 of section 2.2).

ker Q is a plane. With an orthonormal basis k0, k1 and sigma = k0 + w k1 the amplitude is

    A = 1/sqrt(det Q Q^T) * integral dw prod_i |sigma_i(w)|^(Delta_i - 1) M(sigma(w)).

The contour passes the zeros of s_I on the side given by s_I + i0. Every piece of the contour is
integrated with the tanh-sinh rule, which resolves the end points sigma_i = 0."""
import numpy as np
from kinematics import q
from amplitudes import momenta, s_inv


def _tanh_sinh(h=0.035, tmax=4.2):
    t = np.arange(-tmax, tmax + h/2, h)
    a = np.pi/2*np.sinh(t)
    u = 1/(1 + np.exp(-2*a))                       # distance from the left end
    v = 1/(1 + np.exp(2*a))                        # distance from the right end
    return u, v, h*np.pi*np.cosh(t)*u*v


def energy_line(z, eps):
    """Basis k0, k1 with k0 inside the region eps_i sigma_i > 0, and the end points of w. None if it is empty."""
    Q = q(z).T
    K = np.linalg.svd(Q)[2][4:]                     # orthonormal basis of the kernel
    phi = np.angle(eps*(K[0] + 1j*K[1]))
    ends = np.sort(np.concatenate([phi + np.pi/2, phi - np.pi/2]) % (2*np.pi))
    for a, b in zip(ends, np.append(ends[1:], ends[0] + 2*np.pi)):
        m = (a + b)/2
        k0 = np.cos(m)*K[0] + np.sin(m)*K[1]
        if np.all(eps*k0 > 0):
            k1 = -np.sin(m)*K[0] + np.cos(m)*K[1]
            w = -k0/k1; w = w[np.abs(k1) > 1e-14]
            return k0, k1, w[w < 0].max(), w[w > 0].min(), np.sqrt(np.linalg.det(Q @ Q.T))
    return None


def propagator(z, k0, k1, I):
    """s_I = c0 + c1 w + c2 w^2 on the line; returns (c2, c1, c0)."""
    f = lambda w: s_inv(momenta(k0 + w*k1, z), I)
    c0, a, b = f(0.0), f(1.0), f(-1.0)
    return (a + b)/2 - c0, (a - b)/2, c0


def contour(z, line, channels, minus=()):
    """Vertices of a path from w_min to w_max that respects s_I + i0 for all I in channels, and s_I - i0
    for those that are also in minus."""
    k0, k1, lo, hi, _ = line
    ev = []                                         # (position, side), side = +1, -1, or 0 for a complex pair
    for I in channels:
        c = propagator(z, k0, k1, I)
        for r in np.roots(c):
            if lo < r.real < hi:
                if r.imag == 0:
                    ev.append((r.real, np.sign(2*c[0]*r.real + c[1])*(-1 if I in minus else 1)))
                elif 0 < r.imag < 0.3*(hi - lo):
                    ev.append((r.real, 0.0))
    ev.sort()
    x = np.array([lo] + [e[0] for e in ev] + [hi])
    path = [lo + 0j]
    for i, (w, side) in enumerate(ev, 1):
        path.append(w + 0.4j*side*min(x[i] - x[i-1], x[i+1] - x[i]))
    return path + [hi + 0j]


def amplitude6(z, eps, weights, M, channels=(), cut=0.0, minus=()):
    """Celestial amplitude at n = 6 in the channel eps; 0 if the channel is closed.

    Points with an energy below cut are left out. Gluon and graviton amplitudes lose precision there, and
    the weights are chosen such that this region is negligible."""
    z, eps, weights = np.asarray(z, dtype=complex), np.asarray(eps, float), np.asarray(weights)
    line = energy_line(z, eps)
    if line is None:
        return 0.0
    k0, k1, lo, hi, norm = line
    u, v, wt = _tanh_sinh()
    path = contour(z, line, channels, minus); tot = 0
    for j, (a, b) in enumerate(zip(path[:-1], path[1:])):
        sa, sb = k0 + a*k1, k0 + b*k1
        if j == 0:
            sa[np.argmin(np.abs(sa))] = 0           # exact zero at the end of the region
        if j == len(path) - 2:
            sb[np.argmin(np.abs(sb))] = 0
        sigma = np.where((u < 0.5)[:, None], sa + (b - a)*u[:, None]*k1, sb - (b - a)*v[:, None]*k1)
        keep = np.abs(sigma).min(-1) > cut
        sigma = sigma[keep]
        rho = np.exp(((weights - 1)*np.log(eps*sigma)).sum(-1))
        tot += (b - a)*np.sum(wt[keep]*rho*M(sigma, z))
    return tot/norm
