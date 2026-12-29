"""Tree amplitudes as functions of the energies and positions.

All functions take arrays: sigma has shape (..., n), z has shape (n,). The energies may be complex, so
that the energy contour can be deformed. The polarisations depend on the positions only, so the
amplitudes are rational functions of the energies. Propagators are 1/s_I with s_I = -P_I^2 (mostly plus).

    contact       M = 1
    exchange      M = 1/s_I
    phi3          sum of all cubic trees
    gluon         colour-ordered tree from the Berends-Giele recursion
    graviton      Kawai-Lewellen-Tye relations"""
from itertools import combinations, permutations
import numpy as np
from kinematics import q, dot

SQ2 = np.sqrt(2.0)


def momenta(sigma, z):
    return np.asarray(sigma)[..., None]*q(z)


def s_inv(p, I):
    """s_I = -(sum_{i in I} p_i)^2; labels in I start at 1."""
    P = p[..., [i-1 for i in I], :].sum(-2)
    return -dot(P, P)


# ---------------------------------------------------------------- scalars
def contact(sigma, z):
    return np.ones(np.shape(sigma)[:-1])


def exchange(I):
    return lambda sigma, z: 1/s_inv(momenta(sigma, z), I)


def phi3(sigma, z):
    """Sum of all cubic trees, by recursion over sets of particles."""
    p = momenta(sigma, z); n = p.shape[-2]; memo = {}

    def J(I):
        if len(I) == 1:
            return 1.0
        if I not in memo:
            tot = 0
            for k in range(len(I)-1):
                for c in combinations(I[1:], k):
                    A = (I[0],) + c
                    tot = tot + J(A)*J(tuple(i for i in I if i not in A))
            memo[I] = tot if len(I) == n-1 else tot/s_inv(p, I)
        return memo[I]
    return J(tuple(range(1, n)))


# ---------------------------------------------------------------- gluons and gravitons
def _bivector(a1, a2, b1, b2):
    return np.stack([(a1*b1 + a2*b2)/2, (a1*b2 + a2*b1)/2, (a2*b1 - a1*b2)/2j, (a1*b1 - a2*b2)/2], axis=-1)


def polarisation(h, z):
    """Polarisation vector for helicity h = +1 or -1, with e.q(z) = 0 and e_+.e_- = 1.
    It is independent of the energy."""
    z = np.asarray(z, dtype=complex); one, zero = np.ones_like(z), np.zeros_like(z)
    return SQ2*(_bivector(zero, one, one, z.conj()) if h > 0 else _bivector(one, z, zero, one))


def _berends_giele(p, e):
    """Colour-ordered gluon amplitude in the order of the arrays."""
    n = p.shape[-2]
    J = {(i, i): e[..., i, :].astype(complex) for i in range(n-1)}
    P = {(i, i): p[..., i, :] for i in range(n-1)}
    d = lambda a, b: dot(a, b)[..., None]
    for length in range(2, n):
        for i in range(n-length):
            j = i + length - 1
            P[i, j] = P[i, j-1] + p[..., j, :]
            tot = 0
            for k in range(i, j):
                J1, J2, P1, P2 = J[i, k], J[k+1, j], P[i, k], P[k+1, j]
                tot = tot - (d(J1, J2)*(P1 - P2) + 2*d(P2, J1)*J2 - 2*d(P1, J2)*J1)/SQ2
            for k in range(i, j-1):
                for m in range(k+1, j):
                    J1, J2, J3 = J[i, k], J[k+1, m], J[m+1, j]
                    tot = tot - (2*d(J1, J3)*J2 - d(J1, J2)*J3 - d(J2, J3)*J1)/2
            J[i, j] = tot if length == n-1 else tot/(-d(P[i, j], P[i, j]))
    return -dot(J[0, n-2], e[..., n-1, :])


def _polarisations(hel, z, shape):
    e = np.stack([polarisation(h, w) for h, w in zip(hel, z)])
    return np.broadcast_to(e, shape + e.shape)


def gluon(hel, order=None):
    """Colour-ordered tree for the helicities hel (tuple of +1, -1) and the cyclic order (default 1,2,...,n)."""
    n = len(hel); o = [i-1 for i in (order or range(1, n+1))]

    def M(sigma, z):
        p = momenta(sigma, z); e = _polarisations(hel, z, p.shape[:-2])
        return _berends_giele(p[..., o, :], e[..., o, :])
    return M


def graviton(hel):
    """Graviton tree from the momentum-kernel form of the KLT relations."""
    n = len(hel)

    def M(sigma, z):
        p = momenta(sigma, z); e = _polarisations(hel, z, p.shape[:-2])
        A = lambda o: _berends_giele(p[..., o, :], e[..., o, :])
        if n == 3:
            return A([0, 1, 2])**2
        perms = list(permutations(range(1, n-2)))
        left = [A([n-2, n-1] + list(a) + [0]) for a in perms]
        right = [A([0] + list(b) + [n-2, n-1]) for b in perms]
        s = {(i, j): s_inv(p, (i+1, j+1)) for i in range(n) for j in range(n) if i != j}
        tot = 0
        for a, L in zip(perms, left):
            inner = 0
            for b, R in zip(perms, right):
                pos = {leg: k for k, leg in enumerate(b)}; S = 1
                for t in range(len(a)):
                    f = s[a[t], 0]
                    for u in range(t+1, len(a)):
                        if pos[a[t]] > pos[a[u]]:
                            f = f + s[a[t], a[u]]
                    S = S*f
                inner = inner + S*R
            tot = tot + L*inner
        return (-1)**(n-3)*tot
    return M


def residue(tree, hel, sigma, z, zK, A):
    """R_I for an n-point tree at s_I = 0: the sum over helicities of the product of the two on-shell
    amplitudes. tree = gluon or graviton, A = the particles 1,...,|A| on one side, zK = direction of P_I."""
    a = len(A); sigma, z = np.asarray(sigma), np.asarray(z)
    P = np.sum(sigma[:a, None]*q(z[:a]), axis=0); sK = (P[0] + P[3])/2
    tot = 0
    for h in (1, -1):
        L = tree(hel[:a] + (h,))(np.append(sigma[:a], -sK), np.append(z[:a], zK))
        R = tree((-h,) + hel[a:])(np.append(sK, sigma[a:]), np.append(zK, z[a:]))
        tot += L*R
    return -tot if tree is gluon else tot            # sign conventions of gluon() and graviton()


# ---------------------------------------------------------------- leading soft factors
def soft_gluon(s, a, b, hel, sigma, z):
    """Soft gluon s between its colour neighbours a and b."""
    p = momenta(sigma, z); e = polarisation(hel[s-1], z[s-1])
    f = lambda h: dot(p[..., h-1, :], e)/dot(p[..., h-1, :], p[..., s-1, :])
    return (f(b) - f(a))/SQ2


def soft_graviton(s, hard, hel, sigma, z):
    """Soft graviton s emitted from the particles in hard (with the overall sign of graviton())."""
    p = momenta(sigma, z); e = polarisation(hel[s-1], z[s-1])
    return -sum(dot(p[..., h-1, :], e)**2/dot(p[..., h-1, :], p[..., s-1, :]) for h in hard)
