"""Landau networks: defining functions, pinch points and channels (sections 3.1 and 3.3.3).

A network is given by the labels of the particles on each circle:
    ((1,2,3,4),)              wall       D_{1234} = 0
    ((1,2,3),(4,5,6))         tangency   D_{123|456} = 0
    ((1,2,3),(4,5),(6,7,8))   chain      D_{123|45|678} = 0
All other particles belong to S and have zero energy at the pinch. Labels start at 1.

Run  python networks.py  for an example."""
from itertools import combinations
import numpy as np
from numerics import bracketed_root
from kinematics import q, dot, det4, circle, null_vector


def D_wall(z, H):
    """Eq. (2.11): D_{ijkl} = det(q_i, q_j, q_k, q_l)."""
    return det4(*[q(z[i-1]) for i in H])


def D_tangency(z, A, B):
    """Eq. (3.17): positive if the circles cross, negative if they are disjoint."""
    XA, XB = circle(*[z[i-1] for i in A]), circle(*[z[i-1] for i in B])
    return dot(XA, XA)*dot(XB, XB) - dot(XA, XB)**2


def _middle_forms(z, A, ij, B):
    """The circles through z_i, z_j are t1 X1 + t2 X2. Returns X1, X2 and the coefficients (a,b,c) of
    the two forms (X_M.X)^2 - X_M^2 X^2 = a t1^2 + b t1 t2 + c t2^2 for X = X_A, X_B."""
    zi, zj = z[ij[0]-1], z[ij[1]-1]
    # Half the two derivatives of q_i form an orthonormal spacelike pair.
    # Subtract multiples of q_i to make both orthogonal to q_j as well.
    if zi == zj:
        raise ValueError('The two middle marks must be distinct')
    delta = (zi - zj)/abs(zi - zj)**2
    X1 = np.array([zi.real, 1., 0., -zi.real]) - delta.real*q(zi)
    X2 = np.array([zi.imag, 0., 1., -zi.imag]) - delta.imag*q(zi)
    forms = []
    for T in (A, B):
        X = circle(*[z[i-1] for i in T])
        f = lambda U, W: dot(U, X)*dot(W, X) - dot(U, W)*dot(X, X)
        forms.append((f(X1, X1), 2*f(X1, X2), f(X2, X2)))
    return X1, X2, forms


def D_chain(z, A, ij, B):
    """Resultant of the two conditions that the circle through z_i, z_j touches the circles of A and B."""
    (a1, b1, c1), (a2, b2, c2) = _middle_forms(z, A, ij, B)[2]
    return (a1*c2 - a2*c1)**2 - (a1*b2 - a2*b1)*(b1*c2 - b2*c1)


def D(z, network):
    """Defining function of a wall, a tangency or a chain."""
    if len(network) == 1:
        return D_wall(z, network[0])
    return {2: D_tangency, 3: D_chain}[len(network)](z, *network)


def all_networks(n, vmax=3):
    """Wall, tangency and chain candidates for n particles, up to three circles."""
    P = range(1, n+1)
    out = [(H,) for H in combinations(P, 4)]
    if vmax >= 2:
        out += [(A, B) for A in combinations(P, 3) for B in combinations(P, 3) if A < B and not set(A) & set(B)]
    if vmax >= 3:
        for A, B in [x for x in out if len(x) == 2]:
            rest = [p for p in P if p not in A + B]
            out += [(A, ij, B) for ij in combinations(rest, 2)]
    return out


def move_onto(z, network, i, step, tmax=1.0, samples=400):
    """Return the first detected interior grid zero or bracketed crossing.

    Sample z_i + t*step on [0,tmax]. An even-order contact between grid
    points or two crossings in one interval can be missed. None means no
    root was detected at this resolution. Only use regular solutions.
    """
    if samples < 2 or tmax <= 0:
        raise ValueError('Use at least two samples and a positive tmax')

    def shifted(t):
        w = np.array(z, dtype=complex)
        w[i-1] += t*step
        return w

    def f(t):
        return D(shifted(t), network)

    a, fa = 0., f(0.)
    for b in np.linspace(0, tmax, samples)[1:]:
        fb = f(b)
        if not (np.isfinite(fa) and np.isfinite(fb)):
            raise ValueError('Non-finite defining function')
        if fb == 0 and b < tmax:
            return shifted(b)
        if fa < 0 < fb or fb < 0 < fa:
            root = bracketed_root(f, a, b, xtol=1e-15, rtol=1e-14)
            if 0 < root < tmax:
                return shifted(root)
        a, fa = b, fb
    return None


def _touch(k):
    """Stereographic coordinate of a future unit-time null ray, including infinity."""
    transverse = k[1] + 1j*k[2]
    if k[3] >= 0:
        return transverse/(1 + k[3])
    # Near the south pole 1+k[3] loses precision. Use the reciprocal chart.
    # Round directions within 1e-11 rad of the south pole to the point at infinity.
    if abs(transverse) < 1e-11:
        return np.inf
    return (1 - k[3])/transverse.conjugate()


def pinch(z, network):
    """Solution of the Landau equations for a regular wall, tangency or chain at D = 0.

    Returns a dictionary with
      sigma   energies of the particles on the circles (up to a common factor),
      signs   their signs, fixed up to a common sign,
      beta    Schwinger parameters of the on-shell lines, up to a common positive factor,
      present kinematically allowed by the multiplier signs (legacy key).
              A singularity also requires a surviving coefficient after summing
              residues, helicities and soft assignments. No amplitude is used here.
      touch   the touching points, with np.inf within 1e-11 rad of the south pole."""
    V = len(network)
    if V not in (1, 2, 3):
        raise ValueError('Only walls, tangencies and chains are supported')
    if V == 1:
        u = null_vector(np.array([q(z[i-1]) for i in network[0]]).T)
        return dict(sigma=dict(zip(network[0], u)), signs={i: int(s) for i, s in zip(network[0], np.sign(u))},
                    beta=[], present=True, touch=[])
    hat = lambda X: X/np.sqrt(dot(X, X))
    X = [hat(circle(*[z[i-1] for i in network[0]]))]
    if V == 3:
        X1, X2, ((a1, b1, c1), (a2, b2, c2)) = _middle_forms(z, *network)
        # At a simple common root u is proportional to (t1^2,t1*t2,t2^2).
        # Use the larger adjacent pair so neither projective axis is excluded.
        u = np.cross([a1,b1,c1], [a2,b2,c2])
        if not np.any(u):
            raise ValueError('Non-unique middle circle')
        t1, t2 = u[:2] if abs(u[0]) >= abs(u[2]) else u[1:]
        X.append(hat(t1*X1 + t2*X2))
    X.append(hat(circle(*[z[i-1] for i in network[-1]])))
    for v in range(1, V):                                               # orient: X_v.X_{v+1} = +1
        if dot(X[v-1], X[v]) < 0:
            X[v] = -X[v]
    lines = [X[v+1] - X[v] for v in range(V-1)]                         # 2 beta_K P_K
    # L = 2 beta P. P = flow * k, with k^0 = 1 even at z = infinity.
    # A regular contact has a nonzero null L. Exclude coincident circles.
    if any(not np.all(np.isfinite(L)) or L[0] == 0 for L in lines):
        raise ValueError('Degenerate touching point')
    qK = [L/L[0] for L in lines]
    sigma, beta, flow = {}, [], 0.0                                     # flow: P_K = flow * q_K into circle v
    for v, c in enumerate(network):
        cols = [q(z[i-1]) for i in c] + ([qK[v-1]] if v else []) + ([qK[v]] if v < V-1 else [])
        u = null_vector(np.array(cols).T)
        if v:
            u = u*flow/u[len(c)]                                        # incoming flow from the previous circle
        sigma.update(zip(c, u[:len(c)]))
        if v < V-1:
            flow = -u[-1]                                               # sum of outgoing momenta on the side of v
            beta.append(lines[v][0]/(2*flow))
    s = np.sign(beta[0])
    beta = [b*s for b in beta]                                          # overall sign of the vectors Y_v
    return dict(sigma=sigma, signs={i: int(np.sign(x)) for i, x in sigma.items()}, beta=beta,
                present=all(b > 0 for b in beta), touch=[_touch(k) for k in qK])


if __name__ == '__main__':
    z = np.array([0.3 + 0.2j, 1.1 - 0.4j, -0.7 + 0.9j, 2.3 + 0.1j, 2.9 + 1.4j, 1.7 + 1.2j, -1.2 - 0.8j, 0.6 - 1.7j])
    print('number of walls, tangencies, chains at n = 8:', [sum(len(x) == v for x in all_networks(8)) for v in (1, 2, 3)])
    for net, step in ((((1, 2, 3, 4),), -2.0), (((1, 2, 3), (4, 5, 6)), 0.8 - 0.9j), (((1, 2, 3), (7, 8), (4, 5, 6)), 0.8 - 0.9j)):
        w = move_onto(z, net, 4, step, 3.0)
        print('\nnetwork', net, ' D =', D(z, net))
        if w is None:
            print('  no root detected on this grid')
            continue
        p = pinch(w, net)
        print('  z_4 moved to', np.round(w[3], 6), ' relative residual |D(final)/D(initial)| =', abs(D(w, net)/D(z, net)))
        print('  signs on the circles', p['signs'], ' beta', [round(float(b), 4) for b in p['beta']], ' kinematically allowed:', p['present'])
