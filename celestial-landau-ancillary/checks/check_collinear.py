"""Additional wall term at n = 8 from collinear internal lines (section 3.3.2).

Scalars: near the wall of particles 1, 2, 3, 8 the tree 1/(s_123 s_4567) is c/|D_1238| with the coefficient
of the paper. The ratio of the integral to this term tends to 1 on both sides.
Gluons: compare two nonzero jumps with on-shell Parke-Taylor products and test two null cases.
The full amplitude and both predictions use the common factor prod_I s_I/(s_I + 2i) over ten
spectator channels. These are finite-smearing coefficients."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import Pool
import numpy as np
from collinear_integral import Configuration

GEO = dict(y=[2.5176, 0.5271, -2.8545], zB=[1.5755+2.0921j, 2.579+0.5291j, -0.7064+0.9713j, 0.3891+2.8128j],
           signs=[1, -1, -1, -1, -1, -1, 1])
SCALAR = Configuration(weights=[2.6, 2.8, 3, 2.7, 3, 2.9, 3], **GEO)
GLUON = Configuration(weights=np.array([3.6, 3.8, 4, 3.7, 4.1, 3.9, 4]) + 1j*np.array([.2, -.1, .3, 0, -.2, .1, 0]), smearing=2.0, **GEO)
NMHV, N2MHV = 'NMHV (--+-++++)', 'N2MHV (--+--+++)'
MHV, ZERO_A = 'MHV (-++-++++)', 'NMHV (---+++++), vertex A vanishes'
HEL = {NMHV: (-1, -1, 1, -1, 1, 1, 1, 1), N2MHV: (-1, -1, 1, -1, -1, 1, 1, 1),
       MHV: (-1, 1, 1, -1, 1, 1, 1, 1), ZERO_A: (-1, -1, -1, 1, 1, 1, 1, 1)}
T_SCALAR, T_GLUON = (4e-3, 1e-3), (2e-3, 5e-4)


def scalar(t):
    return SCALAR.integral(t, nx=14, nk=40, nb=28)/SCALAR.scalar_term(t)


def gluon(a):
    hel, t = a
    return GLUON.integral(t, hel)


def parke_taylor_jumps(n=80):
    """Independent on-shell calculation for the two nonzero cases, in colour order 12384567.

    At t = 0 the signed energies on A and B are x u and Y v, Y = 1-x. In the basis
    (1, Re z, Im z, |z|^2) the changes of basis to q on A (omitting Re z) and B have
    absolute determinants 4 and 8. The four- and five-point amplitudes scale as 1 and 1/Y.

    To first order in real t the cubic legs (A,8,B) have energies (-x,1,-Y) and directions
    (0,t,t/Y). Contracting the ordered cubic vertex with e_h(z) = (z,1,-ih,-z)/sqrt(2)
    gives slopes 2x^2/Y for (-++) and 2/Y for (-+-). The side amplitudes have opposite
    internal helicities. For N2MHV the first term uses anti-MHV on B (positive pair 6,7).
    The beta and k residues give i pi^2/(2x|t|), so taking the jump doubles the odd term.
    """
    def basis(z):
        return np.array([np.ones(len(z)), z.real, z.imag, abs(z)**2])

    def pt(s, z, i, j):
        return 2.0**(4-len(s))*(s[i]*s[j])**2*(z[i]-z[j])**4 / np.prod(s*(z-np.roll(z, -1)))

    zA, zB = 1j*np.array(GEO['y']), np.array(GEO['zB'])
    A, B = basis(zA)[[0, 2, 3]], basis(zB)
    u = np.linalg.solve(A, [-1., 0., 0.])
    v = np.linalg.solve(B, [-1., 0., 0., 0.])
    jac = 1/(32*abs(np.linalg.det(A)*np.linalg.det(B)))
    g, w = np.polynomial.legendre.leggauss(n)
    x = (g+1)/2
    Y = 1-x
    s = np.vstack([u[:, None]*x, v[:, None]*Y, np.ones(n)])
    z = np.r_[zA, zB, 0j]
    rho = np.prod(abs(s[:7])**(GLUON.weights[:, None]-1), axis=0)

    # Enumerate the spectator channels separately and use s_I = 4(U V - R^2 - I^2).
    smear = 1.
    for labels in ('238', '384', '845', '456', '567', '671', '712', '2384', '3845', '8456'):
        cols = [int(i)-1 for i in labels]
        U, R, I, V = basis(z[cols]) @ s[cols]
        D = 4*(U*V - R*R - I*I)
        smear = smear*D/(D+2j)

    left = pt(np.r_[u, 1.], np.r_[zA, 0j], 0, 1)
    b, zb = np.r_[v, 1.], np.r_[zB, 0j]
    slope1 = 2*x*x/Y*pt(b, zb, 0, 4)
    slope2 = 2*x*x/Y*pt(b, zb.conj(), 2, 3) + 2/Y*pt(b, zb, 0, 1)
    measure = (w/2)*1j*np.pi**2*jac*rho*smear*left/(x*Y)
    return {NMHV: np.sum(measure*slope1), N2MHV: np.sum(measure*slope2)}


def main():
    if set(HEL) != {NMHV, N2MHV, MHV, ZERO_A}:
        raise ValueError("Expected two nonzero and two null gluon controls")
    reference = parke_taylor_jumps()
    if not all(np.isfinite(r) and abs(r) > 0 for r in reference.values()):
        raise ValueError("Expected nonzero Parke-Taylor jumps")
    with Pool() as pool:
        S = pool.map_async(scalar, [s*t for t in T_SCALAR for s in (1, -1)], chunksize=1)
        G = pool.map_async(gluon, [(hel, s*t) for hel in HEL.values() for t in T_GLUON for s in (1, -1)], chunksize=1)
        S, G = S.get(), G.get()
    print('scalar tree 1/(s_123 s_4567): integral / predicted term')
    for i, t in enumerate(T_SCALAR):
        print(f'   |t| = {t}: {S[2*i]:.4f} (t > 0)   {S[2*i+1]:.4f} (t < 0)')
    lim = [S[2+j] + (S[2+j] - S[j])/(T_SCALAR[0]/T_SCALAR[1] - 1) for j in (0, 1)]
    print(f'   extrapolated to t = 0: {lim[0]:.4f}   {lim[1]:.4f}')
    ok = all(abs(v - 1) < 0.02 for v in lim)
    null_scale = abs(reference[NMHV])
    for i, (name, hel) in enumerate(HEL.items()):
        pattern = ''.join({1: '+', -1: '-'}[h] for h in hel)
        ok &= f'({pattern})' in name  # The two null cases must remain distinct.
        d = G[4*i:4*i+4]
        J = [d[0] - d[1], d[2] - d[3]]
        r = T_GLUON[0]/T_GLUON[1]
        J0 = (r*J[1] - J[0])/(r - 1)
        P = GLUON.gluon_jump(hel)
        print(f'gluons {name}\n   jump at |t| = {T_GLUON[0]}: {J[0]:.4e}, {T_GLUON[1]}: {J[1]:.4e}')
        print(f'   extrapolated {J0:.4e}   recursive prediction {P:.4e}')
        if name in reference:
            R = reference[name]
            print(f'   Parke-Taylor {R:.4e}   relative error {abs(J0/R-1):.3%}')
            ok &= min(abs(J0), abs(P)) > 0.5*abs(R)
            ok &= abs(P-R) < 2e-4*abs(R) and abs(J0-R) < 0.01*abs(R)
            ok &= abs(J0-P) < 0.01*abs(P)
        else:
            print(f'   null control, |jump| / |NMHV reference| = {abs(J0)/null_scale:.3g}')
            ok &= abs(J0) < 1e-3*null_scale and abs(P) < 1e-3*null_scale
    return ok


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
