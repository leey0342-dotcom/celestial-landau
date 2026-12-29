"""Energy integral at n = 8 near the wall of particles 1, 2, 3, 8, for trees in which particle 8 is
attached to the two internal lines A = (123) and B = (4567) (section 3.3.2 and appendix B).

Particles 1, 2, 3 lie on the imaginary axis and particle 8 is at z_8 = t, so the wall is at t = 0. The
energies are normalised by sigma_8 = 1. The three remaining variables (x, beta, k) are defined by

    P_A = -x (p_8 - 2 t e_1) + beta (1,0,0,-1)/2 + k (0,0,1,0),      e_1 = (t,1,0,-t),

which is orthogonal to the normal (0,1,0,0) of the circle. Both propagators are linear in beta,

    s_A = -2x (beta - beta_A),   s_B = 2(1-x) (beta - beta_B),   K = 4x^2 t^2 + k^2,
    beta_A = -K/(2x),            beta_B = K/(2(1-x)).

For 0 < x < 1 the poles are on opposite sides of the contour, and they pinch it at t = k = 0.
The beta integral uses principal-value subtraction and the +i0 residues, with the numerator at each
pole estimated by symmetric sampling. For gluons the integral and jump use the same finite smearing."""
import numpy as np
from numerics import minimum, beta as beta_function
from amplitudes import _berends_giele, _polarisations, momenta, s_inv
from kinematics import det4, q

NORMAL = np.array([0.0, 1.0, 0.0, 0.0])
ORDER = (1, 2, 3, 8, 4, 5, 6, 7)                    # colour order of the gluons
A, B = (1, 2, 3), (4, 5, 6, 7)
# One representative per complementary pair. The active length-four channel (1,2,3,8) equals B.
SPECTATORS = tuple((ORDER + ORDER)[i:i+m] for m, r in ((3, 8), (4, 4)) for i in range(1, r))


class Configuration:
    def __init__(self, y, zB, signs, weights, smearing=0.0):
        """y = (Im z_1, Im z_2, Im z_3), zB = (z_4,...,z_7), signs and weights of particles 1,...,7."""
        self.y, self.zB = np.array(y), np.array(zB)
        self.signs, self.weights = np.array(signs, float), np.array(weights)
        self.smearing = smearing
        qA = q(1j*self.y)
        self.invA = np.linalg.inv(qA.T[[0, 2, 3]])
        self.invB = np.linalg.inv(q(self.zB).T)
        self.jacobian = 1/(abs(np.linalg.det(q(self.zB).T))*abs(det4(*qA, NORMAL)))

    def z(self, t):
        return np.concatenate([1j*self.y, self.zB, [t + 0j]])

    def energies(self, t):
        """sigma_1..7 = c + L (x, beta, k)."""
        p, e1 = q(t + 0j), np.array([t, 1.0, 0, -t])
        U = np.stack([-p + 2*t*e1, np.array([1.0, 0, 0, -1])/2, np.array([0, 0, 1.0, 0])], axis=1)
        return np.concatenate([np.zeros(3), -self.invB @ p]), np.vstack([self.invA @ U[[0, 2, 3]], -self.invB @ U])

    # ------------------------------------------------------------ numerators M s_A s_B
    def numerator(self, hel, sigma, z):
        """Return 1 for the scalar tree, or s_A s_B M times prod_I s_I/(s_I + i eta) for gluons.

        The product covers seven cyclic triples and three cyclic quadruples, with eta = self.smearing
        (2 in the check). It multiplies the full amplitude, including terms regular in a spectator
        channel. Finite eta therefore changes the jump coefficient. The active poles retain +i0.
        """
        if hel is None:
            return 1.0
        p = momenta(sigma, z); o = [i-1 for i in ORDER]; e = _polarisations(hel, z, p.shape[:-2])
        M = _berends_giele(p[..., o, :], e[..., o, :])*s_inv(p, A)*s_inv(p, B)
        if self.smearing:
            for I in SPECTATORS:
                s = s_inv(p, I); M = M*s/(s + 1j*self.smearing)
        return M

    # ------------------------------------------------------------ energy integral
    def _outer_nodes(self, t, nx, nk):
        """Nodes in x and k, dense near x = 0, 1 and k = 0."""
        c, L = self.energies(t); a, b = -self.signs[:, None]*L, self.signs*c
        ext = minimum
        lo, hi = ext([1, 0, 0], a, b).fun, -ext([-1, 0, 0], a, b).fun
        mid = [0, 2**-6, 2**-4, 2**-2.5, 0.5]; mid = mid + [1 - v for v in mid[:-1]]
        cuts = sorted(v for v in {lo, lo/2, (1 + hi)/2, hi, *mid} if lo - 1e-9 <= v <= hi + 1e-9)
        gx, wx = np.polynomial.legendre.leggauss(nx); gk, wk = np.polynomial.legendre.leggauss(nk); out = []
        for u, v in zip(cuts[:-1], cuts[1:]):
            if v - u < 1e-9:
                continue
            for x, w in zip((u + v)/2 + (v - u)/2*gx, (v - u)/2*wx):
                r = [ext([0, s], a[:, 1:], b - a[:, 0]*x) for s in (1, -1)]
                if r[0].status:
                    continue
                d = abs(2*x*t); s = np.arcsinh([r[0].fun/d, -r[1].fun/d])           # k = d sinh(s)
                s = [s[0], 0.0, s[1]] if s[0] < 0 < s[1] else s
                for s0, s1 in zip(s[:-1], s[1:]):
                    k = (s0 + s1)/2 + (s1 - s0)/2*gk
                    out.append(np.stack([np.full(nk, x), d*np.sinh(k), w*wk*(s1 - s0)/2*d*np.cosh(k)]))
        return c, L, np.concatenate(out, axis=1)

    def integral(self, t, hel=None, nx=10, nk=32, nb=24, chunk=3000):
        c, L, (x, k, w) = self._outer_nodes(t, nx, nk); z = self.z(t)
        base = c[:, None] + L[:, [0]]*x + L[:, [2]]*k
        with np.errstate(divide='ignore'):
            r, up = -base/L[:, [1]], (self.signs*L[:, 1] > 0)[:, None]
        lo, hi = np.where(up, r, -np.inf).max(0), np.where(~up, r, np.inf).min(0)
        ok = hi > lo + 1e-13; x, k, w, lo, hi, base = x[ok], k[ok], w[ok], lo[ok], hi[ok], base[:, ok]
        K = 4*x*x*t*t + k*k; bA, bB = -K/(2*x), K/(2*(1 - x))
        g, wg = np.polynomial.legendre.leggauss(nb); tot = 0

        def F(j, b):                                                 # numerator times measure at beta = b
            s = base[:, j].T[:, None, :] + b[..., None]*L[:, 1]
            rho = np.prod(np.abs(s).astype(complex)**(self.weights - 1), axis=-1)
            return rho*self.numerator(hel, np.concatenate([s, np.ones(s.shape[:2] + (1,))], -1), z)

        def pole(f, fp, b, j, p, sign):                              # int dbeta f/(beta - p - i0 sign)
            inside = (p > lo[j]) & (p < hi[j]); half = (hi[j] - lo[j])/2
            d = b - p[:, None]; wb = half[:, None]*wg
            fp = np.where(inside, fp, 0)
            sub = np.sum(wb*(f - fp[:, None])/d, axis=1)
            with np.errstate(divide='ignore', invalid='ignore'):
                lg = np.where(inside, np.log(np.abs((hi[j] - p)/(p - lo[j]))), 0)
            return sub + fp*(lg + 1j*np.pi*sign)*inside
        for i in range(0, len(x), chunk):
            j = slice(i, i + chunk); half = (hi[j] - lo[j])/2
            b = (hi[j] + lo[j])[:, None]/2 + half[:, None]*g
            eps = 1e-3*np.minimum(np.abs(bB[j] - bA[j]), hi[j] - lo[j])
            f = F(j, b); e = F(j, np.stack([bA[j] - eps, bA[j] + eps, bB[j] - eps, bB[j] + eps], 1))
            IA = pole(f, (e[:, 0] + e[:, 1])/2, b, j, bA[j], np.sign(x[j]))
            IB = pole(f, (e[:, 2] + e[:, 3])/2, b, j, bB[j], -np.sign(1 - x[j]))
            tot += np.sum(w[j]*(IA - IB)/(bA[j] - bB[j])/(-4*x[j]*(1 - x[j])))
        return tot*self.jacobian

    # ------------------------------------------------------------ predictions
    def scalar_term(self, t):
        """The additional term of the scalar tree (appendix on the coefficients)."""
        z = self.z(t); w = self.weights
        a = np.linalg.lstsq(q(1j*self.y).T, -q(0j), rcond=None)[0]; b = -self.invB @ q(0j)
        D1238, D4567 = det4(*q(z[[0, 1, 2, 7]])), det4(*q(z[3:7]))
        return (1j*np.pi**2/abs(D1238)/abs(D4567)*np.prod(np.abs(a)**(w[:3] - 1))*np.prod(np.abs(b)**(w[3:] - 1))
                * beta_function(np.sum(w[:3]) - 3, np.sum(w[3:]) - 3))

    def gluon_jump(self, hel, n=40, h=1e-3):
        """Jump from t < 0 to t > 0. Integrate i pi^2/x times the t derivative of the smeared
        numerator at beta = k = t = 0, with the Jacobian and Mellin density evaluated on the wall."""
        g, w = np.polynomial.legendre.leggauss(n); x = (g + 1)/2; N = []
        for t in (h, -h):
            c, L = self.energies(t); s = c + x[:, None]*L[:, 0]
            N.append(self.numerator(hel, np.append(s, np.ones((n, 1)), axis=1), self.z(t)))
        c, L = self.energies(0.0)
        rho = np.prod(np.abs(c + x[:, None]*L[:, 0]).astype(complex)**(self.weights - 1), axis=1)
        return np.sum(w/2*2j*np.pi**2*(N[0] - N[1])/(2*h)/(2*x)*rho)*self.jacobian
