"""Energy integral of 1/(s_123 s_678) at n = 8, near the chain D_{123|45|678} = 0.

The energies are normalised by sum_i eps_i sigma_i = 1. They are affine functions sigma = s0 + K x of
three variables x in the polyhedron eps_i sigma_i > 0. With one Feynman parameter alpha

    I = int d^3x rho(x) / ((s_123 + i0)(s_678 + i0)) = int d^3x int_0^1 dalpha rho / (Psi + i0)^2,
    Psi = alpha s_123 + (1 - alpha) s_678,       rho = prod_i |sigma_i|^k.

The four-dimensional contour y = (x, alpha) is deformed to y + i kappa(y) with grad Psi . kappa >= 0, and
the integral is done in polar coordinates around the pinch point. The deformation is small away from the
pinch, so the analytic part of the integral is less accurate than the singular part. With the same nodes at
all positions its error is smooth in the positions and does not affect the logarithm."""
import numpy as np
from kinematics import ETA, q

A, B = [0, 1, 2], [5, 6, 7]


class ChainIntegral:
    def __init__(self, z, eps, k, sigma0):
        """sigma0 = energies close to the pinch point; they fix the origin of x."""
        self.eps, self.k = np.asarray(eps, float), k
        Q = q(np.asarray(z)).T
        self.K = np.linalg.svd(np.vstack([Q, self.eps]))[2][5:].T
        ker = np.linalg.svd(Q)[2][4:].T
        s = ker @ np.linalg.lstsq(ker, sigma0, rcond=None)[0]
        self.s0 = s/(self.eps @ s)

        def quadratic(L):                                   # s_L = c + g.x + x.H.x/2
            P0, P = Q[:, L] @ self.s0[L], Q[:, L] @ self.K[L]
            return -P0 @ ETA @ P0, -2*(P0 @ ETA @ P), -2*(P.T @ ETA @ P)
        self.s1, self.s2 = quadratic(A), quadratic(B)

    def sigma(self, x):
        return self.s0 + x @ self.K.T

    def rho(self, x):
        return np.prod((self.eps*self.sigma(x))**self.k, axis=-1)

    @staticmethod
    def value(s, x):
        return s[0] + x @ s[1] + 0.5*np.einsum('...i,ij,...j->...', x, s[2], x)

    @staticmethod
    def grad(s, x):
        return s[1] + x @ s[2]

    def hessian(self, x, a):
        g = self.grad(self.s1, x) - self.grad(self.s2, x)
        H = np.zeros((4, 4)); H[:3, :3] = a*self.s1[2] + (1 - a)*self.s2[2]; H[:3, 3] = H[3, :3] = g
        return H

    def stationary_point(self, x=np.zeros(3), a=0.5):
        """Stationary point of Psi in (x, alpha) by Newton's method: x, alpha, Psi_*, Hessian."""
        for _ in range(50):
            G = np.append(a*self.grad(self.s1, x) + (1 - a)*self.grad(self.s2, x),
                          self.value(self.s1, x) - self.value(self.s2, x))
            dy = np.linalg.solve(self.hessian(x, a), -G); x, a = x + dy[:3], a + dy[3]
            if np.linalg.norm(dy) < 1e-15:
                break
        return x, a, self.value(self.s1, x), self.hessian(x, a)


class Deformation:
    """kappa = lam h(x) phi(y) S M S grad Psi with S = diag(1,1,1,alpha(1-alpha)), M > 0, h = 0 on the
    boundary of the polyhedron, and phi a positive function that localises the deformation at the pinch."""
    def __init__(self, I, x, a, H, strength=0.5, radius=0.1):
        self.I, self.centre = I, np.append(x, a)
        S = np.diag([1, 1, 1, a*(1 - a)])
        ev, U = np.linalg.eigh(S @ H @ S)
        self.M = U @ np.diag(1/np.abs(ev)) @ U.T
        ev, U = np.linalg.eigh(H)
        self.G = U @ np.diag(np.abs(ev)) @ U.T/radius**2
        self.lam = strength/self.profile(x[None])[0][0]

    def profile(self, x):
        s = self.I.eps*self.I.sigma(x); h = 1/np.sum(1/s, axis=1)
        return h, h[:, None]**2*((self.I.eps/s**2) @ self.I.K)

    def integrand(self, y):
        """Integrand at the deformed points times the Jacobian."""
        I, x, a, N = self.I, y[:, :3], y[:, 3], len(y)
        h, dh = self.profile(x); dh = np.hstack([dh, np.zeros((N, 1))])
        g1, g2 = I.grad(I.s1, x), I.grad(I.s2, x)
        g = np.hstack([a[:, None]*g1 + (1 - a)[:, None]*g2, (I.value(I.s1, x) - I.value(I.s2, x))[:, None]])
        S = np.ones((N, 4)); S[:, 3] = a*(1 - a)
        H = np.zeros((N, 4, 4)); H[:, :3, :3] = a[:, None, None]*I.s1[2] + (1 - a)[:, None, None]*I.s2[2]
        H[:, :3, 3] = H[:, 3, :3] = g1 - g2
        d = y - self.centre; Gd = d @ self.G
        phi = 1/(1 + np.sum(d*Gd, axis=1)); dphi = -2*(phi**2)[:, None]*Gd
        Mu = (S*g) @ self.M; dS = np.zeros((N, 4)); dS[:, 3] = 1 - 2*a
        du = S[:, :, None]*H; du[:, :, 3] += dS*g
        f, df = h*phi, phi[:, None]*dh + h[:, None]*dphi
        J = (S*Mu)[:, :, None]*df[:, None, :] + f[:, None, None]*S[:, :, None]*(self.M @ du)
        J[:, :, 3] += f[:, None]*dS*Mu
        w = y + 1j*self.lam*f[:, None]*S*Mu
        Psi = w[:, 3]*I.value(I.s1, w[:, :3]) + (1 - w[:, 3])*I.value(I.s2, w[:, :3])
        return I.rho(w[:, :3])*np.linalg.det(np.eye(4) + 1j*self.lam*J)/Psi**2


def _sphere(na, nb, nc):
    ga, wa = np.polynomial.legendre.leggauss(na); a, wa = np.pi/2*(ga + 1), np.pi/2*wa
    gb, wb = np.polynomial.legendre.leggauss(nb); b, wb = np.pi/2*(gb + 1), np.pi/2*wb
    c = 2*np.pi*np.arange(nc)/nc
    a, b, c = [v.ravel() for v in np.meshgrid(a, b, c, indexing='ij')]
    w = np.einsum('i,j,k->ijk', wa, wb, np.full(nc, 2*np.pi/nc)).ravel()*np.sin(a)**2*np.sin(b)
    return np.stack([np.cos(a), np.sin(a)*np.cos(b), np.sin(a)*np.sin(b)*np.cos(c), np.sin(a)*np.sin(b)*np.sin(c)], 1), w


def integrate(D, H, n=(16, 16, 32), n_in=60, n_out=20, r_min=1e-5):
    """Integral over the polyhedron times 0 < alpha < 1. Logarithmic radii near the pinch, linear ones outside."""
    I, yc = D.I, D.centre
    ev, U = np.linalg.eigh(H); T = U @ np.diag(np.abs(ev)**-0.5) @ U.T
    faces = np.vstack([np.hstack([-(I.eps[:, None]*I.K), np.zeros((8, 1))]), [0, 0, 0, -1], [0, 0, 0, 1]])
    slack = np.concatenate([I.eps*I.s0, [0, 1]]) - faces @ yc
    om, w = _sphere(*n); dirs = om @ T
    proj = dirs @ faces.T
    with np.errstate(divide='ignore'):
        R = np.where(proj > 0, slack/proj, np.inf).min(1)
    r1 = 0.7*np.min(slack/np.linalg.norm(faces @ T, axis=1))
    g, wg = np.polynomial.legendre.leggauss(n_in); L = -np.log(r_min)
    ri = r1*np.exp(L*(g - 1)/2); wi = L/2*wg*ri**4
    go, wo = np.polynomial.legendre.leggauss(n_out)
    tot = 0
    for j in range(0, len(om), 4000):
        s = slice(j, j+4000); m = len(om[s])
        ro = r1 + (R[s, None] - r1)*(go + 1)/2
        r = np.hstack([np.tile(ri, (m, 1)), ro]); wr = np.hstack([np.tile(wi, (m, 1)), (R[s, None] - r1)/2*wo*ro**3])
        y = yc + r[:, :, None]*dirs[s, None, :]
        tot += np.sum(D.integrand(y.reshape(-1, 4)).reshape(m, -1)*wr*w[s, None])
    return tot*abs(np.linalg.det(T))
