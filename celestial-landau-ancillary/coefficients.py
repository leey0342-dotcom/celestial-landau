"""Exponents and coefficients of the singular terms (sections 3.3.1, 3.3.2 and appendix B).

Near a network with V circles, defining function D and set S of zero-energy particles

    A = f + |D|^e g_(+-),     e = sum_S Delta_s + d_S + (V-3)/2."""
import numpy as np
from numerics import gamma
from kinematics import q, dot, det4, circle
from amplitudes import momenta


def soft_degree(theory, r):
    """Degree d_S of the leading soft factor for r soft particles and a non-zero hard amplitude."""
    return {'contact': 0, 'phi3': 1 - 2*r if r else 0, 'gluon': -r, 'graviton': -r}[theory]


def exponent(V, soft_weights=(), d=0):
    return sum(soft_weights) + d + (V - 3)/2


def wall_data(z, H, m):
    """Energies sigma_h (with sigma_m = 1) on the wall, and gamma_s, D_H for the circle of H without m."""
    abc = [h for h in H if h != m]
    X = circle(*[z[h-1] for h in abc])
    c = np.linalg.lstsq(q(z[[h-1 for h in abc]]).T, -q(z[m-1]), rcond=None)[0]
    u = dict(zip(abc, c)); u[m] = 1.0
    gam = {s: dot(X, q(z[s-1])) for s in range(1, len(z)+1) if s not in H}
    return u, gam, dot(X, q(z[m-1]))


def wall_coefficient(z, eps, H, m, weights, hard, soft, degrees, side):
    """Coefficient c^side of |D_H|^e for a soft factor that is a monomial in the soft energies.

    hard = M_H at the energies eps_m u; soft = S(eps), the soft factor at energies sigma_s = eps_s;
    degrees = {s: d_s}. The positions z lie on the wall."""
    u, gam, _ = wall_data(z, H, m)
    F = hard*np.prod([abs(u[h])**(weights[h-1] - 1) for h in H])
    b = {s: weights[s-1] + degrees[s] for s in gam}
    a = sum(b.values())
    a_minus = sum(b[s] for s in gam if eps[m-1]*eps[s-1]*gam[s]*side < 0)
    return np.sin(np.pi*a_minus)/np.pi*gamma(1 - a)*F*soft*np.prod([gamma(b[s])/abs(gam[s])**b[s] for s in gam])


def tangency_coefficient(sigma, weights, residue, side):
    """Coefficient of |D_{A|B}|^(-1/2) at n = 6; sigma are the energies at the pinch point."""
    return np.pi*residue*np.prod(np.abs(sigma)**(np.asarray(weights) - 1))*(-1j if side > 0 else -1)


def network_coefficient(V, hessian, density, residue):
    """Constant in front of Gamma((3-V)/2) (Psi_* + i0)^((V-3)/2) for a network of V circles.

    hessian = matrix H of Psi = sum_K alpha_K s_K in the 3V-5 variables x, density = Mellin measure times
    Jacobian at the pinch, residue = product of the on-shell vertex amplitudes."""
    assert len(hessian) == 3*V - 5
    n_minus = int(np.sum(np.linalg.eigvalsh(hessian) < 0))
    phase = (-1j)**(n_minus % 4)                    # equals -i (-1)^V when all beta_K are positive
    return phase*(2*np.pi)**((3*V - 5)/2)/np.sqrt(abs(np.linalg.det(hessian)))*density*residue
