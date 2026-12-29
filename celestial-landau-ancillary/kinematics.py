"""Kinematics on the celestial sphere (section 2 of the paper).

Momenta are p_i = sigma_i q(z_i), counted as outgoing, with sigma_i = eps_i omega_i.
The metric is mostly plus, so that q(z).q(w) = -2|z-w|^2."""
import numpy as np

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])


def q(z):
    """Null vector in the direction z. Works for arrays of any shape."""
    z = np.asarray(z, dtype=complex)
    r = (z*z.conj()).real
    return np.stack([1 + r, 2*z.real, 2*z.imag, 1 - r], axis=-1)


def dot(a, b):
    """Minkowski product a.b (mostly plus)."""
    return -a[..., 0]*b[..., 0] + a[..., 1]*b[..., 1] + a[..., 2]*b[..., 2] + a[..., 3]*b[..., 3]


def det4(a, b, c, d):
    """det(a, b, c, d) with the vectors as columns."""
    return np.linalg.det(np.stack([a, b, c, d], axis=-1))


def circle(z1, z2, z3):
    """Vector X of the circle through three points: X.v = det(q1, q2, q3, v) for every v."""
    q1, q2, q3 = q(z1), q(z2), q(z3)
    low = np.array([det4(q1, q2, q3, e) for e in np.eye(4)])
    return ETA @ low


def direction(p):
    """z such that p is proportional to q(z), for a null vector p."""
    s = p[..., 0] + p[..., 3]
    return (p[..., 1] + 1j*p[..., 2])/s


def null_vector(m):
    """Unit vector in the kernel of m (the singular vector of the smallest singular value)."""
    return np.linalg.svd(m)[2][-1]
