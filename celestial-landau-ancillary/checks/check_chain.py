"""Chain D_{123|45|678} at n = 8 (sections 3.3.2 and 3.3.3).

Particle 5 crosses the chain. Next to it the energy integral of 1/(s_123 s_678) is fitted to

    c_0 + c_1 t + (c + c' t) log|Psi_*|          (t = distance from the chain, c_0 different on both sides).

The formula of section 3.3.2 gives  I = -i (2 pi)^2 rho_* |det H|^(-1/2) log(Psi_* + i0) + analytic.
It is tested at a chain with positive beta_K. At a second chain one beta_K is negative, and the logarithm
must be absent. The comparison omits the common momentum-constraint Jacobian on both sides.
The normalization scale is the magnitude of the formal log coefficient at each stationary point."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import Pool
import numpy as np
from chain_integral import ChainIntegral, Deformation, integrate
from coefficients import network_coefficient
from networks import move_onto, pinch

NET = ((1, 2, 3), (4, 5), (6, 7, 8))
STEP = np.exp(0.7j)
TS = np.geomspace(4e-4, 1e-5, 6)
POINTS = {
    'positive beta': [(0.1891-2.4415j), (-0.5227+1.7997j), (-0.4131+1.1442j), (0.8712-0.7921j), (-0.147-0.2554j), (2.1746-0.5538j), (3.2738+0.9776j), (2.7812-0.3106j)],
    'one negative beta': [(-0.0399+0.4818j), (-1.2577+0.6435j), (2.574-0.2079j), (1.0817-0.7192j), (1.7508-1.4454j), (2.5583-0.6093j), (2.8367+0.6147j), (2.6951+0.4904j)],
}
K = 4.0                                             # exponent Delta_i - 1 of all energies


def point(name):
    z = np.array(POINTS[name]); z[4] -= 0.1*STEP
    return move_onto(z, NET, 5, STEP, 0.2)


def value(args):
    name, t = args
    z = point(name); p = pinch(z, NET); sigma = np.array([p['sigma'][i] for i in range(1, 9)]); eps = np.sign(sigma)
    x, a, _, H = ChainIntegral(z, eps, K, sigma).stationary_point()
    z[4] += t*STEP; I = ChainIntegral(z, eps, K, sigma)
    psi = I.stationary_point(x, a)[2]
    a0 = a if 0 < a < 1 else 0.5
    return psi, integrate(Deformation(I, x, a0, H), H)


# Independent stationary data for these two points. To obtain them, normalize sum |sigma_i| = 1.
# Restrict the pairwise forms s_K = 4 sum_{i<j in K} sigma_i sigma_j |z_ij|^2 to an orthonormal
# basis of ker(Q,eps). With g = grad(s1-s2), alpha = -grad(s2).g/|g|^2. Restrict the energy
# Hessian of Psi further to g^perp to get C. The bordered H adds one eigenvalue of each sign
# and |det H| = |g|^2 |det C|. The formal log coefficient is -(2 pi)^2 (-i)^n_- rho/sqrt(|det H|).
# Entries are beta signs, alpha, n_-, formal coefficient. Only the first saddle is inside [0,1].
REFERENCE = {
    'positive beta': ((1, 1), 0.1362258402783, 3, -1.880663436771e-31j),
    'one negative beta': ((1, -1), -1.088018543585, 2, 1.465496377016e-28),
}


def check_point(name, data):
    signs, alpha, n_minus, reference = REFERENCE[name]
    allowed = all(b > 0 for b in signs)
    z = point(name)
    p = pinch(z, NET)
    beta = np.asarray(p['beta'])
    sigma = np.array([p['sigma'][i] for i in range(1, 9)])
    I = ChainIntegral(z, np.sign(sigma), K, sigma)
    x, a, psi, H = I.stationary_point()
    ev = np.linalg.eigvalsh(H)
    # Eq. (3.74) multiplies the coefficient in (3.73) by -1 at V = 3.
    formal = -network_coefficient(3, H, I.rho(x), 1.0)
    scale = abs(reference)
    print(f"{name}: beta = {np.round(beta, 4)}, alpha = {a:.8f}, kinematically allowed: {p['present']}")
    print(f'   Hessian eigenvalues {np.round(ev, 6)}, formal log coefficient {formal:.8e}')
    ok = np.array_equal(np.sign(beta), signs) and p['present'] == allowed
    ok &= (0 < a < 1) == allowed and abs(a-alpha) < 1e-8 and abs(a-beta[0]/sum(beta)) < 1e-8
    ok &= abs(psi) < 1e-10 and sum(ev < 0) == n_minus and min(abs(ev)) > 1e-8
    ok &= abs(formal-reference) < 1e-8*scale

    # The exterior stationary point supplies only a comparison scale. Its physical coefficient is zero.
    target = formal/scale if allowed else 0j
    const = {}
    for i, side in enumerate((-1, 1)):
        psi, val = np.array(data[i*len(TS):(i+1)*len(TS)]).T
        if not np.all(side*psi.real > 0):
            raise ValueError(f'{name}: expected sign(Psi_*) = {side} throughout this fit')
        L = np.log(abs(psi))
        design = np.column_stack([np.ones_like(TS), TS, L, TS*L])
        c, _, rank, _ = np.linalg.lstsq(design, val/scale, rcond=None)
        const[side] = c[0]
        print(f'   Psi_* {"> 0" if side > 0 else "< 0"}: log coefficient / scale = {c[2]:.4f}   expected {target:.4f}')
        ok &= rank == 4 and abs(c[2] - target) < 0.02
    jump = const[-1] - const[1]
    expected = 1j*np.pi*target  # log(Psi_* + i0) adds i pi on the negative side
    print(f'   constant jump / scale = {jump:.4f}   expected {expected:.4f}')
    return ok and abs(jump - expected) < 0.1


def main():
    if set(POINTS) != set(REFERENCE):
        raise ValueError("Both chain fixtures are required")
    jobs = [(name, s*t) for name in POINTS for s in (1, -1) for t in TS]
    with Pool() as pool:
        data = pool.map(value, jobs, chunksize=1)
    n = 2*len(TS)
    results = [check_point(name, data[j*n:(j+1)*n]) for j, name in enumerate(POINTS)]
    return all(results)


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
