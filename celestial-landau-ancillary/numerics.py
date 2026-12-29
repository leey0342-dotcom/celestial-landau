"""Scalar functions and bounded two- or three-dimensional linear programs used by the checks.

Use SciPy when available. The alternative for the small bounded polytopes in the
collinear integral enumerates all vertices. It is not a general linear solver.
"""
from itertools import combinations
from types import SimpleNamespace
import numpy as np

try:
    from scipy.special import gamma, beta
    from scipy.optimize import brentq as bracketed_root, linprog

    def minimum(v, a, b):
        return linprog(v, A_ub=a, b_ub=b, bounds=[(None, None)]*len(v))

except ModuleNotFoundError as exc:
    if exc.name != "scipy":
        raise
    import mpmath as mp

    def gamma(x):
        return complex(mp.gamma(complex(x))) if np.iscomplexobj(x) else float(mp.gamma(float(x)))

    def beta(x, y):
        return float(mp.beta(float(x), float(y)))

    def bracketed_root(f, a, b, xtol, rtol=4*np.finfo(float).eps):
        fa, fb = f(a), f(b)
        if fa == 0:
            return a
        if fb == 0:
            return b
        if fa*fb >= 0:
            raise ValueError("Root must be bracketed")
        for _ in range(150):
            m = (a+b)/2
            fm = f(m)
            if fm == 0 or (b-a)/2 <= xtol + rtol*abs(m):
                return m
            if fm*fa < 0:
                b = m
            else:
                a, fa = m, fm
        raise ArithmeticError("Bisection did not converge")

    def minimum(v, a, b):
        """Minimise v.x over a bounded feasible region a.x <= b."""
        values = []
        for rows in combinations(range(len(b)), len(v)):
            idx = list(rows)
            try:
                x = np.linalg.solve(a[idx], b[idx])
            except np.linalg.LinAlgError:
                continue
            tol = 128*np.finfo(float).eps*(1 + abs(b) + abs(a) @ abs(x))
            if np.all(a @ x <= b + tol):
                values.append(np.dot(v, x))
        return SimpleNamespace(status=0, fun=min(values)) if values else SimpleNamespace(status=2, fun=None)
