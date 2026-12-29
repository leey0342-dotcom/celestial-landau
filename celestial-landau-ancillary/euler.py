"""Number of master integrals and Euler discriminants of the seed integrals (section 3.2.4 of the paper and
notes/euler_characteristics.pdf). The optional count() and discriminant() calculations
compile critical_points.cpp with a C++17 compiler. Their results for the seeds of the paper are stored in data/.

A seed is given by n and the list of its propagators, e.g. n = 8, lines = [(1,2,3), (6,7,8)].

    python euler.py 7 "[(1,2,3)]"                    discriminant on a random line, 500 sample points
    python euler.py 8 "[(1,2,3),(6,7,8)]" 1500       eight-point slice, 1500 sample points

All calculations are exact, in the field with 32003 elements. Positions are complexified: z and zb are
independent, q = (1, z zb, z, zb) and q.q' = (z - z')(zb - zb')."""
import argparse
import ast
import itertools
import os
import random
import shutil
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from math import comb
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sympy as sp

PRIME = 32003
EXTRA = 10  # samples beyond the 2D + 1 needed for a rational function of degree at most (D, D)
t = sp.Symbol('t')
METRIC = sp.Matrix([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, -1, 0]])


def masters_one_line(a, b):
    """|chi(U)| for one propagator with a and b particles on its two sides (a, b >= 2)."""
    return (a-1)*comb(b, 3) + (b-1)*comb(a, 3) + 2*comb(a, 3)*comb(b, 3)


def qvec(z, zb):
    return sp.Matrix([1, z*zb, z, zb])


def dot(a, b):
    return sp.expand((a.T*METRIC*b)[0])


def circle(Q, T):
    M = Q[:, [i-1 for i in T]]
    v = sp.Matrix([(-1)**k*M.extract([r for r in range(4) if r != k], [0, 1, 2]).det() for k in range(4)])
    return (METRIC.inv()*v).applyfunc(sp.expand)


def random_points(n, rnd):
    pts = []
    while len(pts) < n:
        p = tuple(sp.Rational(rnd.randint(-9, 9), rnd.randint(1, 3)) for _ in range(2))
        if p not in pts:
            pts.append(p)
    return pts


def canonical_splits(n, lines):
    """Use one representative for each propagator and a fixed order for the projection."""
    legs = set(range(1, n+1))
    splits = []
    for line in lines:
        side = set(line)
        if not side <= legs or len(side) != len(line) or not 2 <= len(side) <= n-2:
            raise ValueError('each propagator must split 1..n into two sets of at least two legs')
        pair = tuple(sorted(side)), tuple(sorted(legs - side))
        splits.append(min(pair, key=lambda x: (len(x), x)))
    if len(set(splits)) != len(splits):
        raise ValueError('duplicate propagator split')
    return tuple(sorted(splits))


def critical_equations(Q, lines, rnd):
    """Critical equations at sigma_n = 1. Reverse the sign of y in the Euler note.
    Our dot product gives S_K = P_K.P_K = s_K(paper)/2, and u_K = 1/S_K.
    """
    n = Q.shape[1]
    lines = canonical_splits(n, lines)
    s = sp.symbols(f's1:{n+1}'); y = sp.symbols('y0:4'); u = sp.symbols(f'u1:{len(lines)+1}')
    number = lambda: sp.Rational(rnd.randint(-30, 30), rnd.randint(7, 19))
    al = [number() for _ in range(n)]; nu = [number() for _ in lines]
    al[-1] = -(sum(al[:-1]) + 2*sum(nu))
    if any(_residue(a) == 0 for a in al + nu):
        raise ValueError('zero exponent modulo the prime, try another seed')
    P = [sum((s[i-1]*Q[:, i-1] for i in I), sp.zeros(4, 1)) for I in lines]
    eqs = list(Q*sp.Matrix(s)) + [s[-1] - 1]
    for i in range(1, n+1):
        qi = Q[:, i-1]
        eqs.append(al[i-1] - s[i-1]*dot(sp.Matrix(y), qi)
                   + sum(nu[k]*u[k]*s[i-1]*2*dot(qi, P[k]) for k, I in enumerate(lines) if i in I))
    eqs += [u[k]*dot(P[k], P[k]) - 1 for k in range(len(lines))]
    return eqs, list(s) + list(y) + list(u)


@contextmanager
def compiled_solver():
    """Build the bundled C++17 helper once per run, outside the source tree."""
    source = Path(__file__).resolve().with_name('critical_points.cpp')
    if not source.is_file():
        raise FileNotFoundError(f'missing source file {source.name}')
    cxx = os.environ.get('CXX')
    if cxx:
        compiler = shutil.which(cxx)
    else:
        compiler = shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')
    if not compiler:
        raise RuntimeError('C++17 compiler missing. Install g++ or clang++ or set CXX to its executable.')
    with TemporaryDirectory(prefix='celestial-') as tmp:
        exe = Path(tmp) / ('critical_points.exe' if os.name == 'nt' else 'critical_points')
        command = [str(Path(compiler).absolute()), '-O3', '-std=c++17', str(source), '-o', str(exe)]
        result = subprocess.run(command, cwd=tmp, capture_output=True, text=True)
        if result.returncode or not exe.is_file():
            raise RuntimeError(f'could not compile {source.name}: {result.stderr.strip()}')
        yield str(exe)


def _residue(c):
    a, b = sp.fraction(c)
    return int(a)*pow(int(b), -1, PRIME) % PRIME


def _system(Q, lines, rnd, project):
    """Reduce the critical equations and serialize sparse polynomials over F_p[t]."""
    n = Q.cols
    if not 6 <= n <= 8 or len(lines) > 2:
        raise ValueError('the supplied solver covers 6 to 8 points and up to two propagators')
    eqs, variables = critical_equations(Q, lines, rnd)
    # sigma_n=1. Solve Q sigma=0 for the first four energies, then eliminate
    # y_1 with the nth stationary equation. Its coefficient is -q_n[0] = -1.
    s = variables[:n]
    A = Q[:, :4]
    if not _residue(A.det()):
        raise ValueError('first four columns are dependent in this chart')
    energies = -A.inv()*Q[:, 4:]*sp.Matrix(s[4:-1] + [1])
    sub = dict(zip(s[:4], energies))
    sub[s[-1]] = 1
    y1 = variables[n+1]
    last = eqs[n+4].subs(s[-1], 1)
    if sp.diff(last, y1) != -1:
        raise ValueError('unexpected coefficient in the last stationary equation')
    sub[y1] = sp.expand(last.subs(y1, 0).subs(sub))
    remaining = [v for v in variables if v not in sub]
    reduced = eqs[5:n+4] + eqs[n+5:]
    rows = [f'{len(remaining)} {len(reduced)} {int(project)}']
    if project:
        # Draw the linear form before the substitutions, in the original coordinates.
        reduced.append(sum(rnd.randint(-5, 5)*v for v in s[:-1] + variables[n:]))
    for equation in reduced:
        poly = sp.Poly(equation.subs(sub, simultaneous=True), *remaining)
        rows.append(str(len(poly.terms())))
        for powers, coefficient in poly.terms():
            terms = [_residue(c) for c in sp.Poly(coefficient, t).all_coeffs()]
            rows.append(' '.join(map(str, (*powers, len(terms), *terms))))
    return '\n'.join(rows) + '\n'


def _run_solver(executable, system, start, stop):
    result = subprocess.run([executable, str(start), str(stop)], input=system,
                            text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f'critical-point solver failed ({result.returncode}): {result.stderr.strip()}')
    rows = result.stdout.splitlines()
    if len(rows) != stop - start:
        raise RuntimeError(f'incomplete solver output on [{start}, {stop})')
    return [line.split() for line in rows]


def count(points, lines, seed=1, *, solver=None):
    """Dimension of the critical quotient at fixed positions, including multiplicities."""
    Q = sp.Matrix.hstack(*[qvec(*p) for p in points])
    system = _system(Q, lines, random.Random(seed), False)
    with (compiled_solver() if solver is None else nullcontext(solver)) as exe:
        row, = _run_solver(exe, system, 0, 1)
    if len(row) != 2 or row[0] != '0' or int(row[1]) <= 0:
        raise RuntimeError('invalid critical-point count')
    return int(row[1])


def random_line(n, rnd):
    """Positions with the last point on a line in (z, zb)."""
    pts = random_points(n, rnd); z, zb = pts[-1]
    # Preserve the two earlier draws in the archived random stream.
    rnd.randint(1, 5)
    rnd.randint(1, 4)
    slope = sp.Rational(rnd.randint(-5, 5), rnd.randint(1, 4))
    pts[-1] = (z + t, zb + slope*t)
    return sp.Matrix.hstack(*[qvec(*p) for p in pts]).applyfunc(sp.expand)


def _sample(job):
    exe, system, a, b = job
    out = {}
    for k, row in enumerate(_run_solver(exe, system, a, b), a):
        if row == [str(k), 'drop']:
            raise RuntimeError(f'uncertified quotient or noncyclic projection at t={k}')
        if len(row) < 3 or row[0] != str(k) or int(row[1]) != len(row) - 2:
            raise RuntimeError(f'invalid elimination polynomial at t={k}')
        coefficients = list(map(int, row[2:]))
        if any(c < 0 or c >= PRIME for c in coefficients):
            raise RuntimeError(f'invalid residue at t={k}')
        out[k] = coefficients  # leading monic coefficient omitted
    return out


# Residue products fit in int64. Divided differences use only nonzero inverses
# because the sample points are distinct modulo PRIME.
_INVERSE = np.array([0] + [pow(i, -1, PRIME) for i in range(1, PRIME)], dtype=np.int64)


def _interpolate(xs, vs):
    """Return M=prod(t-x) and the interpolant F, in ascending powers."""
    c = vs.copy()
    for j in range(1, len(xs)):
        c[j:] = (c[j:] - c[j-1:-1])*_INVERSE[(xs[j:] - xs[:-j]) % PRIME] % PRIME

    # Nested Newton evaluation, adjoining the same factor to M at each step.
    polys = np.zeros((2, len(xs)+1), dtype=np.int64)
    polys[0, 0] = 1
    for i, (x, y) in enumerate(zip(xs[::-1], c[::-1])):
        polys[:, 1:i+2] = (polys[:, :i+1] - x*polys[:, 1:i+2]) % PRIME
        polys[:, 0] = (-x*polys[:, 0] + [0, y]) % PRIME
    return polys[0], np.trim_zeros(polys[1], 'b')


def _evaluate(coeffs, x):
    """Horner evaluation in descending powers, for a scalar or vector x."""
    value = 0
    for c in coeffs:
        value = (value*x + c) % PRIME
    return value


def _denominator(job):
    """Recover a reduced rational function on distinct samples and return its monic denominator."""
    xs, vs = (np.array([int(v) % PRIME for v in row], dtype=np.int64) for row in job)
    if len(xs) != len(vs) or len(np.unique(xs)) != len(xs):
        raise ValueError('need one value for each distinct sample modulo the prime')
    # If two fits have both degrees <= D, their cross difference has degree <= 2D.
    bound = (len(xs) - 1 - EXTRA)//2
    if bound < 0:
        raise RuntimeError('too few full-degree samples for reconstruction')

    # Extended Euclidean algorithm. Each row satisfies r = a*M + s*F.
    r0, r1 = _interpolate(xs, vs)
    s0, s1 = np.zeros((2, len(xs)+1), dtype=np.int64)
    s1[0] = 1
    while len(r1) > bound+1:
        inv = _INVERSE[r1[-1]]
        while len(r0) >= len(r1):
            k = len(r0) - len(r1)
            factor = r0[-1]*inv % PRIME
            r0[k:] = (r0[k:] - factor*r1) % PRIME
            r0 = np.trim_zeros(r0, 'b')
            s0[k:] = (s0[k:] - factor*s1[:len(s0)-k]) % PRIME
        r0, r1 = r1, r0
        s0, s1 = s1, s0
    den = np.trim_zeros(s1, 'b')[::-1]
    if not len(den) or len(den) > bound+1:
        raise RuntimeError('insufficient samples or inconsistent rational data')

    # Euclidean row operations are invertible, so gcd(a,s)=1. Thus
    # gcd(r,s)=gcd(M,s), which is 1 exactly when s avoids every sample.
    b = _evaluate(den, xs)
    if np.any(b == 0):
        raise RuntimeError('rational reconstruction has a common factor, possibly a pole at a sample')
    failed = np.flatnonzero(_evaluate(r1[::-1], xs) != vs*b % PRIME)
    if len(failed):
        raise RuntimeError(f'rational reconstruction fails at t={xs[failed[0]]}')
    coeffs = den*_INVERSE[den[0]] % PRIME
    return np.where(coeffs > PRIME//2, coeffs - PRIME, coeffs).tolist()


def discriminant(n, lines, samples=500, seed=5, processes=4, *, solver=None):
    """Reconstruct the common denominator from fresh elimination samples on a line."""
    if not EXTRA < samples <= PRIME or processes < 1:
        raise ValueError(f'need {EXTRA+1} to {PRIME} samples and at least one process')
    rnd = random.Random(seed)
    Q = random_line(n, rnd)
    system = _system(Q, lines, rnd, True)
    step = max(1, samples//(8*processes))
    with (compiled_solver() if solver is None else nullcontext(solver)) as exe, Pool(processes) as pool:
        jobs = [(exe, system, a, min(a+step, samples+1)) for a in range(1, samples+1, step)]
        data = {k: v for part in pool.map(_sample, jobs, chunksize=1) for k, v in part.items()}
        if len(data) != samples:
            raise RuntimeError('incomplete sample set')
        # A certified special fibre can have a smaller dimension. Keep the
        # largest degree seen on this line, independently of the saved counts.
        d = max(map(len, data.values()))
        xs = sorted(k for k in data if len(data[k]) == d)
        print(f'   full-degree samples: {len(xs)}/{samples}, degree {d}', flush=True)
        dens = pool.map(_denominator, [(xs, [data[k][j] for k in xs]) for j in range(d)])
    # Many coefficients share a denominator. Start with a longest one.
    unique = sorted(set(map(tuple, dens)), key=len, reverse=True)
    den = sp.Poly(unique[0], t, modulus=PRIME)
    for f in unique[1:]:
        p = sp.Poly(f, t, modulus=PRIME)
        if not den.rem(p).is_zero:
            den = den.lcm(p)
    return d, den, Q


def candidates(Q, n, lines):
    """Defining functions on the line, by family."""
    lines = canonical_splits(n, lines)
    P = range(1, n+1); q = lambda i: Q[:, i-1]; sub = lambda I: itertools.combinations(sorted(I), 3)
    c = {}
    for i, j in itertools.combinations(P, 2):
        c['coincident points', f'{i}{j}'] = dot(q(i), q(j))
    for H in itertools.combinations(P, 4):
        c['wall', '%d%d%d%d' % H] = Q[:, [i-1 for i in H]].det()
    X = {T: circle(Q, T) for T in itertools.combinations(P, 3)}
    name = lambda *T: '|'.join(''.join(map(str, x)) for x in T)
    for I in lines:
        for A in sub(I):
            for B in sub(set(P) - set(I)):
                c['tangency', name(A, B)] = dot(X[A], X[A])*dot(X[B], X[B]) - dot(X[A], X[B])**2
    if len(lines) == 2:
        left, right = set(lines[0]), set(lines[1])
        # Orient the two compatible bipartitions toward disjoint outer sets.
        if right < left:
            left, right = right, left
        if left < right:
            right = set(P) - right
        elif left | right == set(P):
            left, right = set(P) - left, set(P) - right
        if left & right or left | right == set(P):
            raise ValueError('Need two distinct compatible propagator splits')
        middle = sorted(set(P) - left - right); lam = sp.Symbol('lam')
        for A in sub(left):
            for B in sub(right):
                for m in itertools.combinations(middle, 2):
                    E = [X[A] - dot(X[A], q(m[1]))/dot(q(m[0]), q(m[1]))*q(m[0]) - dot(X[A], q(m[0]))/dot(q(m[0]), q(m[1]))*q(m[1]),
                         X[B] - dot(X[B], q(m[1]))/dot(q(m[0]), q(m[1]))*q(m[0]) - dot(X[B], q(m[0]))/dot(q(m[0]), q(m[1]))*q(m[1])]
                    g = dot(q(m[0]), q(m[1])); E = [(g*e).applyfunc(sp.cancel) for e in E]
                    f = []
                    for T in (A, B):
                        h = lambda U, V: sp.expand(dot(U, X[T])*dot(V, X[T]) - dot(U, V)*dot(X[T], X[T]))
                        f.append((h(E[0], E[0]), 2*h(E[0], E[1]), h(E[1], E[1])))
                    (a1, b1, c1), (a2, b2, c2) = f
                    c['chain', name(A, m, B)] = (a1*c2 - a2*c1)**2 - (a1*b2 - a2*b1)*(b1*c2 - b2*c1)
                for m in middle:                              # P null and orthogonal to q_m, energies only in A and B
                    keep = [i-1 for i in A + B]; ker = []
                    for v in Q[:, keep].nullspace():
                        ker.append((v*sp.lcm([sp.fraction(sp.together(x))[1] for x in v])).applyfunc(sp.cancel))
                    PK = Q[:, keep[:3]]*(ker[0] + lam*ker[1])[:3, :]
                    c['complex three-point circle', name(A, (m,), B)] = sp.resultant(dot(PK, PK), dot(PK, q(m)), lam)
    return c


def identify(den, Q, n, lines, *, show_factor=False):
    """One row per irreducible factor, retaining all matching families and labels."""
    if den.degree() <= 0 or den.LC() != 1:
        raise ValueError('expected a monic nonconstant denominator')
    mod = lambda e: sp.Poly(sp.Poly(sp.numer(sp.together(sp.expand(e))), t).clear_denoms()[1].as_expr(), t, modulus=PRIME)
    c = {k: mod(v) for k, v in candidates(Q, n, lines).items() if sp.expand(v) != 0}
    out = []
    for f, m in den.factor_list()[1]:
        hits = [(family, label) for (family, label), v in c.items() if not v.is_zero and v.rem(f).is_zero]
        families = sorted({family for family, _ in hits})
        labels = ', '.join(label if len(families) == 1 else f'{family} {label}' for family, label in hits)
        if show_factor:
            labels = f'{f.as_expr()} -> {labels or "no match"}'
        out.append((' + '.join(families) or 'NOT IDENTIFIED', labels, f.degree(), m))
    return out


def report(n, lines, d, rows, details=True):
    print(f'n = {n}, propagators {lines}: {d} master integrals')
    degree = sum(deg*mult for _, _, deg, mult in rows)
    ambiguous = sum(', ' in labels for _, labels, _, _ in rows)
    print(f'   denominator degree {degree}, {len(rows)} distinct factors, {ambiguous} with multiple matches')
    for fam in sorted({r[0] for r in rows}):
        sel = [r for r in rows if r[0] == fam]
        print(f'   {fam}: {len(sel)}')
        if details or fam == 'NOT IDENTIFIED':
            for _, labels, deg, mult in sel:
                print(f'      {labels} (degree {deg}, multiplicity {mult})')
    sys.stdout.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Reconstruct one sampled denominator with the C++17 solver and list all matches.')
    parser.add_argument('n', type=int)
    parser.add_argument('propagators', help='e.g. "[(1,2,3),(6,7,8)]"')
    parser.add_argument('samples', nargs='?', type=int, default=500)
    args = parser.parse_args()
    try:
        lines = ast.literal_eval(args.propagators)
        if not isinstance(lines, (list, tuple)) or any(
            not isinstance(I, (list, tuple)) or not I or any(type(i) is not int or not 1 <= i <= args.n for i in I)
            or len(set(I)) != len(I) for I in lines
        ):
            parser.error('expected a list of propagators with distinct leg numbers in 1..n')
        if not 6 <= args.n <= 8 or len(lines) > 2:
            parser.error('the supplied solver covers 6 to 8 points and up to two propagators')
        d, den, Q = discriminant(args.n, lines, args.samples)
        rows = identify(den, Q, args.n, lines, show_factor=True)
        report(args.n, lines, d, rows)
        if any(row[0] == 'NOT IDENTIFIED' for row in rows):
            sys.exit('unmatched denominator factor')
    except (OSError, ValueError, SyntaxError, RuntimeError) as exc:
        sys.exit(f'calculation failed: {exc}')
