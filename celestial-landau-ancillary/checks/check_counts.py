"""Check ten counts and all seven sampled denominators (section 3.2.4 and the Euler note).

The default check uses NumPy and SymPy. Use --details for all factor matches or
--recompute to calculate every count and every denominator coefficient from
the critical equations with the bundled C++17 solver, including the eight-point cases.
"""
import argparse
import hashlib
import json
import random
import sys
from contextlib import nullcontext
from itertools import product
from math import comb
from multiprocessing import Pool
from pathlib import Path

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from euler import PRIME, canonical_splits, compiled_solver, count, discriminant, identify, masters_one_line, random_line, random_points, report, t

DATA = ROOT / 'data'
A, B, C, D = (1, 2, 3), (1, 2, 3, 4), (5, 6, 7), (6, 7, 8)
COUNTS = {(n, ()): comb(n-2, 3) for n in (6, 7, 8)}
COUNTS.update({(n, (tuple(range(1, a+1)),)): masters_one_line(a, n-a)
               for n in (6, 7, 8) for a in range(3, n//2 + 1)})
COUNTS.update({(7, (A, C)): 30, (8, (A, D)): 86, (8, (A, B)): 88})

# (n, propagators), degree, distinct factors, sample count, SHA-256 of the
# comma-separated decimal residues in descending order, without whitespace.
SEED = 5
SLICES = {
    'n6_s123.json': ((6, (A,)), 36, 21, 200,
                     '09ade10f70ca6e61d7fa6c1da04d0e280b627d737fa373ff851ab39aa4cd6e73'),
    'n7_contact.json': ((7, ()), 40, 30, 200,
                        '4888c5d014bbcf061300ed36f5a83875409609316e4ebc95602679528f827bc6'),
    'n7_s123.json': ((7, (A,)), 94, 41, 400,
                     'bb50e9af7eaa1e99ca6cfffcbc6d07a29d4e010712cfe995698583d5e467f45e'),
    'n7_s123_s567.json': ((7, (A, C)), 164, 53, 600,
                          '0f800d43c038cba8530af9102d0cfb4afe0f19646bd78df05123a41fb69dfcaf'),
    'n8_s1234.json': ((8, (B,)), 238, 92, 1500,
                      '11694c31d13d98f3818182b35f6e1ebda0f5f204f0a6e1277c43915dd23b35c7'),
    'n8_s123_s1234.json': ((8, (A, B)), 466, 108, 1500,
                           'b9c57a22b66986da1d5b477192d2fd0b8909138db986178ad07fa4350e6a5819'),
    'n8_s123_s678.json': ((8, (A, D)), 404, 110, 1500,
                          'faf1e1fdc258dff04fd836d1cc13241830a44c91b73a9eaa287d26cc6f72c865'),
}


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique_object)
    except ValueError as exc:
        raise ValueError(f'{path.name}: {exc}') from exc


def key(row):
    n, lines = row['n'], row['propagators']
    if type(n) is not int or not isinstance(lines, list) or any(
        not isinstance(line, list) or any(type(i) is not int for i in line) for line in lines
    ):
        raise ValueError('invalid n or propagator labels')
    return n, tuple(map(tuple, lines))


def load_tables():
    files = {path.name for path in DATA.glob('*.json')}
    expected = {'counts.json', *SLICES}
    if files != expected:
        raise ValueError(f'data/: missing {sorted(expected-files)}, unexpected {sorted(files-expected)}')
    table = read_json(DATA / 'counts.json')
    if not isinstance(table, list) or len(table) != len(COUNTS):
        raise ValueError('counts.json: expected ten rows')
    counts = {}
    for row in table:
        case, value = key(row), row['critical_points']
        if case in counts or type(value) is not int or value != COUNTS.get(case):
            raise ValueError(f'counts.json: duplicate or incorrect entry {row}')
        counts[case] = value
    slices = {}
    for name, (case, degree, _, _, digest) in SLICES.items():
        row = read_json(DATA / name)
        if (key(row) != case or type(row['seed']) is not int or row['seed'] != SEED
                or type(row['masters']) is not int or row['masters'] != counts[case]):
            raise ValueError(f'{name}: unexpected n, propagators, seed or master count')
        coeffs = row['discriminant_mod_32003']
        if (not isinstance(coeffs, list) or len(coeffs) != degree+1 or coeffs[0] != 1
                or any(type(c) is not int or not 0 <= c < PRIME for c in coeffs)):
            raise ValueError(f'{name}: expected monic degree {degree} polynomial in canonical residues')
        encoded = ','.join(map(str, coeffs)).encode('ascii')
        if hashlib.sha256(encoded).hexdigest() != digest:
            raise ValueError(f'{name}: coefficient checksum mismatch')
        slices[name] = coeffs
    return counts, slices


def job(args):
    case, solver = args
    n, lines = case
    return count(random_points(n, random.Random(3)), lines, solver=solver)


def stored(item):
    name, coeffs = item
    (n, lines), degree, factors, _, _ = SLICES[name]
    den = sp.Poly(coeffs, t, modulus=PRIME)
    Q = random_line(n, random.Random(SEED))
    rows = identify(den, Q, n, lines, show_factor=True)
    if len(lines) == 2:
        # Exchanging the lines or reversing either split must preserve the chosen chart.
        legs = set(range(1, n+1))
        pairs = [(line, tuple(sorted(legs - set(line)))) for line in lines]
        for variant in product(*pairs):
            for order in (variant, variant[::-1]):
                if canonical_splits(n, order) != lines:
                    raise ValueError(f'{name}: inconsistent propagator convention for {order}')
        if lines == (A, B):
            for variant in ((B, A), ((5, 6, 7, 8), A)):
                if identify(den, Q, n, variant, show_factor=True) != rows:
                    raise ValueError(f'{name}: factor matches depend on the chosen propagator representatives')
    if len(rows) != factors or sum(deg*mult for _, _, deg, mult in rows) != degree:
        raise ValueError(f'{name}: expected {factors} distinct factors, total degree {degree}')
    return rows


def check(recompute=False, details=False):
    counts, slices = load_tables()
    with (compiled_solver() if recompute else nullcontext(None)) as solver:
        _check(counts, slices, details, solver)


def _check(counts, slices, details, solver):
    recompute = solver is not None
    with Pool(4) as pool:
        if recompute:
            results = pool.map(job, [(case, solver) for case in COUNTS], chunksize=1)
        else:
            results = [counts[k] for k in COUNTS]
        for case, result in zip(COUNTS, results, strict=True):
            n, lines = case
            print(f'n = {n}, propagators {list(lines)}: {result} critical points, expected {COUNTS[case]}')
            if result != counts[case]:
                raise ValueError(f'{case}: recomputed count differs from counts.json')
        print()
        total = 0
        for name, rows in zip(slices, pool.map(stored, slices.items()), strict=True):
            (n, lines) = SLICES[name][0]
            report(n, list(lines), counts[n, lines], rows, details=details)
            if any(family == 'NOT IDENTIFIED' for family, *_ in rows):
                raise ValueError(f'{name}: unmatched denominator factor')
            total += len(rows)
    if recompute:
        for name, coeffs in slices.items():
            case, _, _, samples, _ = SLICES[name]
            n, lines = case
            print(f'Recomputing {name} with {samples} samples', flush=True)
            d, den, _ = discriminant(n, lines, samples, seed=SEED, solver=solver)
            if d != counts[case] or [int(c) % PRIME for c in den.all_coeffs()] != coeffs:
                raise ValueError(f'{name}: recomputed degree in w or denominator coefficients differ')
            print(f'   matched {d} masters and all {len(coeffs)} coefficients')
        ncoeffs = sum(map(len, slices.values()))
        print(f'Recomputed {len(counts)} counts and all {ncoeffs} coefficients from the critical equations.')
    print(f'Checked {len(counts)} counts and {len(slices)} slices. All {total} factors matched.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recompute', action='store_true', help='recompute all ten counts and seven slices with the C++17 solver')
    parser.add_argument('--details', action='store_true', help='list every irreducible factor and its candidate matches')
    args = parser.parse_args()
    try:
        check(args.recompute, args.details)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f'counts check failed: {exc}', file=sys.stderr)
        return False
    return True


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
