"""Sums over channels (section 5.1): one soft monomial at nonresonant weights.

For r particles off the circle, the matrix with entries sin(pi b_-) prod_{odd s} g_s eps_s gives the coefficient of
|D_H|^e for each choice of the sides of the r particles. Compare signed eigenvalues on the character basis, including the overall
factor in the conventions of the matrix below. The samples do not test sums of monomials."""
import sys
from itertools import combinations, product
import numpy as np


def matrix(b, even=()):
    C = np.array(list(product([1, -1], repeat=len(b))))
    signs = C[:, None, :] * C[None, :, :]
    odd = [s for s in range(len(b)) if s not in even]
    angle = np.sum((signs < 0)*np.asarray(b), axis=2)
    return np.sin(np.pi*angle)*np.prod(signs[:, :, odd], axis=2)


def eigenvalues(b, even=()):
    r = range(len(b)); a = sum(b); out = []
    for k in range(len(b) + 1):
        for T in combinations(r, k):
            T = set(T) ^ set(even)
            out.append(2**len(b)*np.prod([np.cos(np.pi*b[s]/2) if s in T else np.sin(np.pi*b[s]/2) for s in r])
                       * np.sin(np.pi*(a - len(b) + len(T))/2))
    return out


def main():
    ok = True
    total = 0
    for r in range(1, 6):
        signs = np.array(list(product([1, -1], repeat=r)))
        subsets = [t for k in range(r+1) for t in combinations(range(r), k)]
        characters = np.column_stack([np.prod(signs[:, t], axis=1) for t in subsets])
        b = np.array([.37, -.59, .79, .41, -.31])[:r]
        worst, smallest = 0., np.inf
        for weights in (b, b + .25j*b[::-1], 1j*b):
            for even in subsets:
                M = matrix(weights, even)
                lam = np.asarray(eigenvalues(weights, even))
                # Symmetric difference with the even subset exchanges sine and cosine.
                residual = np.linalg.norm(M @ characters - characters*lam) / np.linalg.norm(characters*lam)
                least = np.min(np.abs(lam))
                ok &= residual < 1e-12 and least > 1e-10 and np.linalg.matrix_rank(M) == 2**r
                worst, smallest = max(worst, residual), min(smallest, least)
                total += 1
        print(f'soft legs = {r}, {3*len(subsets)} cases: largest relative residual {worst:.2e}, smallest |eigenvalue| {smallest:.2e}')
    print(f'{total} signed character tests')
    return ok and total == 186


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
