# Landau singularities of celestial amplitudes

**Yang Li** · Ancillary code and data

This repository accompanies the paper *Landau singularities of celestial amplitudes*. It contains Python routines for constructing Landau networks, evaluating celestial energy integrals and comparing their singular terms with the analytic predictions. It also includes finite-field data and a [note on Euler characteristics](notes/euler_characteristics.pdf).

**[Equation-by-equation reproduction guide](REPRODUCING.md)** · [Printable guide](notes/Reproduction-Guide.pdf) · [Reference output](output.txt)

The guide maps the paper’s equations to commands, inputs, normalizations, tolerances and expected results. It includes a worked six-point cut and a derivation of the finite-field calculation.

The standard checks use Python and the three packages in `requirements.txt`. To reproduce the seven sampled denominators and ten counts directly from the critical equations, see [Finite-field calculations](#finite-field-calculations). This additional step requires a C++17 compiler. The solver source is included.

## Quick start

Run these commands from the folder containing `run_all.py` (the repository root or the arXiv `anc/` directory). The reference calculation used Python 3.14.7. The [requirements](requirements.txt) pin the three packages used in that run.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python networks.py
python run_all.py
```

On Windows, create the environment with `py -3.14 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`. Then run the last three commands above.

The network example counts 70 walls, 280 tangencies and 280 chains at eight points. It moves a particle onto each of three sample networks and tests the signs at the pinch. The last example has a negative Schwinger parameter, so `kinematically allowed: False` is expected. The `present` key checks the sign condition only. A singular term requires a surviving coefficient after summing all contributions. The solver covers regular walls, tangencies and chains through three circles, with finite external coordinates. It reports contacts within $10^{-11}$ radians of the south pole as `np.inf`.

The standard suite runs six checks and ends with `all checks passed` on success. See [reference output](output.txt) for a complete run. Timings and final digits may vary. To run only the wall and chain checks, use `python run_all.py walls chain`.

SciPy is optional. The reference run uses the routines in [numerics.py](numerics.py) with NumPy and mpmath. If SciPy is installed, the code uses its special functions and solvers. The suite also passed with SciPy 1.18.1.

## Modules

| File | Contents | Paper |
|---|---|---|
| [`numerics.py`](numerics.py) | scalar functions, root finding and linear programming via SciPy or, for these tests, mpmath, bisection and enumeration of polytope vertices | numerical checks |
| [`kinematics.py`](kinematics.py) | null vectors, circles | sections 2.1, 3.1 |
| [`networks.py`](networks.py) | enumeration of walls, tangencies and chains, their defining functions, pinch data and kinematic sign test | sections 3.1.3, 3.1.4, 3.3.3 |
| [`coefficients.py`](coefficients.py) | exponents and coefficients of the singular terms | sections 3.3.1, 3.3.2, appendix B |
| [`amplitudes.py`](amplitudes.py) | scalar, $\phi^3$, gluon and graviton tree amplitudes, soft factors and residues | section 3.3.4 |
| [`line_integral.py`](line_integral.py) | energy integral at six points with the $+i0$ contour | section 2.2 |
| [`chain_integral.py`](chain_integral.py) | energy integral of $1/(s_{123}s_{678})$ at eight points | section 3.3.2, appendix B |
| [`collinear_integral.py`](collinear_integral.py) | energy integral at eight points with two collinear internal lines, for scalars and gluons | section 3.3.2, appendix B |
| [`euler.py`](euler.py) | critical-point counts and tests for Euler-discriminant factors | section 3.2.4 |
| [`critical_points.cpp`](critical_points.cpp) | exact quotient dimensions and projected polynomials over $\mathbb F_{32003}$ | section 3.2.4 and Euler note, section 3 |
| [`notes/euler_characteristics.pdf`](notes/euler_characteristics.pdf) | derivation for one propagator, table of the seven seeds | section 3.2.4 |
| [`data/`](data/) | numbers of critical points for ten seeds, reconstructed denominators on one-parameter slices for seven seeds | section 3.2.4 |

## Checks

| File | Comparison |
|---|---|
| [`checks/check_walls.py`](checks/check_walls.py) | At six points, both one-sided coefficients at a wall for contact scalars, $\phi^3$, MHV and NMHV gluons (also with two colour-adjacent soft gluons of opposite helicity) and NMHV gravitons |
| [`checks/check_tangency.py`](checks/check_tangency.py) | At six points, the coefficient of $\lvert D\rvert^{-1/2}$ on both sides, and the cut as a sum over the two common points of the circles, for scalar exchange, NMHV gluons and NMHV gravitons |
| [`checks/check_chain.py`](checks/check_chain.py) | At eight points, the signed logarithmic coefficient and jump at $\Delta_i=5$, omitting a common Jacobian, and their absence for mixed multiplier signs |
| [`checks/check_collinear.py`](checks/check_collinear.py) | At eight points, the additional wall term $1/\lvert D\rvert$ for scalars and the jump for gluons, with two cases without a jump |
| [`checks/check_channel_sums.py`](checks/check_channel_sums.py) | 186 signed character and rank checks for one soft monomial (section 5.1) |
| [`checks/check_counts.py`](checks/check_counts.py) | critical-point counts for ten seeds and candidate matches for every observed denominator factor for seven of them |

The eight-point gluon calculation multiplies the full amplitude by $\prod_I s_I/(s_I+2i)$ over ten spectator channels. Both the recursive and independent Parke–Taylor predictions use this same factor. The jump depends on the smearing. Neither the unsmeared limit nor the graviton collinear coefficient is tested here.

## Finite-field calculations

The default suite compares ten stored critical-point counts with the expected values. It factors the seven stored denominators over $\mathbb{F}_{32003}$ and matches the factors to candidate loci. In the code and data, *discriminant* denotes the reconstructed denominator on a sampled line. A factor may match several candidates. These samples do not determine the full Euler discriminant.

Use `python checks/check_counts.py --details` to see every factor and all matches. The standard check validates the data files before factorization. It also checks that the order of two propagators and the choice of side for each split give the same canonical labels.

### Recompute from the critical equations

Install a C++17 compiler with GCC or Clang command-line options. The program looks for `c++`, `g++` or `clang++` on the path. To select a compiler, set the environment variable `CXX` to the executable name or path without flags. Python compiles [critical_points.cpp](critical_points.cpp) in a temporary directory and removes the build on exit. The calculation uses four worker processes. No external computer algebra system is required.

```bash
python checks/check_counts.py --recompute
```

Compare with [the full recomputation output](output-recompute.txt). The last two lines should read

```text
Recomputed 10 counts and all 1449 coefficients from the critical equations.
Checked 10 counts and 7 slices. All 455 factors matched.
```

The solver receives polynomial equations and a linear projection for each line. It determines the quotient dimension by reducing monomials and checking their multiplication matrices. Of 5,900 samples, 5,873 have the maximal degree on their line. The other 27 yield certified lower dimensions. An uncertified quotient or a noncyclic projection stops the calculation. The reconstruction uses every maximal-degree sample. The Python checker compares the resulting counts and monic denominators with the files in `data/`. The solver never receives the reference dimensions or coefficients.

### Inspect one slice

The individual commands work without `data/`. To inspect an individual seven-point example with propagator $1/s_{123}$, run

```bash
python euler.py 7 "[(1,2,3)]" 400
```

The remaining commands list the candidate matches for the three eight-point slices. The last argument gives the number of samples. The supplied solver is designed for the six- to eight-point seeds in this paper with at most two propagators.

```bash
python euler.py 8 "[(1,2,3,4)]" 1500
python euler.py 8 "[(1,2,3),(6,7,8)]" 1500
python euler.py 8 "[(1,2,3),(1,2,3,4)]" 1500
```

## Citation

If you use the scripts or data, please cite Yang Li, *Landau singularities of celestial amplitudes*, and record the release tag or commit hash you used. [Citation metadata](CITATION.cff) is included.
