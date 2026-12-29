# Reproducing the ancillary calculations

## 1. Conventions and Landau networks

Run the commands from the folder containing `run_all.py` in a fresh Python 3.14 environment. The README gives activation commands. The reference run uses NumPy, SymPy and mpmath. SciPy is optional. Only the fresh calculation in sections 5 and 6 of this guide requires a C++17 compiler. The standard checks use Python alone.

~~~bash
python -m pip install -r requirements.txt
python networks.py
python run_all.py
~~~

The demonstration enumerates networks and solves for their kinematic data. The last command runs six named checks and returns a nonzero status on failure. Compare the values with `output.txt`. Last digits and the overall sign of a null vector can vary. Equation numbers refer to *Landau singularities of celestial amplitudes*. The Euler note has its own numbering.

### Eqs. (2.1)–(2.6) and (2.15) — energies and measure

`kinematics.py` constructs null vectors with the mostly-plus metric. Propagator labels start at 1. Array indices start at 0. With all momenta outgoing, $\sigma_i=\varepsilon_i\omega_i$ and $s_I=-(\sum_{i\in I}\sigma_i q_i)^2$. The projective amplitude omits the scale delta function. For a homogeneous tree of degree $d$ the physical weight sum is $4-d$.

At six points `line_integral.energy_line` chooses orthonormal vectors $k_0,k_1$ spanning $\ker Q$, with $k_0$ in the chosen channel. Insert $\sigma=k_0+w k_1$ and integrate with measure $dw/\sqrt{\det(QQ^T)}$. The inequalities $\varepsilon_i\sigma_i>0$ fix the interval. `amplitude6` returns zero for an empty channel and deforms the contour around propagator poles according to their prescriptions.

### Eqs. (2.11), (3.5), (3.8), (3.17) and (3.18) — locating a pinch

`networks.D_wall` takes the determinant of four columns. `D_tangency` uses the Gram determinant of the two circle normals. `D_chain` eliminates the two coordinates of the middle circle from its two quadratic tangency conditions. At eight points `all_networks(8)` gives 70 walls, 280 tangencies and 280 chains. The routines cover up to three circles.

`move_onto` finds interior grid zeros and sign changes. It can miss a double root between samples or several crossings in one interval. Check the residual and regularity of the branch before calling `pinch`. The key `present` means the Schwinger parameters admit positive signs. An amplitude can still vanish through a zero residue or cancellation. The last example has opposite multiplier signs.

### Appendix B — an intersection at infinity

The two parallel lines through $(-1,0,1)$ and $(-1+i,i,1+i)$ meet at infinity. For the null difference $L$ of oriented unit normals, `pinch` uses the ray $L/L^0$. The signed energies are proportional to $(1,-2,1,-1,2,-1)$. The code reports `np.inf` within $10^{-11}$ radians of the south pole. The tangency check also sends one contact of a chain to infinity while keeping the second finite.

### Scope of the checks

The examples test local coefficients and cuts at specified kinematics. Section 4.3 gives an analytic uniqueness argument. The code does not reconstruct an arbitrary tree from the wall data. The examples also exclude loop integrals and networks with more than three circles.

## 2. Six-point walls and tangencies

~~~bash
python run_all.py walls tangency
~~~

### Eqs. (1.3), (3.58), (3.60) and (3.61) — crossing a wall

In `checks/check_walls.py` the first four angles are $(0.3,1.7,3.4,5.0)$ radians. Move $z_4=(1+u)e^{5i}$ through the unit circle in channel $(+,-,+,-,-,-)$. The two choices `SAME` and `OPPOSITE` fix the sides of legs 5 and 6. The code adjusts one hard weight to enforce the physical sum. The soft rescaling predicts

$$
e=\Delta_5+\Delta_6+d_S-1.
$$

The powers are inputs to the fits. They are $-0.4$ for the contact scalar, $1.3$ for the cubic scalar and $1.4$ for the gluons and gravitons in these examples. `fit` samples 14 values of $|u|$ from 0.001 to 0.06 per side and uses the signed determinant $D$ as the fit variable.

### Eqs. (3.66), (3.67) and (B.2) — isolating the coefficient

Equal signs of $\varepsilon_4\varepsilon_s\gamma_s$ close one branch by (3.58). Check that all its integral values vanish, then extrapolate the open branch of $\tilde{\mathcal A}/|D|^e$ with a degree-five polynomial. For opposite signs the fit uses a common degree-six background and a separate degree-four singular prefactor on each side.

`wall_coefficient` evaluates the gamma functions for a monomial. For adjacent opposite-helicity gluons and the cubic scalar, `double_soft_integral` estimates the leading rescaled amplitude by $2F(10^{-4})-F(2\times10^{-4})$ and omits normalized endpoint distances at most $10^{-6}$. The cubic result is $c^+=0$, $c^-\simeq3.60343\times10^{-7}$.

Each error must be less than $0.005\max(|c^+|,|c^-|)$ using the predictions. The graviton check applies the same bound to the spread between KLT permutations 123456 and 561234 at energy cutoffs $10^{-8}$ and $10^{-9}$. The other cutoffs are zero for the contact scalar and $10^{-10}$ for the remaining wall tests.

### Eqs. (2.19), (2.21) and (3.71) — the tangency phase

`checks/check_tangency.py` uses circles of radii 1 and 0.85 separated by $1.85+h$. Use 12 logarithmically spaced values of $|h|$ from 0.001 to 0.05 on each side. Completing the square gives a double pole in the energy coordinate at $h=0$. Extract the coefficient of $|D|^{-1/2}$ and compare it with $\pi R_I\prod_i|\sigma_i|^{\Delta_i-1}$ times $-i$ for crossing and $-1$ for disjoint circles. Relative errors must be below $10^{-3}$.

### Eqs. (4.1), (4.6) and (4.13) — a worked cut

Set $h=-0.15$ and reverse only the prescription of $s_{123}$. Half the difference of the two integrals equals the sum over the two intersections $z_\pm=x\pm i\sqrt{1-x^2}$ with $a=1.7$ and $x=(1+a^2-0.85^2)/(2a)$. Solve the two triples at unit internal energy, check the same external channel $(+,-,+,+,-,-)$ at both intersections up to overall reversal, then multiply the weighted residues by $-i\pi/(2\sqrt D)$. The two scalar contributions sum to $-0.00543083i-0.01000463i=-0.01543546i$. Scalar, gluon and graviton cuts must each agree to relative error below $10^{-5}$.

## 3. The eight-point chain

~~~bash
python run_all.py chain
~~~

### Eqs. (3.5), (3.18) and (3.38) — the stationary point

Use the two sets of coordinates in `POINTS` in `checks/check_chain.py`. The chain has triples 123 and 678 and middle marks 45. Move leg 5 along $e^{0.7i}$ until the two quadratic conditions have a common root. In the middle-circle basis the cross product of the two rows of coefficients is proportional to $(t_1^2,t_1t_2,t_2^2)$. Taking the larger adjacent pair avoids a vanishing chart at either projective axis.

`pinch` determines energies up to a common scale. `ChainIntegral` sets $\sum_i|\sigma_i|=1$ and solves for the stationary point of

$$
\Psi=\alpha s_{123}+(1-\alpha)s_{678},\qquad
\alpha_*=\frac{\beta_1}{\beta_1+\beta_2}.
$$

The interior example gives $\alpha_*=0.13622584$. The example with a negative multiplier has $\alpha_*=-1.08801854$ outside the integration interval. Check both ratios to $10^{-8}$ and $|\Psi_*|<10^{-10}$ at the network. Both examples use $\Delta_i=5$, off the physical weight plane. Both sides omit the same momentum-constraint Jacobian.

### Eqs. (3.73), (3.74), (B.4) and (B.5) — sign and magnitude

For $V=3$ the Hessian has four variables, three energy coordinates and one parameter. Count the negative eigenvalues and check that all eigenvalue magnitudes exceed $10^{-8}$. For the interior point the count is three, so the coefficient of $\log(\Psi_*+i0)$ is

$$
C=-(2\pi)^2(-i)^3\frac{\rho_*}{\sqrt{|\det\mathcal H|}}
\simeq -1.88066344\times10^{-31} i .
$$

To check the determinant independently, restrict the two quadratic forms to the three energy directions. Let $g$ be the gradient of their difference and $H_\perp$ the Hessian of their weighted sum on $g^\perp$. Then $|\det\mathcal H|=\lVert g\rVert^2|\det H_\perp|$. The signed coefficient must agree with the reference to relative error below $10^{-8}$. The exterior stationary point has two negative eigenvalues. Its formal magnitude only sets the comparison scale.

### Section 3.3.3 — testing the logarithm and its absence

Move leg 5 by $te^{0.7i}$ with six values of $|t|$ from $10^{-5}$ to $4\times10^{-4}$ on each side. Fit the deformed integrals on each side to a linear background plus $(c+c't)\log|\Psi_*|$. Divide by the formal magnitude. For the interior example the log coefficient should be $-i$ on both sides. The constant on the negative-$\Psi_*$ side minus the positive-side constant should be $\pi$, since $\log(\Psi_*+i0)$ acquires $i\pi$. For the exterior example both targets are zero.

The normalized tolerances are 0.02 for the complex log coefficient and 0.1 for the jump. The reference interior jump is about $3.1486-0.0029i$.

## 4. Collinear contributions and channel sums

~~~bash
python run_all.py collinear channel_sums
~~~

### Eqs. (3.76), (3.77) and (B.12)–(B.14) — the scalar pole

Use `GEO` and `SCALAR` in `checks/check_collinear.py`. Put legs 1 through 3 on the imaginary axis, take $z_8=t$ real and set $\sigma_8=1$. At the wall solve $\sum_{i\in A}u_iq_i=\sum_{i\in B}u_iq_i=-q_8$ for $A=123$ and $B=4567$. In `Configuration.scalar_term` the hard factors use these wall values. Here $D_{1238}\simeq289.28005546\,t$, so positive $t$ gives positive $D_{1238}$.

In (B.12)–(B.14) set $\delta=2|t|$, $k_\perp=k$ and $k_-=2\beta+8xt^2$. Integrate $1/(s_{123}s_{4567})$ with $+i0$ on both propagators. Divide by the term in (B.14), including its beta function and both absolute determinant factors. The two ratios at $|t|=0.004,0.001$ use quadrature orders $(14,40,28)$ in $(x,k,\beta)$. Extrapolate each side separately. The two limits, about 1.0002 and 0.9998, must be within 0.02 of unity.

### Eq. (3.77) — the gluon jump

Use colour order 12384567 and the complex weights in `GLUON`. In this test the full amplitude and both predictions include the same finite multiplier

$$
\prod_{I}\frac{s_I}{s_I+2i},\qquad
I\in\{238,384,845,456,567,671,712,2384,3845,8456\}.
$$

This multiplies even terms regular in a given spectator channel. The jump depends on this choice. The calculation holds the smearing fixed throughout. It does not test the unsmeared limit or the graviton term.

Subtract the negative-side integral from the positive-side integral at $|t|=0.002,0.0005$, with orders $(10,32,24)$. Extrapolate $J_0=(4J_{\rm small}-J_{\rm large})/3$. The recursive prediction uses the odd part of $s_A s_B\mathcal M$ at $\beta=k=0$, step 0.001 and 40 nodes in $x$. Independently, `parke_taylor_jumps` uses four- and five-point trees, the cubic vertex and 80 nodes. Its nonzero values are approximately $(8.0424-0.4572i)10^{-21}$ and $(-2.3559+0.4990i)10^{-20}$.

Require 1% agreement between the integral and each prediction, and $2\times10^{-4}$ relative agreement between predictions. For MHV and the NMHV case with vanishing vertex A, both the integral jump and the recursive prediction must be below $10^{-3}$ of the first reference magnitude.

### Eqs. (5.8)–(5.10) — the signed spectrum

`checks/check_channel_sums.py` takes all parity subsets $E$ of one through five soft legs. For each character $T$ use $T\mathbin{\triangle}E$ in (5.10) and include $2^r$ in the code convention. Test $MV=V\,\mathrm{diag}(\lambda)$ on the character matrix $V$. Across 186 nonresonant real, complex and imaginary cases require full rank, $\min|\lambda|>10^{-10}$ and a relative Frobenius residual below $10^{-12}$. This tests one soft monomial at a time.

## 5. Exact checks on the sampled slices

### Section 3.2.4 and the Euler note — checking the archived data

~~~bash
python run_all.py counts
python checks/check_counts.py --details
~~~

`checks/check_counts.py` requires all eight JSON files in `data/`. It compares the ten stored critical-point counts with the contact formula, the one-propagator formula and the three two-propagator reference values. In the order of `counts.json` they are $4,10,20,6,19,44,56,30,86,88$. For one split of sizes $a,b$ the Euler note gives

$$
|\chi|=(a-1)\binom b3+(b-1)\binom a3+2\binom a3\binom b3 .
$$

For each slice the checker verifies its labels, random seed, master count, polynomial degree, coefficient checksum and monic normalization. Represent a split by its smaller side, breaking ties lexicographically, and sort the propagators. Factor the denominator modulo 32003 and divide the candidate polynomials by each irreducible factor. A zero remainder gives a match. The detailed command prints all matching families and labels.

| External legs | Propagators | Degree | Factors | Multiple labels | Full / total |
|---|---|---|---|---|---|
| 6 | 123 | 36 | 21 | 0 | 200 / 200 |
| 7 | contact | 40 | 30 | 0 | 200 / 200 |
| 7 | 123 | 94 | 41 | 1 | 399 / 400 |
| 7 | 123, 567 | 164 | 53 | 2 | 599 / 600 |
| 8 | 1234 | 238 | 92 | 6 | 1492 / 1500 |
| 8 | 123, 1234 | 466 | 108 | 6 | 1491 / 1500 |
| 8 | 123, 678 | 404 | 110 | 7 | 1492 / 1500 |

Count distinct factors once within each file. All 455 match, 22 have multiple labels and 11 have multiple families. For example, $t+7857$ on the eight-point 1234 slice matches both wall 2368 and tangency $234\mid568$. The candidate list includes complex three-point circles. The match is a statement about these slices. It proves neither completeness nor a physical pinch.

### Recomputing all seven denominators

With a C++17 compiler on the path, run the first command to compare all ten counts and every denominator coefficient. The second command computes one slice directly and lists its factor matches. Both commands compile `critical_points.cpp` in a temporary directory. Set `CXX` to the path of a GCC or Clang C++ compiler if needed.

~~~bash
python checks/check_counts.py --recompute
python euler.py 8 "[(1,2,3),(6,7,8)]" 1500
~~~

The last column gives the number of projections of maximal degree divided by the number requested. The solver evaluated all 5,900 samples. Of these, 27 gave smaller dimensions and 5,873 entered the reconstruction. The full run should report 10 counts and 1,449 matching coefficients including the seven leading ones. Compare with `output-recompute.txt`.

## 6. From critical equations to denominators

### Euler note, eqs. (17) and (18) — choosing coordinates

`euler.py` uses independent $z,\bar z$ over $\mathbb F_{32003}$. For the counts it uses seed 3 for positions and 1 for exponents. For each slice, seed 5 fixes the line, exponents and linear projection $w$. The last point moves by $(t,ct)$ with $t=1,\ldots,N_{\rm total}$. The code uses the bilinear form of (17) and reverses the sign of the multiplier $y$ in (18). With $P_K=\sum_{i\in K}\sigma_iq_i$ the corresponding conventions are

$$
S_K=P_K\cdot P_K=\tfrac12 s_K^{\rm paper},\qquad u_K S_K=1,\qquad
\sum_i\nu_i+2\sum_K\nu_K=0.
$$

Set $\sigma_n=1$. Multiply the stationary equation for leg $i$ by $\sigma_i$ to obtain

$$
0=\nu_i-\sigma_i\,y\cdot q_i+2\sigma_i\sum_{K\ni i}\nu_K u_K\, q_i\cdot P_K .
$$

The first four columns of $Q$ are invertible for these seeds. Use $Q\sigma=0$ to eliminate the first four energies, then the last stationary equation to eliminate one component of $y$. The program sends only the reduced equations and, for the slices, the projection to the C++ solver.

### Checking the quotient dimension

`critical_points.cpp` row-reduces polynomial relations and their multiples in a graded monomial basis. It raises the degree bound from three up to six for counts or five for slices. Let $B$ be the list of unpivoted monomials. If every product of an element of $B$ with a variable reduces into the span of $B$, then $B$ spans the quotient.

For independence, form the multiplication matrices $M_i$. The solver checks that they commute, that every input polynomial annihilates the vector for $1$, and that applying the monomials in $B$ to this vector yields the coordinate basis. An additional relation among these monomials would give the same relation among the coordinate vectors. Thus the quotient has dimension $d=|B|$, counting multiplicities.

### Reconstructing the monic polynomial and its denominator

For each sampled $t$, reduce $1,w,\ldots,w^d$. The first $d$ vectors must be independent. Expressing the last in this basis gives the monic polynomial of $w$. An uncertified quotient or a dependent set of the first $d$ vectors stops the run. A certified fibre of smaller dimension is excluded from the fit.

For $N$ samples of maximal degree, interpolate each coefficient separately. Use the extended Euclidean algorithm with $\prod_j(t-t_j)$ to recover a numerator and denominator of degree at most $\lfloor(N-11)/2\rfloor$ each. Two such fits must agree since their cross difference has degree less than $N$. Check coprimality, absence of poles and equality at all $N$ points. Take the monic least common multiple of the denominators and compare every coefficient with the archive.
