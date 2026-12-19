# Generic Dirichlet spectral rigidity for degree-ten perturbations of the disk

**Peiwei Wu and Qian Peng** · Preprint and verification bundle **v1.1.0** · December 19, 2026  
Correspondence: Qian Peng, `qianpeng@student.unimelb.edu.au`

## Result

Write the boundary in polar coordinates as `r = 1 + e f(θ)`. The real profile has only harmonics 2 through 10, with both sine and cosine coefficients free. The theorem concerns an open dense set of full Lebesgue measure in this 18-dimensional profile space. For each such fixed profile, every sufficiently small positive amplitude gives a drum determined up to Euclidean isometry, including reflection, by its Dirichlet spectrum among bounded real-analytic strictly convex planar domains.

The reference is the **exact** graph, not an arbitrary family with the same first variation. No symmetry, length simplicity, common analyticity radius or deformation connecting the two domains is assumed. The smooth-competitor result is finite-order alignment; the last step to congruence uses real analyticity. Section 1 compares the quantifiers with earlier work, including Xiyu Hu's *Generic spectral determination of convex drums* (`hexagon:2612.02166v1`, December 15, 2026).

## Files

| File | Purpose |
| --- | --- |
| `main.tex` | Self-contained manuscript source, including the bibliography |
| `main.pdf` | Typeset preprint |
| `verify.py` | Exact arithmetic certificates and regression checks; no input data files |
| `V110_CHANGELOG.md` | Referee corrections and verification results |
| `README.md` | Scope, reproduction instructions and expected results |
| `CITATION.cff` | Citation metadata for the verifier and preferred preprint citation |
| `.zenodo.json` | Draft preprint deposit metadata |

## Reproduction

Run in the bundle directory with Tectonic and Python 3.8 or later with a compatible NumPy. The arithmetic was tested with Python 3.8.10 and NumPy 1.24.4. For offline compilation with cached TeX resources, use `tectonic -C main.tex`. The verifier needs no network, database, symbolic algebra package or random seed.

```sh
tectonic main.tex
python3 -B verify.py
```

The default verification is the complete run. Leave Python assertions enabled. A failed check raises an exception; success exits with status 0 and prints `Full finite verification passed. The analytic arguments are not machine-checked.` Use `--jobs 1` to reduce parallel memory use. The following are **partial** diagnostics:

```sh
python3 -B verify.py --only identities
python3 -B verify.py --only doublets --jobs 2
python3 -B verify.py --only diameter
```

- `identities` certifies the low channel ranks 9, 7, 6, 5 and the four rank-three gaps **12, 14, 16, 18**. Its other checks include scalar moving-root derivatives, short Bessel paths, oscillator moments and illustrative identities. The sample inequalities, determinant and polynomial do not certify wave propagation, signs, noncancellation or multiplicity.
- `doublets` runs T1 and T2 for blocks 2 through 460, including gaps 4602, 4604, 4606 and 4608. `--limit N` shortens this sweep when `2 ≤ N < 460`; a shortened sweep is not a certificate for the theorem.
- `diameter` uses the three geometries specified in Section 10.2. The unequal `caps` are auxiliary, not a radial witness. `axis` tests the radial jets and cleared cubic condition; `bound` supplies the order certificate for the radial minor.

## Certificate anchors

For the rational gap tests the modulus is 65537. Rows use the first seven regular nodes in ascending order; columns use the real lists in Section 6, not their split-field equivalents.

| Test | Rank-seven matrices | Determinant sum | Determinant product | Determinant at 4608 |
| --- | ---: | ---: | ---: | ---: |
| T1 | 1,836 | 60198 | 29019 | 11612 |
| T2 | 459 | 62471 | 37796 | 19954 |

The diameter tests use 66 rows and 40 reduced columns. All 2,640 entries of the axial Jacobian agree between the fixed-gauge insertion formula and a dense moving-gauge calculation using Lagrange inversion, forward differentials and right eigenvectors only. Each geometry also satisfies 25 excess moment equations per column.

| Geometry | Ordered minor |
| --- | --- |
| Independent caps (`caps`) | 35903 modulo 65537 |
| Radial witness (`axis`) | 58960 modulo 65537 |
| Radial witness (`bound`) | `236 × 257^201` modulo `257^202` |

In `bound` the matrix has rank **11 modulo 257**. The ordered determinant at `ζ = 257` has valuation **201**. Integrality of the reduced Taylor series implies a vanishing order **at most** 201 at zero, not equality. Restoring the 381 omitted powers bounds the order of the full minor by **582**, proving generic rank 40 in characteristic zero. The arithmetic does not establish the heat, propagation, trace or analytic-continuation arguments; these are proved in the manuscript.

## Citation

Peiwei Wu and Qian Peng. *Generic Dirichlet spectral rigidity for degree-ten perturbations of the disk*. Preprint, December 19, 2026. Verification bundle v1.1.0.
