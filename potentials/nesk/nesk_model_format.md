# NeSK model file format, version 1

`nesk.txt` defines a complete Neural Slater-Koster model. Its architecture is
independent of the calculation controls in `nesk.in`.

## 1. Syntax

Example (numeric block contents abbreviated):

```text
nesk 2 Si Ge
format_version 1
basis sp3d5sstar
cutoff 5 4 5
n_max 6 6
basis_size 6 6
l_max 4
neuron 30 30
energy_shift -0.0681506381
@ parameters 7083
...
@ q_scaler 35
...
```

The physical first line must be `nesk T element_1 ... element_T`, with exactly
`T` distinct element symbols. Their order defines the element-type indices.
After the first line, blank lines and comments beginning with `#` are allowed.
Fields and blocks are identified by their case-insensitive names and may appear
in any order; each must appear exactly once. Each field occupies one line.
A block marker is `@ name count`; exactly `count` finite numerical values follow,
possibly on multiple lines. No other fields or blocks are permitted.

Required fields:

| Field | Values |
| --- | --- |
| `format_version` | `1` |
| `basis` | `sp3`, `sp3sstar`, `sp3d5`, or `sp3d5sstar` |
| `cutoff` | radial, angular, and hopping cutoffs in angstroms; all positive, hopping <= radial |
| `n_max` | radial and angular expansion orders (0 to 16) |
| `basis_size` | radial and angular basis orders (0 to 16) |
| `l_max` | maximum angular order (1 to 8) |
| `neuron` | positive onsite and hopping-environment hidden-layer widths |
| `energy_shift` | one finite float64 energy in eV |

The required `parameters` block contains the trainable parameters. The
`q_scaler` block contains the positive descriptor scalers, one per descriptor
component. Both block counts must agree with the derived architecture; their
values must be representable as finite single-precision GPU inputs. The
writer preserves model parameter and energy-shift values at double precision.

## 2. Orbital and Slater-Koster channel order

All indices below are zero-based. The orbital ordering per atom is:

| Basis | Orbital order | Onsite shell order |
| --- | --- | --- |
| `sp3` | `s px py pz` | `s p` |
| `sp3sstar` | `s px py pz sstar` | `s p sstar` |
| `sp3d5` | `s px py pz dxy dyz dz2 dxz dx2_y2` | `s p d` |
| `sp3d5sstar` | `s px py pz dxy dyz dz2 dxz dx2_y2 sstar` | `s p d sstar` |

The onsite energy is shared by all orbitals in the same shell. For a pair of
different species, the Slater-Koster channel names use the canonical direction
from the lower element-type index to the higher one. The hopping channels are
ordered as follows (`sigma`, `pi`, and `delta` denote the bond symmetries).

| Basis | Homonuclear channels |
| --- | --- |
| `sp3` | `ss_sigma sp_sigma pp_sigma pp_pi` |
| `sp3sstar` | `ss_sigma sp_sigma pp_sigma pp_pi ssstar_sigma sstarp_sigma sstarsstar_sigma` |
| `sp3d5` | `ss_sigma sp_sigma pp_sigma pp_pi sd_sigma pd_sigma pd_pi dd_sigma dd_pi dd_delta` |
| `sp3d5sstar` | `ss_sigma sp_sigma pp_sigma pp_pi sd_sigma pd_sigma pd_pi dd_sigma dd_pi dd_delta ssstar_sigma sstarp_sigma sstard_sigma sstarsstar_sigma` |

| Basis | Heteronuclear channels |
| --- | --- |
| `sp3` | `ss_sigma sp_sigma ps_sigma pp_sigma pp_pi` |
| `sp3sstar` | `ss_sigma sp_sigma ps_sigma pp_sigma pp_pi ssstar_sigma sstars_sigma sstarp_sigma psstar_sigma sstarsstar_sigma` |
| `sp3d5` | `ss_sigma sp_sigma ps_sigma pp_sigma pp_pi sd_sigma ds_sigma pd_sigma pd_pi dp_sigma dp_pi dd_sigma dd_pi dd_delta` |
| `sp3d5sstar` | `ss_sigma sp_sigma ps_sigma pp_sigma pp_pi sd_sigma ds_sigma pd_sigma pd_pi dp_sigma dp_pi dd_sigma dd_pi dd_delta ssstar_sigma sstars_sigma sstarp_sigma psstar_sigma sstard_sigma dsstar_sigma sstarsstar_sigma` |

## 3. Parameter and scaler layout

Let `R = n_max_radial + 1`, `A = n_max_angular + 1`, `D = R + A*l_max`,
`H_o = neuron_onsite`, and `H_h = neuron_hopping`. The angular descriptor
dimension `A*l_max` must not exceed 90. Let `O` be the number of onsite shells,
and `P` the number of hopping channels of the relevant pair.

The `parameters` block is the concatenation of the following three groups,
without padding. All two-dimensional arrays are flattened in row-major order.

### 3.1 Onsite neural networks

One block for each element type, in element-list order:

| Array | Shape | Count |
| --- | --- | --- |
| input-to-hidden weights | `H_o x D` | `H_o*D` |
| hidden bias | `H_o` | `H_o` |
| hidden-to-onsite weights | `O x H_o` | `O*H_o` |
| onsite output bias | `O` | `O` |

Hidden activation is `tanh`; output biases are added.

### 3.2 Hopping neural networks

One block for each unordered element pair `(a,b)` in the order `a=0..T-1`,
`b=a..T-1`. Each block contains:

| Array | Shape | Count |
| --- | --- | --- |
| input-to-hidden weights | `H_h x D` | `H_h*D` |
| hidden bias | `H_h` | `H_h` |
| hidden-to-environment weights | `R x H_h` | `R*H_h` |
| environment bias | `R` | `R` |
| channel weights | `P x R` | `P*R` |
| channel bias | `P` | `P` |

The input is the mean of the two scaled atomic descriptors. The hidden layer
uses `tanh`. Each environment output multiplies its symmetric pair radial
function; the channel weights and bias form a linear output, multiplied by the
hopping cutoff function.

### 3.3 Descriptor coefficients

One block per ordered central-neighbor element pair `(a,b)` in order
`a=0..T-1`, `b=0..T-1`. For each pair the radial coefficients precede the
angular coefficients:

- radial: `R x (basis_size_radial + 1)`;
- angular: `A x (basis_size_angular + 1)`.

In both arrays the expansion index `n` is the outer index and the basis index
is the inner index. These radial coefficients are also used in the hopping
factorization.

### 3.4 Counts and scaler order

The total parameter count is

```text
T * (H_o*D + H_o + O*H_o + O)
+ sum_{a<=b} (H_h*D + H_h + R*H_h + R + P_ab*R + P_ab)
+ T*T * (R*(basis_size_radial+1) + A*(basis_size_angular+1))
```

The `q_scaler` count is `D`. Its order is the radial components in ascending
`n`, followed by angular components in ascending angular order `l=1..l_max`,
then ascending expansion index `n` within each `l`. Each descriptor component
is multiplied by its corresponding scaler.

## 4. Energy reference and prediction

The stored `energy_shift` is one global constant, not a trainable parameter.
At the end of training it is the negative structure-balanced, band-weighted
mean prediction error on the complete training set. It does not modify the
trainable onsite biases or hopping parameters. For the unshifted Hamiltonian
`H_theta(k)`, physical band energies are `eig_n(H_theta(k)) + energy_shift`.
The equivalent shifted Hamiltonian is `H_theta(k) + energy_shift * I`.
The implementation adds the scalar in double precision after diagonalization,
so the eigenvalue solver sees the same matrix during final evaluation and
subsequent prediction.

Prediction needs only `prediction 1` in `nesk.in`; optional calculation
controls are `band_range`, `band_weight`, and `batch`. Model and training
keywords are not permitted in prediction mode. Band selection and weights
are not part of the model file. If the range is omitted, predictions use the
largest common number of bands across all input structures, also limited by
the available reference bands when supplied. For an explicit `band_range a b`,
the lowest `b-a` model eigenvalues are paired with reference bands `a..b-1`.
