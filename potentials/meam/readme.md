# MEAM parameter files

All four sets use second nearest-neighbor MEAM (2NN-MEAM) parameters adapted from the [LAMMPS MEAM examples](https://docs.lammps.org/pair_meam.html).
Pass the [MEAM descriptor](../../doc/gpumd/input_parameters/potential_meam.rst) to `potential` and keep the three files in each set together.

| Descriptor | Element order | Cutoff (Å) |
| --- | --- | ---: |
| [Fe/meam.txt](Fe/meam.txt) | Fe | 5.0 |
| [Ge/meam.txt](Ge/meam.txt) | Ge | 4.5 |
| [Ga_In/meam.txt](Ga_In/meam.txt) | Ga In | 4.0 |
| [Al_Co_Fe/meam.txt](Al_Co_Fe/meam.txt) | Fe Co Al | 5.0 |

## References

- M. I. Baskes, [Phys. Rev. B **46**, 2727 (1992)](https://doi.org/10.1103/PhysRevB.46.2727).
- B.-J. Lee and M. I. Baskes, [Phys. Rev. B **62**, 8564 (2000)](https://doi.org/10.1103/PhysRevB.62.8564).
- B.-J. Lee et al., [Phys. Rev. B **64**, 184102 (2001)](https://doi.org/10.1103/PhysRevB.64.184102).
