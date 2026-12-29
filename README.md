<div align="left">
<img src="./logo/logo-main-arctic.png" alt="GPUMD logo" width="25%" />
</div>

# GPUMD

**Graphics Processing Units Molecular Dynamics**

GPUMD runs molecular dynamics simulations on one or more GPUs using empirical and machine-learned interatomic potentials. It also provides tools to train neuroevolution potentials (NEP) and neural Slater–Koster (NeSK) tight-binding models.

Applications include thermal transport, lattice dynamics, spin–lattice dynamics, free-energy calculations and shock compression.

[User manual (stable)](https://gpumd.org/) · [Development manual (`master`)](https://gpumd.org/dev/) · [Examples](examples/README.md) · [Resources](#resources) · [Citations](#citations)

## Main programs

| Program | Purpose | Main input files | Examples |
| --- | --- | --- | --- |
| [`gpumd`](https://gpumd.org/dev/gpumd/index.html) | Molecular dynamics and static calculations | `run.in`, `model.xyz` and potential files | [Si dynamics](examples/gpumd_dynamic/) |
| [`nep`](https://gpumd.org/dev/nep/index.html) | NEP training and prediction | `nep.in`, `train.xyz` and, for prediction, `nep.txt` | PbTe [training](examples/nep_train/) and [prediction](examples/nep_prediction/) |
| [`nesk`](https://gpumd.org/dev/nesk/index.html) | NeSK training and band prediction | `nesk.in`, `train.xyz` and, for prediction, `nesk.txt` | [Si bands](https://gpumd.org/dev/nesk/input_files/nesk_in.html#example) |

## Quick start

To build all three programs on Linux, install the CUDA toolkit, a compatible C++ compiler and GNU Make. The example below targets compute capability 8.9. Set `CUDA_ARCH` to match [your GPU](https://developer.nvidia.com/cuda/gpus).

```bash
git clone https://github.com/brucefan1983/GPUMD.git
cd GPUMD
make -C src -j4 CUDA_ARCH=-arch=sm_89
```

See the [installation guide](https://gpumd.org/dev/installation.html) for Windows, AMD GPUs, CMake, optional interfaces and [GPU selection](https://gpumd.org/dev/installation.html#gpu-selection).

From the repository root, simulate crystalline Si at 300 K for 10 ps on one GPU. GPUMD writes thermodynamic data to `thermo.out` in the example directory.

```bash
(cd examples/gpumd_dynamic && CUDA_VISIBLE_DEVICES=0 ../../src/gpumd)
```

Train a NEP model for PbTe or run the independent prediction example with its supplied model.

```bash
(cd examples/nep_train && ../../src/nep)
(cd examples/nep_prediction && ../../src/nep)
```

## Resources

| Resource | Description |
| --- | --- |
| [Tutorials](https://github.com/brucefan1983/GPUMD-Tutorials) | Worked examples of GPUMD applications |
| [Colab tutorial](https://colab.research.google.com/drive/1QnXAveZgzwut4Mvldsw-r2I0EWIsj1KA?usp=sharing) | NEP training and simulation for PbTe |
| [Potentials](potentials/readme.md) | Potential files distributed with GPUMD |
| [NEP data](https://gitlab.com/brucefan1983/nep-data) | Published NEP models and datasets |
| [Tools](tools/readme.md) | Auxiliary tools and related packages |
| [NEP_CPU](https://github.com/brucefan1983/NEP_CPU) | CPU implementation of NEP with a [LAMMPS](https://github.com/lammps/lammps) interface |

## Support and contributions

Ask questions in [GitHub Discussions](https://github.com/brucefan1983/GPUMD/discussions) or on the [GPUMD forum](https://matsci.org/c/gpumd/68). Report bugs in [GitHub Issues](https://github.com/brucefan1983/GPUMD/issues) with a minimal reproducing example, error output, GPUMD version or commit, operating system, GPU model, toolkit and compiler versions.

Contributors must use GPUMD regularly. We encourage new contributors to develop features they need in their own work. We discourage using automated scans of the repository to look for potential defects to patch.

For an existing module, we prefer its lead developer to implement bug fixes and performance improvements. If you find a problem in a module led by another contributor, please report it with a reproducing example so the maintainers can coordinate with that developer.

Before starting work, contributors must propose the change in a GitHub issue or discussion and agree with the maintainers on its scope and how it fits the development plan. **Pull requests outside the agreed development plan are generally not accepted.** See [AGENTS.md](AGENTS.md) for development and validation requirements, including for AI-assisted contributions.

## Citations

Please cite **[Xu2025](https://doi.org/10.1002/mgea.70028)** for GPUMD and the papers relevant to the methods and models you use.

### Foundations

| Method or model | Reference |
| --- | --- |
| Original GPU implementation of many-body potentials in GPUMD | [Fan2017a](https://doi.org/10.1016/j.cpc.2017.05.003) |
| Force, virial and heat-current formulations for many-body potentials | [Fan2015](https://doi.org/10.1103/PhysRevB.92.094301) |

### NEP models and training

| Method or model | Reference |
| --- | --- |
| Original NEP framework and training by neuroevolution (NEP1) | [Fan2021](https://doi.org/10.1103/PhysRevB.104.104309) |
| Trainable element-pair coefficients for multicomponent NEP models (NEP2) | [Fan2022JPCM](https://doi.org/10.1088/1361-648X/ac462b) |
| Radial basis expansions and higher-order angular descriptors (NEP3) | [Fan2022JCP](https://doi.org/10.1063/5.0106617) |
| NEP4 architecture and the UNEP-v1 model for 16 metals and their alloys | [Song2024](https://doi.org/10.1038/s41467-024-54554-x) |
| NEP with short-range ZBL repulsion | [Liu2023](https://doi.org/10.1103/PhysRevB.108.054312) |
| NEP with D3 dispersion correction | [Ying2024](https://doi.org/10.1088/1361-648X/ad1278) |
| Tensorial NEP (TNEP) for dipole moments and polarizabilities | [Xu2024](https://doi.org/10.1021/acs.jctc.3c01343) |
| qNEP for dynamic charges and long-range electrostatics | [Fan2026a](https://doi.org/10.1021/acs.jctc.6c00146) |
| NEP-Spin for magnetic interactions and spin–lattice dynamics | [ChenSpin2026](https://arxiv.org/abs/2611.30076) |
| Using or fine-tuning the NEP89 foundation model | [Liang2026](https://doi.org/10.1038/s43588-026-01009-6) |
| NEP training with analytical gradients (`gnep`) | [Huang2026](https://doi.org/10.1016/j.cpc.2025.109994) |

### Other potentials and coarse-grained models

| Method or model | Reference |
| --- | --- |
| Force constant potentials (FCP) | [Brorsson2022](https://doi.org/10.1002/adts.202100217) |
| Modified Stillinger–Weber and interlayer potentials (`sw_ilp`) | [Jiang2025](https://doi.org/10.1021/acsnano.4c12148) |
| NEP and interlayer potentials (`nep_ilp`) | [Bu2026](https://doi.org/10.1016/j.jmps.2026.106540) |
| [CGNEP](https://github.com/lmqnuaa/CGNEP) for multilayer graphene | [Li2025](https://doi.org/10.1038/s41524-025-01849-2) |
| Coarse-grained NEP-CG and coupled all-atom/coarse-grained NEP-AACG models | [Fan2026b](https://doi.org/10.1016/j.commt.2026.100055) |
| CGNEP-MB-pol, a single-site coarse-grained water model | [Xu2026](https://doi.org/10.1002/mgea.70083) |

### Thermal and electronic transport

| Method or model | Reference |
| --- | --- |
| In-plane and out-of-plane heat-current decomposition in two-dimensional materials | [Fan2017b](https://doi.org/10.1103/PhysRevB.95.144309) |
| NEMD thermal transport with Langevin heat baths (`heat_lan`) | [Li2019](https://doi.org/10.1063/1.5132543) |
| HNEMD and spectral heat current (SHC) for many-body potentials | [Fan2019](https://doi.org/10.1103/PhysRevB.99.064308) |
| GKMA, HNEMA and the per-atom virial formulation of SHC | [Gabourie2021](https://doi.org/10.1103/PhysRevB.103.205421) |
| Linear-scaling quantum transport coupled to molecular dynamics | [Fan2024](https://doi.org/10.1088/1361-648X/ad31c2) |

### Sampling, free energies and shock compression

| Method or model | Reference |
| --- | --- |
| Canonical MC/MD with species swaps (`mc canonical`) | [Song2026](https://doi.org/10.1002/mgea.70049) |
| PIMD, RPMD and TRPMD in GPUMD | [Ying2025](https://doi.org/10.1063/5.0241006) |
| Economized path integrals (`eco`) | [Zeng2026](https://doi.org/10.1063/5.0351653) |
| Thermodynamic integration between NEP models for defect charge-state free energies (`ti_nep`) | [Hainer2026](https://doi.org/10.1038/s41524-026-02369-3) |
| Shock compression using MSST in GPUMD | [Shi2023](https://doi.org/10.1103/PhysRevLett.131.146101) |
| Shock compression with moving walls or NPHug | [Pan2024](https://doi.org/10.1103/PhysRevB.110.224101) |

## License

Copyright 2017 Zheyong Fan and GPUMD development team.

The source code and header files under `src/`, including subdirectories, are licensed under the GNU Lesser General Public License, version 3 or any later version (LGPL-3.0-or-later), except for files with their own third-party license notices. See the [LGPL v3](LICENSES/LGPL-3.0.txt) and [GPL v3](LICENSES/GPL-3.0.txt) license texts.

Existing third-party licenses and notices are preserved. Contributor consent records are archived in [doc/relicensing/issue-1808/](doc/relicensing/issue-1808/).
