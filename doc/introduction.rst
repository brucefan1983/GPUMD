Introduction
============

:program:`GPUMD` stands for *Graphics Processing Units Molecular Dynamics*.
It is a general-purpose molecular dynamics (:term:`MD`) package fully implemented on graphics processing units (:term:`GPU`).
In addition to :ref:`several empirical interatomic potentials <potentials>`, it supports :ref:`neuroevolution potential <nep_formalism>` (:term:`NEP`) models.
:program:`GPUMD` also allows one to construct the latter type of models using the :ref:`nep executable <nep_executable>`.
The :ref:`nesk executable <nesk_executable>` trains Neural Slater-Koster (:term:`NeSK`) tight-binding models and predicts electronic bands.
NeSK combines NEP descriptors of local atomic environments with the Slater-Koster representation of an electronic Hamiltonian.

:program:`GPUMD` is also highly efficient for conducting :term:`MD` simulations with many-body potentials such as the Tersoff potential and is particularly good for heat transport applications.
It is written in CUDA C++ for NVIDIA GPUs and also supports AMD GPUs through ROCm/HIP.
See the :ref:`installation instructions <installation>` for build requirements.

Python interfaces
-----------------
There are several packages that provide Python interfaces to :program:`GPUMD` functionality, including `calorine <https://calorine.materialsmodeling.org>`_, `gpyumd <https://github.com/AlexGabourie/gpyumd>`_, and `pyNEP <https://github.com/bigd4/PyNEP>`_.

GitHub discussions
------------------
* For general discussions: https://github.com/brucefan1983/GPUMD/discussions
* For issue reporting: https://github.com/brucefan1983/GPUMD/issues

Discussion groups
-----------------
There is a Chinese discussion group based on the following QQ number: 778083814
