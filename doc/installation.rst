.. _installation:
.. index:: Installation

Installation
************

Download
========

Download the source from the `GPUMD repository <https://github.com/brucefan1983/GPUMD>`_, or clone it with Git::

  git clone https://github.com/brucefan1983/GPUMD.git
  cd GPUMD

Start each build below in the repository root unless indicated otherwise.

Prerequisites
=============

For NVIDIA GPUs, use a CUDA toolkit and driver that support the target GPU, with a compatible host compiler.

* **Make:** the Linux makefile uses C++14. On Windows, use ``cl.exe`` from Microsoft Visual Studio and a `64-bit make.exe <http://www.equation.com/servlet/equation.cmd?fa=make>`_.
* **CMake (pre-release):** use CMake 3.24 or newer and a host compiler with C++17 support. On Windows, use ``cl.exe`` from Microsoft Visual Studio.

For AMD GPUs, use ROCm/HIP and follow :ref:`Building for AMD GPUs <build_amd_hip>`.

.. _compilation:

Compilation
===========

Choose one build method.
Both produce ``gpumd``, ``nep``, and ``nesk`` by default.

.. tabs::

   .. tab:: Make

      Set ``CUDA_ARCH`` for your GPU and CUDA toolkit. For an RTX 4090, use::

        cd src
        make CUDA_ARCH=-arch=sm_89

      The executables are written to ``src``.
      To build only one executable, add its target name, for example ``make gpumd CUDA_ARCH=-arch=sm_89``.

      The makefile defaults to ``sm_60``. CUDA 13.0 removed offline compilation support for Pascal GPUs, including ``sm_60``; see the `CUDA release notes <https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html>`_.
      Check the comments at the beginning of ``src/makefile`` for other options.
      After changing compiler flags, GPU architecture, or optional libraries, run ``make clean`` before rebuilding.

   .. tab:: CMake (pre-release)

      Configure and build from the repository root::

        cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
        cmake --build build --config Release --parallel

      Look for the executables in ``build`` (single-configuration generators) or ``build/Release`` (Visual Studio).
      The GPU architecture defaults to ``native``. To target an RTX 4090 explicitly, add ``-DCMAKE_CUDA_ARCHITECTURES=89`` to the configure command.
      To build one program, add ``--target gpumd``, ``--target nep`` or ``--target nesk`` to the build command.

.. _build_amd_hip:

Building for AMD GPUs (ROCm/HIP)
================================

Use ``src/makefile.hip`` with ROCm 7.0 or later, providing
``hipcc``, rocThrust/rocPRIM, hipBLAS, hipSOLVER, and hipFFT::

  cd src
  make -f makefile.hip

The default target architecture is ``gfx1100``. To build for a different architecture, set ``HIP_ARCH``, for example::

  make -f makefile.hip HIP_ARCH=gfx90a

The executables are written to ``src``.
After changing build options, clean with ``make -f makefile.hip clean`` before rebuilding.
CMake builds for AMD GPUs are not yet supported.

Running a program
=================

Run the program in the directory containing its input files.
Use the full path to the executable or add its directory to ``PATH``.
For example, after a Make build on Linux::

   export PATH=/path/to/GPUMD/src:$PATH

Follow the :ref:`MD <gpumd_executable>`, :ref:`NEP <nep_executable>` or :ref:`NeSK <nesk_executable>` workflow.
See the repository's `examples <https://github.com/brucefan1983/GPUMD/tree/master/examples>`_ for sample inputs.

GPU selection
=============

Ordinary MD uses the first visible GPU. NeSK uses one GPU.
NEP training uses all visible GPUs, and :ref:`replica dynamics <kw_multi_replica>` distributes complete replicas across them.
On managed clusters, use the GPUs assigned by the scheduler.

On CUDA systems, select devices with ``CUDA_VISIBLE_DEVICES``.
For example, run MD on GPU 1::

   CUDA_VISIBLE_DEVICES=1 gpumd

Train a model on GPUs 0 and 1::

   CUDA_VISIBLE_DEVICES=0,1 nep

GNEP setup
==========

The optional ``gnep`` program trains NEP models using `analytical gradients <https://doi.org/10.1016/j.cpc.2025.109994>`_.
Build it with the same architecture as the other programs.

.. tabs::

   .. tab:: Make

      From ``src``, for example::

         make gnep CUDA_ARCH=-arch=sm_89

   .. tab:: CMake (pre-release)

      After :ref:`configuration <compilation>`, run::

         cmake --build build --config Release --target gnep

Prepare :ref:`train.xyz and optionally test.xyz <train_test_xyz>`.
Create ``gnep.in`` in the same directory, replacing the elements with those in your data::

   type     2 Ge Se
   cutoff   8 4
   l_max    4
   batch    2
   epoch    50

Training uses three-body angular descriptors. Set ``l_max`` from 2 to 8 (default 4) and use an angular cutoff of at least 3 Å for each element.
Choose a positive global ``batch`` size across visible GPUs and set ``epoch`` to the number of passes through the data.
The default learning rate goes from ``start_lr 1e-3`` to ``stop_lr 1e-7``.
Use a nonnegative ``seed`` to control initialization and shuffling.

Run ``gnep`` in this directory. Use the resulting ``nep.txt`` with :ref:`potential <kw_potential>` and keep ``gnep.restart`` to continue training.
For ``prediction 1``, keep the training element order, descriptor, network and ZBL settings.

Optional libraries
==================

The Make examples below use Linux and CUDA. Replace ``<path>`` with the installation prefix of the relevant library.
Append the flags for the selected libraries to the existing settings in ``src/makefile``.
After changing flags, run ``make clean`` in ``src`` and rebuild ``gpumd`` with your :ref:`GPU architecture <compilation>`.

.. _netcdf_setup:
.. index::
   single: NetCDF setup

NetCDF setup
------------

For :ref:`dump_netcdf <kw_dump_netcdf>`, install `netCDF-C <https://github.com/Unidata/netcdf-c/releases>`_ 4.6.3 or newer.
For ``compression deflate``, enable NetCDF4/HDF5 and zlib.
For uncompressed output only, a minimal build from the netCDF-C source directory is::

  ./configure --prefix=<path> --disable-netcdf-4 --disable-dap
  make -j
  make install

If configuration reports a missing ``xml2-config``, try ``--disable-libxml2`` to use the bundled parser.
Add these GPUMD build flags:

.. code:: make

  CFLAGS += -DUSE_NETCDF
  INC += -I<path>/include
  LDFLAGS += -L<path>/lib -Xlinker=-rpath -Xlinker=<path>/lib
  LIBS += -lnetcdf

.. _plumed_setup:
.. index::
   single: PLUMED setup

PLUMED setup
------------

For :ref:`plumed <kw_plumed>`, install a `PLUMED release <https://github.com/plumed/plumed2/releases/>`_ with the modules required by your input.
For example, when building `PLUMED 2.8.2 <https://www.plumed.org/doc-v2.8/user-doc/html/_installation.html>`_::

  ./configure --prefix=<path> --disable-mpi --enable-openmp --enable-modules=all
  make -j
  make install

Set the runtime environment in the shell used to run GPUMD:

.. code:: bash

  export PLUMED_KERNEL=<path>/lib/libplumedKernel.so
  export LD_LIBRARY_PATH=<path>/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export PATH=<path>/bin:$PATH

Add these GPUMD build flags:

.. code:: make

  CFLAGS += -DUSE_PLUMED
  INC += -I<path>/include
  LDFLAGS += -L<path>/lib
  LIBS += -lplumed -lplumedKernel

.. _use_dp_in_gpumd:
.. index::
   single: Deep Potential

DP potential support
--------------------

Install the `DeePMD-kit C++ interface <https://docs.deepmodeling.com/projects/deepmd/en/stable/install/install-from-source.html#install-the-c-interface>`_ with a compatible compiler, ABI, GPU support and backend.
Use the backend matching your `frozen model <https://docs.deepmodeling.com/projects/deepmd/en/stable/freeze/freeze.html>`_ — TensorFlow for ``.pb``, TorchScript for ``.pth`` or AOTInductor for ``.pt2``.

A build with ``USE_DEEPMD`` compiles the canonical-graph and float32 edge calls, so ``DeepPot.h`` must declare ``uses_canonical_graph_inference``, ``compute_canonical_graph_gpu``, ``uses_fp32_edge_vectors``, and ``has_long_range``.
This interface was tested with `deepmodeling/deepmd-kit <https://github.com/deepmodeling/deepmd-kit>`_ commit ``5fac80e6c12f30a932cff01a8a6f2b67433055e3``.

Check that ``DeepPot.h`` and ``libdeepmd_cc`` are installed.
For headers in ``<path>/include/deepmd`` and libraries in ``<path>/lib``, add these GPUMD build flags:

.. code:: make

   CFLAGS += -DUSE_DEEPMD
   INC += -I<path>/include/deepmd
   LDFLAGS += -L<path>/lib -Xlinker=-rpath -Xlinker=<path>/lib
   LIBS += -ldeepmd_cc

Adjust the paths to match your installation.
If backend libraries are in a separate directory, add it to ``LD_LIBRARY_PATH``.
See the `C++ interface documentation <https://docs.deepmodeling.com/projects/deepmd/en/stable/inference/cxx.html>`_ for runtime dependencies.
Load the model with the :ref:`Deep Potential settings <external_potential_files>`.

.. _use_nnap_in_gpumd:
.. index::
   single: NNAP Potential

NNAP support
------------

The experimental NNAP interface uses `jse <https://github.com/liqa1024/jse>`_ 4.1.0 or newer with JNI.
Follow the jse installation instructions, then check the JNI build and CUDA initialization::

   jse --jnibuild
   jse -t 'jse.gpu.CudaCore.InitHelper.init()'

.. tabs::

   .. tab:: Make

      Export the jse and JVM paths in the shell used to build GPUMD:

      .. code:: bash

        export JSE_JAR_PATH=$(jse -t 'println(jse.code.OS.JAR_PATH)')
        export JVM_INCLUDE=$(jse -t 'println(jse.clib.JVM.INCLUDE_DIR)')
        export JVM_LLIB_DIR=$(jse -t 'println(jse.clib.JVM.LLIB_DIR)')

      Add these GPUMD build flags:

      .. code:: make

        CFLAGS += -DUSE_NNAP -DJVM_CLASS_PATH=\"-Djava.class.path=$(JSE_JAR_PATH)\"
        INC += -I$(JVM_INCLUDE) -I$(JVM_INCLUDE)/linux
        LDFLAGS += -L$(JVM_LLIB_DIR) -Xlinker -rpath -Xlinker $(JVM_LLIB_DIR)
        LIBS += -ljvm

   .. tab:: CMake (pre-release)

      Set the jse JAR path before configuring on Linux::

        export JSE_JAR_PATH=$(jse -t 'println(jse.code.OS.JAR_PATH)')

      On Windows, set both paths in PowerShell::

        $env:JSE_JAR_PATH = "$(jse -t 'println(jse.code.OS.JAR_PATH)')"
        $env:JVM_LIB_PATH = "$(jse -t 'println(jse.clib.JVM.LIB_PATH)')"

      Configure with NNAP enabled and build the executable::

        cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPKG_NNAP=ON
        cmake --build build --config Release --target gpumd --parallel

Use the :ref:`NNAP settings <external_potential_files>` to load a ``.json`` or ``.jnn`` model.
See `jsex-NNAP <https://github.com/liqa1024/jsex-NNAP>`_ and `jse-skill <https://github.com/liqa1024/jse-skill>`_ for further examples.
For support, contact Qing'an Li (liqa1024@vip.qq.com) or Ke Xu (twtdq@qq.com).
