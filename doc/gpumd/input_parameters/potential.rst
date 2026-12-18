.. _kw_potential:
.. index::
   single: potential (keyword in run.in)

``potential``
=================

This keyword is used to specify the interatomic potential model for the system.
To combine several NEP models, specify one ``potential`` command per model followed by :ref:`potential_mode <kw_potential_mode>`.
Supply auxiliary models for :ref:`active <kw_active>` or :ref:`dump_observer <kw_dump_observer>` directly on the corresponding command line.

The :ref:`interatomic potentials chapter <potentials>` describes model forms and parameter files.
External integrations are described under :ref:`Deep Potential <use_dp_in_gpumd>` and :ref:`NNAP <use_nnap_in_gpumd>`.

Syntax
------

::

  potential <potential_filename> [<model_options>]

Parameters
----------

The first parameter, ``potential_filename``, is the filename (including
relative or absolute path) of the potential file to be used. Some potential
types require additional parameters, as described in their corresponding
sections. The :ref:`fixed-topology molecular model <molecular_potential>` takes a topology file as the second parameter.

For :ref:`MEAM <meam_potential>`, pass the descriptor as the sole filename.
The descriptor identifies the MEAM library and parameter file.

NEP models must use the :ref:`nep.txt format <nep_txt>` with
``format_version 1`` and one hidden layer.
In ordinary :term:`MD`, the last two values on the ``cutoff`` line set the radial and angular neighbor limits per atom.
If either count exceeds its limit, GPUMD stops before evaluating the NEP descriptors.
With multiple spatial partitions, standard NEP, temperature-dependent NEP, and ``nep_spin`` report a GPU error.
Run the same configuration on one GPU to identify the atom index, count, and limit.

For standard NEP, temperature-dependent NEP, and ``nep_spin`` models, a multi-GPU run can
optionally specify the spatial partition direction::

  potential <potential_filename> [partition_direction]

Here, ``partition_direction`` can be ``x``, ``y``, or ``z``. These
correspond to the ``a``, ``b``, and ``c`` directions, respectively, for a
triclinic box. If the direction is omitted, GPUMD selects it automatically,
normally along the thickest direction of the box.

The optional partition direction applies only to the multi-GPU implementation
of standard NEP, temperature-dependent NEP, and ``nep_spin`` models. For ordinary MD, charge and vdW NEP models
currently use the single-GPU implementation in ``gpumd``; see :ref:`Long-range models <nep_long_range_models>` for their boundary conditions and usage.
With :ref:`multi_replica <kw_multi_replica>`, complete replicas are assigned to GPUs and the partition-direction parameter is not supported.

Output
------

None.

Examples
--------

.. code::

   potential Si_NEP.txt

For a multi-GPU NEP run, one can force the decomposition along a specific
direction, for example::

   potential Si_NEP.txt x

Notes
-----

For NEP-spin input requirements, integrator choices, output, and continuation, see :ref:`NEP-spin runtime use <nep_spin_runtime>`.
