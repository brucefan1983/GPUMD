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
If either count exceeds its limit, GPUMD stops before evaluating the NEP descriptors and reports the atom index, count, and limit.

For standard NEP, temperature-dependent NEP, and ``nep_spin`` models, supply only
the filename. Remove any trailing ``x``, ``y``, or ``z`` partition direction from older inputs.
See :ref:`Long-range models <nep_long_range_models>` for the boundary conditions and usage of charge and vdW NEP models.

Neighbor limits
---------------

GPUMD stops when the number of neighbors of any atom exceeds the implementation limit.
The limits are 2048 for LJ and regular molecular nonbonded interactions, 512 for EAM and ADP, and 64 for SW and Tersoff.
These counts exclude candidates in the skin outside the interaction range.
SW and Tersoff count neighbors within the largest working cutoff of the potential.

The NNAP backend receives all candidates, including the skin.
Its default capacity is 200 per atom.
An explicit ``nn_max`` from 1 through 819 sets the capacity to 1.25 times that value, rounded up.
For example, ``nn_max 200`` provides 250 slots per atom.

Output
------

None.

Examples
--------

.. code::

   potential Si_NEP.txt

Notes
-----

For NEP-spin input requirements, integrator choices, output, and continuation, see :ref:`NEP-spin runtime use <nep_spin_runtime>`.
