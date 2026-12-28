.. index::
   single: nep input files

Input files
===========

Every run requires :ref:`nep.in <nep_in>` and :ref:`train.xyz <train_test_xyz>`.
For training, add ``test.xyz`` for independent testing, :ref:`ediff.in <ediff_in>` for energy differences or :ref:`response.xyz <response_xyz>` for grouped magnetic responses.
:ref:`Prediction <kw_prediction>` requires :ref:`nep.txt <nep_txt>` and uses the structures in ``train.xyz``.

.. toctree::
   :maxdepth: 1
   :caption: Contents

   nep_in
   train_test_xyz
   response_xyz
   ediff_in
