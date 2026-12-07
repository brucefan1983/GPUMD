# Copyright 2017 Zheyong Fan and GPUMD development team
# This file is part of GPUMD.
# GPUMD is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# GPUMD is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
# You should have received a copy of the GNU Lesser General Public License
# along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.

import os

import numpy as np
import pytest

from spin_fixtures import FIXTURE
from spin_force_helpers import GPUMD, run_case
from validate_spin_large_cell_runtime import validate


def test_spin_large_cell(tmp_path):
    if not GPUMD.exists():
        pytest.skip('GPUMD executable not built')
    validate(tmp_path)


@pytest.mark.skipif(not GPUMD.is_file(), reason="GPUMD executable not built")
@pytest.mark.parametrize("pbc,width", [
    ("T T F", 24), ("T T F", 5), ("T F F", 5), ("F F F", 5),
])
def test_spin_free_boundaries(tmp_path, monkeypatch, pbc, width):
    model = (FIXTURE / "c3l2s2_fege.nep").read_text()
    lengths = np.array([96, width, 20])
    # Pairs straddle the x partition and sit on opposite z faces (18 A apart, 2 A via PBC).
    case = dict(types=["Fe"] * 4, positions=[[47, 1, 1], [49, 2, 1],
                                             [47, 1, 19], [49, 2, 19]],
                spins=[[1, .2, 0], [.4, -.3, .7], [-.2, .8, .5], [.6, .1, -.4]],
                cell=np.diag(lengths).ravel(), pbc=pbc)
    got = run_case(tmp_path, "free", case, model)

    # Use a single GPU for both controls even when the open cell runs on multiple GPUs.
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", devices[0])
    case["pbc"] = "T T T"
    periodic = run_case(tmp_path, "periodic", case, model)
    vacuum = [20 if flag == "F" else 0 for flag in pbc.split()]
    case["cell"] = np.diag(lengths + vacuum).ravel()
    reference = run_case(tmp_path, "vacuum", case, model)
    assert np.max(np.abs(np.subtract(periodic["force"], reference["force"]))) > 5e-5
    for key in ("potential", "force", "mforce", "atom_virial"):
        np.testing.assert_allclose(got[key], reference[key], rtol=1e-5, atol=5e-6)
