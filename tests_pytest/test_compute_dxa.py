"""Public Action tests for the FCC crystal and a single Volterra screw."""
import csv
import math
import subprocess

import pytest


def write_fcc_model(path, screw):
    a = 4.05
    ax, ay, az = a / math.sqrt(2), a, a / math.sqrt(2)
    nx, ny, nz = 24, 18, 8
    lx, ly, lz = nx * ax, ny * ay, nz * az
    with path.open("w", encoding="ascii") as model:
        model.write(f"{2 * nx * ny * nz}\n")
        model.write(f'Lattice="{lx:.17g} 0 0 0 {ly:.17g} 0 0 0 {lz:.17g}" '
                    'pbc="F F T" Properties=species:S:1:pos:R:3\n')
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    for basis in (0.0, 0.5):
                        x = (i + basis + 0.2) * ax
                        y = (j + basis + 0.2) * ay
                        z = (k + basis + 0.2) * az
                        if screw:
                            z += az * math.atan2(y - ly / 2, x - lx / 2) / (2 * math.pi)
                        model.write(f"Al {x:.17g} {y:.17g} {z % lz:.17g}\n")
    return lz


@pytest.mark.parametrize("screw", [False, True], ids=["perfect_crystal", "single_screw"])
def test_compute_dxa_fcc(tmp_path, gpumd_command, screw):
    lz = write_fcc_model(tmp_path / "model.xyz", screw)
    (tmp_path / "lj.txt").write_text("lj 1 Al\n0.001 2.0 3.0\n")
    (tmp_path / "run.in").write_text(
        "potential lj.txt\nvelocity 1 seed 137\ntime_step 0\nensemble nve\ncompute_dxa 2 fcc\nrun 3\n"
    )
    result = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    if result.returncode and "compute_dxa requires the NVIDIA CUDA build" in result.stdout + result.stderr:
        pytest.skip("DXA requires the CUDA backend")
    assert result.returncode == 0, result.stdout + result.stderr
    with (tmp_path / "dxa.out").open() as table:
        rows = list(csv.DictReader(table, delimiter="\t"))
    assert [(int(row["step"]), int(row["family_id"])) for row in rows] == [(2, i) for i in range(6)]
    expected_count = int(screw)
    # One period of the straight 1/2<110> screw spans the z box length.
    for row in rows:
        segments = expected_count if int(row["family_id"]) == 1 else 0
        assert int(row["total_segments"]) == expected_count
        assert int(row["family_segments"]) == segments
        assert float(row["total_length_A"]) == pytest.approx(expected_count * lz, abs=0.002)
        assert float(row["family_length_A"]) == pytest.approx(segments * lz, abs=0.002)
        assert [row["pbc_x"], row["pbc_y"], row["pbc_z"]] == ["0", "0", "1"]
        expected_density = 1e20 * float(row["total_length_A"]) / float(row["volume_A3"])
        assert float(row["density_m-2"]) == pytest.approx(expected_density)
        assert row["backend"] == "cuda_dxa"
