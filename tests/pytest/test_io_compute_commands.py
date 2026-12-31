"""Command IO smoke tests (Tier 1): simple compute_* commands.

Confirms each keyword runs without error (exit code 0) and produces a parseable output file of
the expected shape -- not physical correctness. See io_helpers.py's module docstring.

The RDF-family commands, compute_sro, compute_cna, compute_cluster, and compute_orientorder
require periodic box thicknesses greater than twice the search cutoff. The RDF-family and
cluster cases repeat each structure 2x2x2 for the common cutoff.
compute_orientorder uses a smaller cutoff that fits the unrepeated structures.

Use crystalline systems for cohesive and elastic calculations. Group compatible
measurements into the same short trajectory, keeping every output-format check.
Numerical CNA, SRO, cluster and chunk checks have their own dedicated modules.

compute_phonon is not included in this IO tier: its 6-7 Angstrom NEP cutoffs need
a multi-thousand-atom supercell (doc/gpumd/input_parameters/compute_phonon.rst's box-size
requirement for many-body potentials) -- measured at 6+ minutes on a 3456-atom bulk_C supercell,
too expensive for a smoke-test tier.
"""
import numpy as np
import pytest
from calorine.gpumd import read_msd

from io_helpers import (
    BASE_N_STEPS, CommandIOCase, combine_io_cases, run_and_check, run_command_io_case,
)
from io_model_cases import CHARGE_MODELS, TYPE_COUNT_MODELS, io_command_cases, io_models
from test_parsing import read_dpdt_out

pytestmark = pytest.mark.fast

SAFE_CUTOFF = 1.6  # Angstrom; fits all unrepeated structures for compute_orientorder.
RDF_CUTOFF = 3.0  # Angstrom; see module docstring -- paired with CommandIOCase.repeat=(2, 2, 2)
# on the RDF-family cases below to give every structure enough box thickness for it.


def _check_columns(path, ncols, exact=True):
    data = np.loadtxt(path)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if exact:
        assert data.shape[1] == ncols
    else:
        assert data.shape[1] >= ncols
    assert data.shape[0] > 0


def _check_msd_format(path):
    df = read_msd(str(path))
    assert 'msd_x' in df.columns
    assert len(df) > 0


def _check_dpdt_format(path):
    data = read_dpdt_out(path)
    assert data.shape[1] == 7


COMPUTE_COMMAND_CASES = [
    CommandIOCase(
        # The sampling interval may not exceed the number of steps of the run, so it is tied to
        # io_helpers.BASE_N_STEPS.
        name='compute_rdf', repeat=(2, 2, 2),
        run_in_lines=[('compute_rdf', [RDF_CUTOFF, 50, BASE_N_STEPS])],
        expected_output_files=['rdf.out'],
        # >=2, not ==2: rdf.out also has one column per distinct atom-type pair (only 1 type
        # here, so 3 total; more with multiple species) on top of [radius, whole-system RDF].
        parse_check=lambda p: _check_columns(p, ncols=2, exact=False)),
    CommandIOCase(
        name='compute_sro', repeat=(2, 2, 2),
        run_in_lines=[('compute_sro', [BASE_N_STEPS, 2.0, RDF_CUTOFF])],
        expected_output_files=['sro.out'],
        parse_check=lambda p: _check_columns(p, ncols=3, exact=False)),
    CommandIOCase(
        name='compute_cna', repeat=(2, 2, 2),
        run_in_lines=[('compute_cna', [BASE_N_STEPS, 'adaptive', 'rc_max', RDF_CUTOFF, 'diamond'])],
        expected_output_files=['cna.out'],
        parse_check=lambda p: _check_columns(p, ncols=8)),
    CommandIOCase(
        # interval must be small enough to actually sample within io_helpers.BASE_N_STEPS, or
        # adf.out is silently written empty rather than erroring (confirmed against the real
        # binary).
        name='compute_adf', repeat=(2, 2, 2),
        run_in_lines=[('compute_adf', [1, 30, 0.0, RDF_CUTOFF])],
        expected_output_files=['adf.out'],
        parse_check=lambda p: _check_columns(p, ncols=2, exact=False)),
    CommandIOCase(
        name='compute_angular_rdf', repeat=(2, 2, 2),
        # both bin counts must be > 20 (GPUMD rejects <= 20 with "A larger n(theta)bins is
        # recommended", confirmed against the real binary).
        run_in_lines=[('compute_angular_rdf', [RDF_CUTOFF, 21, 21, BASE_N_STEPS])],
        expected_output_files=['angular_rdf.out'],
        parse_check=lambda p: _check_columns(p, ncols=3)),
    CommandIOCase(
        name='compute_msd', run_in_lines=[('compute_msd', [1, 5])],
        expected_output_files=['msd.out'], parse_check=_check_msd_format),
    CommandIOCase(
        name='compute_sdc', run_in_lines=[('compute_sdc', [1, 5])],
        expected_output_files=['sdc.out'], parse_check=lambda p: _check_columns(p, ncols=7)),
    CommandIOCase(
        name='compute_dos', run_in_lines=[('compute_dos', [1, 5, 400.0])],
        expected_output_files=['mvac.out', 'dos.out'],
        parse_check=lambda p: _check_columns(p, ncols=4)),
    CommandIOCase(
        name='compute_orientorder', n_groups=0,
        run_in_lines=[('compute_orientorder', [BASE_N_STEPS, 'cutoff', SAFE_CUTOFF, 1, 4, 0, 0, 0])],
        expected_output_files=['orientorder.out']),
    CommandIOCase(
        name='compute_cluster', repeat=(2, 2, 2),
        run_in_lines=[('compute_cluster', [BASE_N_STEPS, RDF_CUTOFF, 'histo', 4])],
        expected_output_files=['cluster.out'],
        parse_check=lambda p: _check_columns(p, ncols=11)),
    CommandIOCase(
        name='compute', n_groups=1, run_in_lines=[('compute', [0, 1, 1, 'temperature'])],
        expected_output_files=['compute.out'], parse_check=lambda p: _check_columns(p, ncols=3)),
    CommandIOCase(
        name='compute_chunk',
        run_in_lines=[('compute_chunk', [5, 5, 'bin/1d', 'z', 'lower', 1.0, 'temperature'])],
        expected_output_files=['compute_chunk.out']),
    CommandIOCase(
        name='compute_cohesive', skip_base_block=True,
        run_in_lines=[('compute_cohesive', [0.99, 1.01, 6])],
        expected_output_files=['cohesive.out'], parse_check=lambda p: _check_columns(p, ncols=2)),
]

_COMMANDS = {case.name: case for case in COMPUTE_COMMAND_CASES}


def _combined(name, *commands):
    return combine_io_cases(name, [_COMMANDS[command] for command in commands])


_C = ('bulk_C', 'nep')
_BTO = ('bulk_perovskite', 'nep')
_Q1 = ('bulk_perovskite', 'qnep_mode1')
_Q2 = ('bulk_perovskite', 'qnep_mode2')
_WATER_Q2 = ('bulk_water', 'qnep_mode2')
_COMPUTE_CASES = [
    _combined('structure', 'compute_rdf', 'compute_sro', 'compute_cna',
              'compute_adf', 'compute_angular_rdf', 'compute_cluster'),
    _combined('transport', 'compute_msd', 'compute_sdc', 'compute_dos'),
    _combined('local', 'compute_orientorder', 'compute', 'compute_chunk'),
    _COMMANDS['compute_cohesive'],
]
_COMPUTE_MODELS = {
    'structure': (_C, _Q1, _WATER_Q2),
    'transport': (_C, _Q1, _WATER_Q2),
    'local': (_BTO, _WATER_Q2),
    'compute_cohesive': (_C,),
}


@io_command_cases(_COMPUTE_CASES, lambda case: _COMPUTE_MODELS[case.name])
def test_command_io(tmp_path, structure, structure_name, model_path, model_type, gpumd_command,
                     case):
    run_and_check(tmp_path, structure, model_path, model_type, gpumd_command, case)


@io_models(CHARGE_MODELS)
def test_compute_dpdt(tmp_path, structure, model_type, model_path, gpumd_command):
    case = CommandIOCase(
        name='compute_dpdt', run_in_lines=[('compute_dpdt', 1)],
        expected_output_files=['dpdt.out'], parse_check=_check_dpdt_format)
    run_and_check(tmp_path, structure, model_path, model_type, gpumd_command, case)


# Cluster's interval error is already checked by test_compute_cluster.py.
TOO_LONG_SAMPLING_INTERVALS = [
    ('compute_rdf', [RDF_CUTOFF, 50, BASE_N_STEPS + 1],
     'RDF sampling interval should not exceed the number of MD steps'),
    ('compute_angular_rdf', [RDF_CUTOFF, 21, 21, BASE_N_STEPS + 1],
     'Angular RDF sampling interval should not exceed the number of MD steps'),
]


@pytest.mark.parametrize(
    'keyword, args, expected_message', TOO_LONG_SAMPLING_INTERVALS,
    ids=[case[0] for case in TOO_LONG_SAMPLING_INTERVALS])
@io_models((_C,))
def test_sampling_interval_beyond_the_run_is_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command, keyword, args,
        expected_message):
    """A sampling interval longer than the run would collect nothing, so GPUMD refuses it rather
    than writing an empty file. The message is asserted alongside the exit code, since a test
    that passes because gpumd died for an unrelated reason is worse than no test."""
    case = CommandIOCase(
        name=f'{keyword}_interval_too_long', repeat=(2, 2, 2),
        run_in_lines=[(keyword, args)], expected_output_files=[])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    output = result.stdout + result.stderr
    assert result.returncode != 0, f'{keyword} {args} unexpectedly succeeded'
    assert expected_message in output, (
        f'{keyword} {args} did not report {expected_message!r}\n{output}')


def _number_of_types(structure):
    """The number of atom types GPUMD reads from model.xyz, which calorine writes from the
    species present in the structure."""
    return len(set(structure.get_chemical_symbols()))


@io_models((_C, _Q1))
def test_angular_rdf_accepts_an_atom_type_pair(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """The optional `atom type1 type2` triple adds a partial angular RDF as a fourth column, on
    top of the three the whole-system measurement writes. Type 0 exists in every structure of
    this suite, so the same pair works throughout."""
    case = CommandIOCase(
        name='compute_angular_rdf_pair', repeat=(2, 2, 2),
        run_in_lines=[
            ('compute_angular_rdf', [RDF_CUTOFF, 21, 21, BASE_N_STEPS, 'atom', 0, 0])],
        expected_output_files=['angular_rdf.out'],
        parse_check=lambda p: _check_columns(p, ncols=4))
    run_and_check(tmp_path, structure, model_path, model_type, gpumd_command, case)


_TYPE_COUNT_SENTINEL = '__TYPE_COUNT__'

# A type index equal to the number of types is the first one out of range, so these two cases are
# what distinguishes `>= number_of_types` from `> number_of_types`.
ANGULAR_RDF_INVALID_OPTIONS = [
    ('incomplete_triple', ['atom', 0],
     'Optional arguments for compute_angular_rdf should be specified as atom type1 type2'),
    ('type1_equals_the_type_count', ['atom', _TYPE_COUNT_SENTINEL, 0],
     'atom type index1 should be less than number of atomic types'),
    ('type2_equals_the_type_count', ['atom', 0, _TYPE_COUNT_SENTINEL],
     'atom type index2 should be less than number of atomic types'),
]


@pytest.mark.parametrize(
    'options, expected_message', [case[1:] for case in ANGULAR_RDF_INVALID_OPTIONS],
    ids=[case[0] for case in ANGULAR_RDF_INVALID_OPTIONS])
@io_models((_C, _Q1))
def test_invalid_angular_rdf_options_are_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command, options, expected_message):
    """The optional arguments of compute_angular_rdf come in triples and name types the model
    actually has. The message is asserted alongside the exit code, since a test that passes
    because gpumd died for an unrelated reason is worse than no test."""
    type_count = _number_of_types(structure)
    options = [type_count if option == _TYPE_COUNT_SENTINEL else option for option in options]
    case = CommandIOCase(
        name='compute_angular_rdf_invalid', repeat=(2, 2, 2),
        run_in_lines=[
            ('compute_angular_rdf', [RDF_CUTOFF, 21, 21, BASE_N_STEPS, *options])],
        expected_output_files=[])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    output = result.stdout + result.stderr
    assert result.returncode != 0, f'compute_angular_rdf {options} unexpectedly succeeded'
    assert expected_message in output, (
        f'compute_angular_rdf {options} did not report {expected_message!r}\n{output}')


def test_cohesive_relaxed_lj_pairs(tmp_path, gpumd_command):
    """Each scan point starts from two independent LJ pairs in the original cell."""
    import subprocess

    (tmp_path / 'model.xyz').write_text(
        '4\nLattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
        'Ar 2 2 2\nAr 2.99 2 2\nAr 7 7 7\nAr 8.1705 7 7\n')
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n0.1 1.0 1.17\n')
    (tmp_path / 'run.in').write_text('potential potential.txt\ncompute_cohesive 0.999 1.001 0\n')
    result = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True,
                            timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    # FIRE relaxes the compressed first pair to -epsilon at every scale. The second
    # pair starts inside the cutoff only at 0.999, where it contributes another -epsilon.
    curve = np.loadtxt(tmp_path / 'cohesive.out')
    assert curve.shape == (3, 2)
    np.testing.assert_array_equal(curve[:, 0], [0.999, 1.0, 1.001])
    np.testing.assert_allclose(curve[:, 1], [-0.2, -0.1, -0.1], rtol=0, atol=1e-6)


@pytest.mark.parametrize('scale, expected', [
    (1.0, [151.42453, 76.42211, 56.44935]),
    (0.99, [161.02470, 82.32904, 57.00303]),
])
def test_elastic_cubic_symmetry(tmp_path, gpumd_command, scale, expected):
    """A relaxed cubic SW silicon crystal has three independent elastic constants."""
    from pathlib import Path
    import shutil
    import subprocess

    root = Path(__file__).resolve().parents[2]
    fixture = root / 'tests/regression/gpumd/fixtures/systems/t10_si_elastic.xyz'
    if scale == 1.0:
        shutil.copyfile(fixture, tmp_path / 'model.xyz')
    else:
        from ase.io import read, write
        atoms = read(fixture)
        atoms.set_cell(atoms.cell * scale, scale_atoms=True)
        write(tmp_path / 'model.xyz', atoms, format='extxyz')
    shutil.copyfile(root / 'potentials/sw/Si_Stillinger_1985.txt', tmp_path / 'potential.txt')
    (tmp_path / 'run.in').write_text('potential potential.txt\ncompute_elastic 0.01\n')
    result = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True,
                            timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    C = np.loadtxt(tmp_path / 'elastic.out')
    assert C.shape == (6, 6) and np.isfinite(C).all()
    # Cubic symmetry and positive elastic energy. The finite deformation
    # method has strain/truncation and force-minimization errors. These are
    # symmetry checks, not a new tolerance for the differential comparison.
    c11 = np.diag(C)[:3].mean()
    c12 = np.array([C[i, j] for i in range(3) for j in range(3) if i != j]).mean()
    c44 = np.diag(C)[3:].mean()
    reference = np.zeros((6, 6))
    reference[:3, :3] = c12
    np.fill_diagonal(reference, [c11] * 3 + [c44] * 3)
    np.testing.assert_allclose(C, reference, rtol=0.02, atol=1.0)
    assert c11 > abs(c12) and c11 + 2 * c12 > 0 and c44 > 0
    # Relaxed energy Hessian in the reference volume, extrapolated from
    # central differences at h=0.001 and 0.0005. Compression distinguishes
    # the nominal stress derivative from the Cauchy stress derivative.
    np.testing.assert_allclose([c11, c12, c44], expected, rtol=0, atol=0.05)
    np.testing.assert_array_equal(C, C.T)
