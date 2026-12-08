"""Exercise the production Spin model parser without CUDA or text normalization."""
import math
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def codec(tmp_path_factory):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('C++ compiler unavailable')
    root = tmp_path_factory.mktemp('spin-codec')
    main = root / 'main.cpp'
    main.write_text('''#include "utilities/nep_io/nep_spin_model_file.cuh"
#include <fstream>
#include <cstdlib>
#include <iomanip>
#include <iostream>
int main(int argc, char** argv) {
  std::ifstream input(argv[1]);
  NEP_Spin_Model_File model;
  std::string error;
  if (!model.read(input, error)) { std::cerr << error; return 1; }
  if (!NEP_Spin_Model_File::is_spin_model(argv[1])) {
    std::cerr << "Spin model was not recognized"; return 2;
  }
  std::cout << std::setprecision(17);
  if (argc == 6) {
    const double spin[] = {std::atof(argv[3]), std::atof(argv[4]), std::atof(argv[5])};
    double mforce[3];
    const auto energy = evaluate_spin_wall(model.spin_walls.at(std::atoi(argv[2])), spin, mforce);
    std::cout << energy << ' ' << mforce[0] << ' ' << mforce[1] << ' ' << mforce[2] << '\\n';
    return 0;
  }
  auto dump = [](const char* name, const auto& values) {
    std::cout << name;
    for (auto value : values) std::cout << ' ' << value;
    std::cout << '\\n';
  };
  dump("energy_reference", model.energy_reference);
  dump("parameters", model.parameters);
  dump("q_scaler", model.q_scaler);
  dump("spin_cutoff", model.spin_cutoff);
  dump("spin_type", model.spin_type);
  std::cout << "dimensions " << model.dim_struct << ' ' << model.dim_spin << '\\n';
  std::cout << "zbl " << model.enable_zbl << ' ' << model.zbl_rc_inner << ' '
            << model.zbl_rc_outer << ' ' << model.typewise_cutoff_zbl_factor << '\\n';
}
''')
    binary = root / 'codec'
    subprocess.run([compiler, '-std=c++14', '-pedantic-errors', '-I' + str(ROOT / 'src'), '-x', 'c++',
        str(main), str(ROOT / 'src/utilities/nep_io/nep_spin_model_file.cu'),
        str(ROOT / 'src/utilities/nep_io/nep_file.cu'), '-o', str(binary)], check=True)
    return binary


def parse(codec, path, model):
    path.write_text(model)
    result = subprocess.check_output([codec, path], text=True)
    return {line.split()[0]: list(map(float, line.split()[1:])) for line in result.splitlines()}


def float32(value):
    return struct.unpack('f', struct.pack('f', float(value)))[0]


@pytest.mark.parametrize('name,dimension,legacy_count,canonical_count', [
    ('c3l2s2',64,7270,7498), ('c2l4s4',70,8151,8303), ('c1l0s1',32,4081,4157)])
def test_spin_model(codec, tmp_path, name, dimension, legacy_count, canonical_count):
    model = (Path(__file__).parent/'fixtures/nep_spin'/(name+'.nep')).read_text()
    parsed = parse(codec,tmp_path/'model.nep',model)
    assert parsed['dimensions'] == [30,dimension-30]
    assert len(parsed['parameters']) == canonical_count
    assert len(parsed['q_scaler']) == dimension
    assert parsed['spin_type'] == [1,0,0]


@pytest.mark.parametrize('old,new', [
    ('spin_version 1','spin_version 2'),
    ('spin_version 1','spin_version 1.0'),
    ('spin_soc 1','spin_soc 0'),
    ('spin_order 2','spin_order 5'),
    ('spin_l_max 2','spin_l_max 5'),
    ('spin_basis_size 8','spin_basis_size 7'),
    ('spin_basis_size 8','spin_basis_size 13'),
    ('spin_type Fe','spin_dof_type Fe'),
])
def test_spin_reject_invalid(codec,tmp_path,old,new):
    model = (Path(__file__).parent/'fixtures/nep_spin/c3l2s2.nep').read_text()
    path = tmp_path/'invalid.nep';path.write_text(model.replace(old,new))
    result=subprocess.run([codec,path],capture_output=True,text=True)
    assert result.returncode == 1 and result.stderr


@pytest.mark.parametrize('channels,rank,order,dimension,legacy_projection', [
    (3,2,2,61,87), (1,3,2,44,36), (1,4,4,58,98), (2,1,4,42,54)])
def test_spin_nosoc_layout(codec,tmp_path,channels,rank,order,dimension,legacy_projection):
    template=(Path(__file__).parent/'fixtures/nep_spin/c3l2s2.nep').read_text().split('@ parameters')[0]
    for old,new in [('spin_soc 1','spin_soc 0'),('spin_compress 3',f'spin_compress {channels}'),
                    ('spin_l_max 2',f'spin_l_max {rank}'),('spin_order 2',f'spin_order {order}')]:
        template=template.replace(old,new)
    delta = (9 * 9 - 5) * channels
    legacy_count=3*32*(dimension+2)+1+810+legacy_projection
    canonical_count=legacy_count+delta
    # Legacy parameter block auto-expands into canonical independent layout.
    model_leg=template+f'@ parameters {legacy_count}\n'+'0\n'*legacy_count+f'@ q_scaler {dimension}\n'+'1\n'*dimension
    parsed_leg=parse(codec,tmp_path/'nosoc_leg.nep',model_leg)
    assert parsed_leg['dimensions']==[30,dimension-30]
    assert len(parsed_leg['parameters'])==canonical_count
    # Direct canonical independent parameter block loads without expansion, including spin_basis_size != basis_size_angular.
    template += 'spin_radial independent\n'
    model_ind=template+f'@ parameters {canonical_count}\n'+'0\n'*canonical_count+f'@ q_scaler {dimension}\n'+'1\n'*dimension
    parsed_ind=parse(codec,tmp_path/'nosoc_ind.nep',model_ind)
    assert len(parsed_ind['parameters'])==canonical_count
    sb_count = canonical_count - 9 * channels * 9 + 9 * channels * 7
    model_sb=template.replace('spin_basis_size 8','spin_basis_size 6')+f'@ parameters {sb_count}\n'+'0\n'*sb_count+f'@ q_scaler {dimension}\n'+'1\n'*dimension
    parsed_sb=parse(codec,tmp_path/'nosoc_sb6.nep',model_sb)
    assert len(parsed_sb['parameters'])==sb_count


@pytest.mark.parametrize('name', ['c3l2s2', 'c2l4s4', 'c1l0s1', 'c3l2s2_fege'])
def test_parameter_and_scaler_order(codec, tmp_path, name):
    model = (Path(__file__).parent/'fixtures/nep_spin'/(name+'.nep')).read_text()
    parsed = parse(codec, tmp_path/'model.nep', model)
    lines = model.splitlines()
    # q_scaler matches verbatim
    qa = next(i for i,l in enumerate(lines) if l.startswith('@ q_scaler '))
    qcount = int(lines[qa].split()[2])
    assert parsed['q_scaler'] == [float32(v) for v in lines[qa+1:qa+1+qcount]]
    # Legacy parameters contract c_angular @ radial_mix into canonical independent layout, and canonical roundtrip is verbatim.
    pa = next(i for i,l in enumerate(lines) if l.startswith('@ parameters '))
    pcount = int(lines[pa].split()[2])
    raw = [float(v) for v in lines[pa+1:pa+1+pcount]]
    types = int(lines[0].split()[1])
    channels = int(next(l.split()[1] for l in lines if l.startswith('spin_compress ')))
    na = int(next(l.split()[2] for l in lines if l.startswith('n_max '))) + 1
    bs = int(next(l.split()[1] for l in lines if l.startswith('spin_basis_size '))) + 1
    nr = int(next(l.split()[1] for l in lines if l.startswith('n_max '))) + 1
    br = int(next(l.split()[1] for l in lines if l.startswith('basis_size '))) + 1
    neurons = int(next(l.split()[1] for l in lines if l.startswith('ann ')))
    ann_count = (qcount + 2) * neurons * types + 1
    rad_count = types * types * nr * br
    ang_count = types * types * na * bs
    base_count = ann_count + rad_count + ang_count
    expected = [float32(v) for v in raw[:base_count]]
    for pair in range(types * types):
        for c in range(channels):
            for k in range(bs):
                s = sum(raw[ann_count + rad_count + (pair * na + a) * bs + k] *
                        raw[base_count + a * channels + c] for a in range(na))
                expected.append(float32(s))
    expected.extend(float32(v) for v in raw[base_count + na * channels:])
    assert parsed['parameters'] == expected
    # Direct canonical block roundtrips bit-for-bit verbatim.
    canon = model.split('@ parameters')[0] + f'spin_radial independent\n@ parameters {len(expected)}\n' + '\n'.join(f'{v:.17g}' for v in expected) + '\n' + '\n'.join(lines[qa:]) + '\n'
    parsed_canon = parse(codec, tmp_path/'canon.nep', canon)
    assert parsed_canon['parameters'] == expected


@pytest.mark.parametrize('old,new', [
    ('spin_version 1', 'spin_version 1\nspin_version 1'),
    ('spin_version 1\n', ''),
    ('spin_type Fe', 'spin_type Fe Fe'),
    ('spin_type Fe', 'spin_type Unknown'),
    ('spin_cutoff 6', 'spin_cutoff 0'),
    ('spin_cutoff 6', 'spin_cutoff 2.999'),
    ('spin_cutoff 6', 'spin_cutoff 6 2.999 6'),
    ('spin_cutoff 6', 'spin_cutoff 7'),
    ('ann 32 0', 'ann 32 1'),
    ('spin_scaler 1','spin_scaler 0'),
    ('energy_reference','unknown_reference'),
    ('@ q_scaler 64', '@ q_scaler 63'),
    ('format_version 1', 'format_version 2'),
    ('model nep_spin', 'model nep_spin\nzbl 0 0'),
])
def test_model_validation(codec,tmp_path,old,new):
    model = (Path(__file__).parent/'fixtures/nep_spin/c3l2s2.nep').read_text()
    assert old in model
    path=tmp_path/'invalid.nep';path.write_text(model.replace(old,new))
    result=subprocess.run([codec,path],capture_output=True,text=True)
    assert result.returncode == 1 and result.stderr


@pytest.mark.parametrize("angular,minimum", [
    ("2 0 0 0 1 0 0", 3), ("2 0 0 0 0 1 0", 3), ("3 0 0 0 0 0 1", 4),
])
def test_structural_rank_for_mixed_invariants(codec, tmp_path, angular, minimum):
    model = (Path(__file__).parent / 'fixtures/nep_spin/c3l2s2.nep').read_text()
    path = tmp_path / "rank.nep"
    path.write_text(model.replace("l_max 4 2 0\n", f"l_max {angular}\n"))
    result = subprocess.run([codec, path], capture_output=True, text=True)
    assert result.returncode == 1
    assert f"structural l_max >= {minimum}" in result.stderr


def test_defaults_and_zbl(codec,tmp_path):
    model=(Path(__file__).parent/'fixtures/nep_spin/c3l2s2.nep').read_text()
    model=model.replace('spin_type Fe\n','').replace('model nep_spin\n','model nep_spin\nzbl 1 2 0.75\n')
    parsed=parse(codec,tmp_path/'model.nep',model)
    assert parsed['spin_type']==[1,1,1]
    assert parsed['zbl']==[1,1,2,.75]


def test_spin_cutoff_lower_bound(codec, tmp_path):
    model = (Path(__file__).parent/'fixtures/nep_spin/c3l2s2.nep').read_text()
    for cutoff, expected in [('3', [3, 3, 3]), ('3 4 6', [3, 4, 6])]:
        parsed = parse(codec, tmp_path/'cutoff.nep', model.replace('spin_cutoff 6', 'spin_cutoff '+cutoff))
        assert parsed['spin_cutoff'] == expected


@pytest.mark.parametrize('metadata', [
    'spin_wall 0 0 4 2',
    'spin_wall auto 1 2 4 2 0 0 0 0 0 0 0',
    'spin_wall 0 0 4 -2  0 0 0 0  0 0 0 0',
    'spin_wall nan 2 0 0  0 0 0 0  0 0 0 0',
    'spin_wall 0 0 0 2  0 0 0 0  0 0 0 0',
    'spin_wall 0 0 4 2  0 0 4 1  0 0 0 0',
    'spin_wall 4 1 4 2  0 0 0 0  0 0 0 0',
    'spin_wall 0 0 4 2  0 0 0 0  0 0 0 0\nspin_wall 0 0 4 2  0 0 0 0  0 0 0 0',
])
def test_spin_wall_model_rejects_invalid(codec, tmp_path, metadata):
    model = (Path(__file__).parent/'fixtures/nep_spin/c3l2s2.nep').read_text()
    path = tmp_path/'invalid.nep'
    path.write_text(model.replace('spin_type Fe\n', f'spin_type Fe\n{metadata}\n'))
    result = subprocess.run([codec, path], capture_output=True, text=True)
    assert result.returncode == 1 and 'spin_wall' in result.stderr


def test_spin_wall_energy_and_gradient(codec, tmp_path):
    model = (Path(__file__).parent/'fixtures/nep_spin/c3l2s2.nep').read_text()
    path = tmp_path/'walls.nep'

    def evaluate(spin, index=0):
        return list(map(float, subprocess.check_output(
            [codec, path, str(index), *map(str, spin)], text=True).split()))

    path.write_text(model)
    assert evaluate((3, 4, 0)) == [0.0] * 4
    path.write_text(model.replace('spin_type Fe\n', 'spin_type Fe\n'
                                  'spin_wall 2 1.5 4 3  0 0 0 0  0 0 0 0\n'))

    def energy(spin):
        radius = math.hypot(*spin)
        return max(0, radius - 4)**3 + max(0, 1 - radius**2 / 4)**3

    for spin in ((3, 4, 0), (.5, -.6, -.7), (0, 0, 0), (2, 0, 0), (0, 4, 0), (0, 3, 0)):
        expected = [energy(spin)]
        for d in range(3):
            minus, plus = list(spin), list(spin)
            minus[d] -= 1e-5
            plus[d] += 1e-5
            expected.append((energy(minus) - energy(plus)) / 2e-5)
        assert evaluate(spin) == pytest.approx(expected, abs=1e-9)
        assert evaluate(tuple(-s for s in spin)) == pytest.approx([expected[0], *(-f for f in expected[1:])], abs=1e-9)
        assert evaluate(spin, index=1) == [0.0] * 4

    path.write_text(model.replace('spin_type Fe\n', 'spin_type Fe\n'
                                  'spin_wall 1e-180 1 0 0  0 0 0 0  0 0 0 0\n'))
    assert evaluate((5e-181, 0, 0))[1:] == pytest.approx([0.5625, 0.0, 0.0])

def test_equal_length_radial_layouts(codec, tmp_path):
    # One type, one basis function and one angular channel: 2 * 3 != 3.
    header = """nep 1 Fe
format_version 1
model nep_spin
spin_version 1
cutoff 5 4 16 16
n_max 0 0
basis_size 0 0
l_max 2 0 0
ann 1 0
spin_basis_size 0
spin_l_max 0
spin_compress 1
spin_order 1
spin_soc 1
spin_scaler 1
spin_cutoff 4
energy_reference 0
"""
    # Three structural and two magnetic coordinates, followed by one shared bias.
    dim = 5
    base = (dim + 2) + 1
    params = [0] * base + [1, 2, 3, 1]
    blocks = (f'@ parameters {len(params)}\n' + ''.join(f'{v}\n' for v in params) +
              f'@ q_scaler {dim}\n' + '1\n' * dim)
    path = tmp_path / 'equal.nep'
    old = parse(codec, path, header + blocks)
    new = parse(codec, path, header + 'spin_radial independent\n' + blocks)
    assert old['parameters'][base + 2] == 6
    assert new['parameters'][base + 2] == 3
