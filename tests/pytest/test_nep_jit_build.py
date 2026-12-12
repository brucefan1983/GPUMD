"""Host-side regression tests for automatic NEP JIT build selection."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
MAKE = shutil.which('make')
CXX = shutil.which('g++')
PROBE = Path('main_nep/common/probe/nep_jit_probe.cu')


# Simulate a compiler/linker, not GPU computation. Reject inconsistent JIT flags,
# missing generated headers, and stale JIT objects linked without JIT libraries.
FAKE_COMPILER = r'''
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
with open(os.environ['JIT_TEST_LOG'], 'a') as log:
    print(json.dumps(args), file=log)
assert '--version' not in args
out = Path(args[args.index('-o') + 1])
if any(arg.endswith('/nep_jit_probe.cu') for arg in args):
    assert '-c' not in args
    for lib in ('-lnvrtc_static', '-lnvrtc-builtins_static', '-lnvptxcompiler_static', '-lcuda'):
        assert lib in args
    if os.environ['JIT_TEST_CAPABLE'] != '1':
        sys.exit(1)
    out.touch()
elif 'main_nep/common/embed_nep_jit.cpp' in args:
    out.write_text('#!/bin/sh\n: > "$3"\n')
    out.chmod(0o755)
elif '-c' in args:
    source = args[args.index('-c') + 1]
    jit = '-DUSE_NEP_JIT' in args
    header = Path('nep_jit_sources_generated.cuh')
    assert not jit or (source.endswith('/nep_compile.cu') and header.exists())
    out.write_text('jit' if jit else 'generic')
    if '-MF' in args:
        dep = Path(args[args.index('-MF') + 1])
        dep.write_text(f'{out}: {source}' + (f' {header}' if jit else '') + '\n')
        if jit:
            with dep.open('a') as f:
                f.write(f'{header}:\n')
else:
    if out.name in ('nep', 'nep.exe'):
        obj = next(Path(arg) for arg in args if arg.startswith('main_nep/common/nep_compile.'))
        assert (obj.read_text() == 'jit') == ('-lnvrtc_static' in args)
    out.touch()
'''


@pytest.mark.skipif(sys.platform != 'linux' or not MAKE, reason='requires Linux and GNU Make')
def test_make_jit_selection(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    shutil.copyfile(ROOT / 'src/makefile', src / 'makefile')
    for name in ('main_gpumd/main.cu', 'main_nep/nep.cu', 'main_nep/common/nep_compile.cu',
                 'main_nep/common/embed_nep_jit.cpp', 'utilities/error.cu',
                 'utilities/main_common.cu', PROBE):
        path = src / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (src / 'main_nep/common/nep_jit_sources.txt').write_text('main_nep/nep.cu\n')

    compiler = tmp_path / 'fake compiler.py'
    compiler.write_text(FAKE_COMPILER)
    command = f'{shlex.quote(sys.executable)} {shlex.quote(str(compiler))}'
    # Deliberately omit awk, sed and bash from PATH.
    tools = tmp_path / 'bin'
    tools.mkdir()
    for name in ('mktemp', 'rm', 'touch', 'cat', 'echo'):
        executable = shutil.which(name)
        if not executable:
            pytest.skip(f'{name} is unavailable')
        (tools / name).symlink_to(executable)
    env = os.environ.copy()
    for name in ('OS', 'MAKEFLAGS', 'MFLAGS', 'MAKEOVERRIDES'):
        env.pop(name, None)
    log = tmp_path / 'commands.jsonl'
    env.update(PATH=str(tools), JIT_TEST_LOG=str(log))

    def build(capable, *goals, cc=command):
        log.write_text('')
        env['JIT_TEST_CAPABLE'] = str(int(capable))
        result = subprocess.run(
            [MAKE, '-j4', 'SHELL=/bin/sh', f'CC={cc}', f'CXX={command}', *goals],
            cwd=src, env=env, text=True, capture_output=True, timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return [json.loads(line) for line in log.read_text().splitlines()]

    def probe_count(commands):
        return sum(str(PROBE) in args for args in commands)

    def compile_count(commands):
        return sum('-c' in args and 'main_nep/common/nep_compile.cu' in args for args in commands)

    obj = src / 'main_nep/common/nep_compile.o'
    header = src / 'nep_jit_sources_generated.cuh'
    previous = None
    for capable in (True, True, False, False, True):
        commands = build(capable, 'nep')
        assert probe_count(commands) == 1
        assert obj.read_text() == ('jit' if capable else 'generic')
        # A repeated build with unchanged capability is a no-op except for the probe.
        assert compile_count(commands) == int(previous != capable)
        previous = capable
    assert header.exists()

    # Model a toolkit on a GPU-less login node, with a link-only driver stub.
    # Check that both the probe and the final link receive the same toolkit paths.
    nvcc = tmp_path / 'cuda/bin/nvcc'
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text(f'#!/bin/sh\nexec {command} "$@"\n')
    nvcc.chmod(0o755)
    libdir = nvcc.parent.parent / 'lib64'
    (libdir / 'stubs').mkdir(parents=True)
    (libdir / 'stubs/libcuda.so').touch()
    build(False, 'nep')
    commands = build(True, 'nep', cc=shlex.quote(str(nvcc)))
    probe = next(args for args in commands if str(PROBE) in args)
    link = next(args for args in commands if args[args.index('-o') + 1] == 'nep')
    expected_paths = {f'-L{libdir.resolve()}', f'-L{(libdir / "stubs").resolve()}'}
    assert expected_paths <= set(probe)
    assert expected_paths <= set(link)
    assert obj.read_text() == 'jit'

    assert probe_count(build(True, 'gpumd')) == 0
    assert probe_count(build(True, 'clean')) == 0
    assert not header.exists()
    assert not (src / 'nep_jit_enabled').exists()
    assert not (src / 'nep_jit_disabled').exists()
    assert probe_count(build(False)) == 1  # default all target
    assert obj.read_text() == 'generic'
    assert not header.exists()
    assert probe_count(build(True, 'nep', 'OS=Windows_NT')) == 0
    assert (src / 'main_nep/common/nep_compile.obj').read_text() == 'generic'


@pytest.mark.skipif(sys.platform != 'linux' or not CXX, reason='requires a host C++ compiler')
def test_jit_probe_requires_linkable_symbols(tmp_path):
    # Host-only stand-ins for CUDA headers and symbols. The test verifies that
    # optimization cannot remove the references that make a missing API fail.
    probe = ROOT / 'src' / PROBE
    groups = {
        'nvrtc.h': 'nvrtcCreateProgram nvrtcDestroyProgram nvrtcCompileProgram '
                   'nvrtcGetProgramLogSize nvrtcGetProgramLog nvrtcGetCUBINSize nvrtcGetCUBIN '
                   'nvrtcGetNumSupportedArchs nvrtcGetSupportedArchs nvrtcGetErrorString',
        'cuda.h': 'cuInit cuGetErrorString cuModuleLoadData cuModuleUnload cuModuleGetFunction cuLaunchKernel',
        'cuda_runtime.h': 'cudaGetDevice cudaSetDevice cudaGetDeviceCount cudaGetDeviceProperties '
                          'cudaGetErrorString cudaFree cudaDeviceSynchronize',
    }
    symbols = [name for names in groups.values() for name in names.split()]
    for header, names in groups.items():
        (tmp_path / header).write_text(''.join(f'extern "C" int {name}();\n' for name in names.split()))
    definitions = tmp_path / 'symbols.cpp'

    def link(version, missing=None):
        definitions.write_text(''.join(
            f'extern "C" int {name}() {{ return 0; }}\n' for name in symbols if name != missing
        ))
        return subprocess.run(
            [CXX, '-std=c++14', '-O3', f'-DCUDART_VERSION={version}', '-I', str(tmp_path),
             '-x', 'c++', str(probe), str(definitions), '-o', str(tmp_path / 'probe')],
            text=True, capture_output=True, timeout=30,
        )

    result = link(11050)
    assert result.returncode == 0, result.stderr
    result = link(11040)
    assert result.returncode != 0 and 'CUDA 11.5' in result.stderr
    for symbol in ('nvrtcGetCUBIN', 'cuModuleLoadData'):
        result = link(12090, symbol)
        assert result.returncode != 0 and symbol in result.stderr
