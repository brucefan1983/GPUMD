"""Common device and executable selection for test entry points."""

import os
from pathlib import Path
from typing import Dict, Optional


def first_visible_device(variable: str) -> str:
    value = os.environ.get(variable)
    if value is None:
        return "0"
    return value.split(",", 1)[0].strip()


def resolve_device_environment(device: Optional[str]) -> Dict[str, str]:
    if device is not None:
        return {"CUDA_VISIBLE_DEVICES": device, "HIP_VISIBLE_DEVICES": device}
    return {
        "CUDA_VISIBLE_DEVICES": first_visible_device("CUDA_VISIBLE_DEVICES"),
        "HIP_VISIBLE_DEVICES": first_visible_device("HIP_VISIBLE_DEVICES"),
    }


def find_executable(repo_root, program, environ=None):
    """Use explicit paths, then src/<program>, then the repository root.

    GPUMD_COMMAND is canonical; GPUMD remains a legacy replica alias.
    An explicit nonexistent path never falls back to another binary.
    """
    env = os.environ if environ is None else environ
    keys = ('GPUMD_COMMAND', 'GPUMD') if program == 'gpumd' else ('NEP_COMMAND',)
    overrides = [Path(env[key]).expanduser().resolve() for key in keys if env.get(key)]
    if overrides:
        if any(path != overrides[0] for path in overrides[1:]):
            raise ValueError(f'Conflicting executable settings for {program}: {keys}')
        return overrides[0]
    path = repo_root / 'src' / program
    return path if path.exists() else repo_root / program


def require_executable(path):
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f'Required executable missing or not executable: {path}')
    return str(path)
