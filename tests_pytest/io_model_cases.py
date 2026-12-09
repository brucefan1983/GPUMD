"""Explicit model/structure matrices for the command IO tests.

Use the actual fixture registry rather than its Cartesian product. The smaller
matrices apply only to checks whose primary oracle does not depend on the PES.
All numerical, model-specific and geometry-specific tests can use ALL_MODELS
or the complete appropriate subset instead.
"""

import pytest

from conftest import _MODEL_FILES


ALL_MODELS = tuple(_MODEL_FILES)
NEUTRAL_MODELS = tuple(pair for pair in ALL_MODELS if pair[1] == 'nep')
CHARGE_MODELS = tuple(pair for pair in ALL_MODELS if pair[1].startswith('qnep_'))
CRYSTAL_MODELS = tuple(pair for pair in ALL_MODELS
                       if pair[0] in ('bulk_C', 'bulk_perovskite'))

# Single-species triclinic, multi-species orthogonal, liquid and both charge modes.
# Retain a neutral multi-species crystal as well as the single-species model.
REPRESENTATIVE_MODELS = (
    ('bulk_C', 'nep'),
    ('bulk_perovskite', 'nep'),
    ('bulk_water', 'qnep_mode1'),
    ('bulk_perovskite', 'qnep_mode2'),
)

# Grammar/file-state checks do not need a sweep of PES implementations.
PARSER_MODELS = (
    ('bulk_C', 'nep'),
    ('bulk_perovskite', 'qnep_mode1'),
)

# Preserve the original boundaries for 1, 2 and 3 distinct atom types.
TYPE_COUNT_MODELS = (
    ('bulk_C', 'nep'),
    ('bulk_water', 'qnep_mode2'),
    ('bulk_perovskite', 'qnep_mode1'),
)


def _checked_pairs(pairs):
    pairs = tuple(pairs)
    if not pairs or len(set(pairs)) != len(pairs) or not set(pairs) <= set(ALL_MODELS):
        raise ValueError(f'Invalid or duplicate IO model pairs: {pairs!r}')
    return pairs


def io_models(pairs=ALL_MODELS):
    """Parametrize the two existing fixture dependencies jointly, without skips."""
    return pytest.mark.parametrize(
        'structure_name, model_type',
        [pytest.param(*pair, id='-'.join(pair)) for pair in _checked_pairs(pairs)],
    )


def io_command_cases(cases, models_for_case):
    """Select valid pairs separately for each command; keep readable case IDs."""
    return pytest.mark.parametrize(
        'structure_name, model_type, case',
        [pytest.param(*pair, case, id='-'.join((*pair, case.name)))
         for case in cases for pair in _checked_pairs(models_for_case(case))],
    )
