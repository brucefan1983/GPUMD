from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple


@dataclass
class Case:
    name: str
    group: str
    files: dict
    outputs: Tuple[str, ...] = ('state.xyz', 'restart.xyz', 'thermo.out')
    partitions: Tuple[int, ...] = (3,)
    axis: str = 'x'
    quick: bool = False
    minimum: int = 2
    maximum: int = 8
    kind: str = 'distributed'
    reason: str = ''
    verify: Optional[Callable] = None
    limits: dict = field(default_factory=dict)
    spec: dict = field(default_factory=dict)
    repeat: bool = False
    feature: str = ''


PROPERTIES = 'precision double mass velocity force potential virial group_labels unwrapped_position'
