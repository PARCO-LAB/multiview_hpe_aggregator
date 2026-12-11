"""Parameters from `section.name=value` strings (INI section [BEVIBE] or --set on the command line)."""
import dataclasses
from typing import Iterable, Tuple

from .aggregator import Params


def _cast(old, value: str):
    if isinstance(old, bool):
        v = value.strip().lower()
        if v in ('1', 'true', 'yes', 'on'):
            return True
        if v in ('0', 'false', 'no', 'off'):
            return False
        raise ValueError('not a boolean: %r' % value)
    if isinstance(old, int):
        return int(value)
    if isinstance(old, float):
        return float(value)
    return value.strip()


def apply(params: Params, items: Iterable[Tuple[str, str]]) -> Params:
    for key, value in items:
        section, _, name = key.strip().partition('.')
        group = getattr(params, section, None)
        if group is None or not dataclasses.is_dataclass(group) or not hasattr(group, name):
            raise KeyError('unknown parameter %r (expected assoc.*, fusion.*, track.*)' % key)
        setattr(group, name, _cast(getattr(group, name), value))
    return params


def parse_sets(sets: Iterable[str]):
    out = []
    for s in sets:
        k, sep, v = s.partition('=')
        if not sep:
            raise ValueError('expected key=value, got %r' % s)
        out.append((k, v))
    return out


def describe(params: Params) -> dict:
    return dataclasses.asdict(params)
