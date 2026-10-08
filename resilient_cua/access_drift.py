"""Deterministic UI-drift configuration for Microsoft Access benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import re
from typing import Iterable, TypeVar


class AccessDriftType(str, Enum):
    """Perturbations supported by the controlled Access fixture."""

    RELOCATION = "relocation"
    LABEL = "label"
    COLUMN_REORDER = "column-reorder"
    EXTRA_ROW = "extra-row"
    RESIZE = "resize"


_CANONICAL_ORDER = tuple(AccessDriftType)
_ALIASES = {
    "columns": AccessDriftType.COLUMN_REORDER,
    "column": AccessDriftType.COLUMN_REORDER,
    "reorder": AccessDriftType.COLUMN_REORDER,
    "extra": AccessDriftType.EXTRA_ROW,
    "row": AccessDriftType.EXTRA_ROW,
    "labels": AccessDriftType.LABEL,
    "field-resize": AccessDriftType.RESIZE,
    "size": AccessDriftType.RESIZE,
}
_T = TypeVar("_T")


def _normalise_mode(value: str) -> str:
    return re.sub(r"[-_\s]+", "-", value.casefold()).strip("-")


@dataclass(frozen=True)
class AccessDriftConfig:
    """Immutable, seedable drift profile shared by Access experiments.

    Drift is applied to the benchmark UI, never to the agent.  Namespaced
    digest-based choices make a profile reproducible even if unrelated random
    calls are later added to the environment.
    """

    modes: tuple[AccessDriftType, ...] = ()
    seed: int = 0
    intensity: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.seed, int):
            raise TypeError("Access drift seed must be an integer")
        if not 1 <= self.intensity <= 3:
            raise ValueError("Access drift intensity must be between 1 and 3")
        canonical = tuple(mode for mode in _CANONICAL_ORDER if mode in self.modes)
        if len(canonical) != len(set(self.modes)):
            raise ValueError("Access drift modes must not contain duplicates")
        if any(not isinstance(mode, AccessDriftType) for mode in self.modes):
            raise TypeError("Access drift modes must be AccessDriftType values")
        object.__setattr__(self, "modes", canonical)

    @classmethod
    def parse(
        cls,
        specification: str | None,
        *,
        seed: int = 0,
        intensity: int = 1,
    ) -> "AccessDriftConfig":
        """Parse ``none``, ``all``, or a comma-separated drift list."""

        tokens = {
            _normalise_mode(item)
            for item in (specification or "none").split(",")
            if _normalise_mode(item)
        }
        tokens.discard("none")
        if "all" in tokens:
            tokens.remove("all")
            tokens.update(mode.value for mode in _CANONICAL_ORDER)
        resolved: set[AccessDriftType] = set()
        unknown: list[str] = []
        values = {mode.value: mode for mode in _CANONICAL_ORDER}
        for token in sorted(tokens):
            mode = values.get(token) or _ALIASES.get(token)
            if mode is None:
                unknown.append(token)
            else:
                resolved.add(mode)
        if unknown:
            supported = ", ".join(mode.value for mode in _CANONICAL_ORDER)
            raise ValueError(
                f"unknown Access drift mode(s): {', '.join(unknown)}; "
                f"supported modes: {supported}"
            )
        return cls(tuple(resolved), seed=seed, intensity=intensity)

    @property
    def enabled(self) -> bool:
        return bool(self.modes)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(mode.value for mode in self.modes)

    def has(self, mode: AccessDriftType) -> bool:
        return mode in self.modes

    def _digest(self, namespace: str, value: str = "") -> bytes:
        payload = f"{self.seed}:{self.intensity}:{namespace}:{value}".encode("utf-8")
        return hashlib.sha256(payload).digest()

    def choose(self, values: Iterable[_T], namespace: str) -> _T:
        """Choose a deterministic value from the configured seed and namespace."""
        choices = tuple(values)
        if not choices:
            raise ValueError("cannot choose from an empty sequence")
        index = int.from_bytes(self._digest(namespace)[:8], "big") % len(choices)
        return choices[index]

    def permute(self, values: Iterable[_T], namespace: str) -> tuple[_T, ...]:
        """Return a deterministic seeded permutation without mutating the input."""
        original = tuple(values)
        ordered = tuple(
            sorted(
                original,
                key=lambda item: self._digest(namespace, repr(item)),
            )
        )
        # A requested reorder must actually differ, including for unlucky
        # seeds whose digest ordering happens to match the source order.
        if len(ordered) > 1 and ordered == original:
            ordered = ordered[1:] + ordered[:1]
        return ordered

    def metadata(self) -> dict[str, object]:
        """Expose the applied drift configuration as observation metadata."""
        return {
            "perturbed": self.enabled,
            "drift_modes": self.names,
            "drift_seed": self.seed,
            "drift_intensity": self.intensity,
        }
