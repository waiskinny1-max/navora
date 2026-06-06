from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class Operator(Generic[T]):
    name: str
    fn: Callable[[T], T]
    tags: tuple[str, ...] = field(default_factory=tuple)
    cost: float = 1.0

    def apply(self, candidate: T) -> T:
        return self.fn(candidate)
