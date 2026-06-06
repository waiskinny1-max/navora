from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Generic, Hashable, Iterator, MutableMapping, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass(slots=True)
class LRUCache(Generic[K, V]):
    """Tiny deterministic LRU cache used by the evaluator.

    It intentionally avoids external dependencies. `max_entries <= 0` means the
    cache is unbounded, which is useful in small benchmark runs.
    """

    max_entries: int = 50_000
    _data: OrderedDict[K, V] = field(default_factory=OrderedDict)

    def __contains__(self, key: K) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: K) -> V | None:
        if key not in self._data:
            return None
        value = self._data.pop(key)
        self._data[key] = value
        return value

    def put(self, key: K, value: V) -> None:
        if key in self._data:
            self._data.pop(key)
        self._data[key] = value
        if self.max_entries > 0:
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def items(self) -> Iterator[tuple[K, V]]:
        return iter(self._data.items())
