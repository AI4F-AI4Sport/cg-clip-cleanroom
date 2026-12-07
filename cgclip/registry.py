from __future__ import annotations

from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, T] = {}

    def register(self, key: str) -> Callable[[T], T]:
        def deco(obj: T) -> T:
            if key in self._items:
                raise KeyError(f"{self.name}: '{key}' already registered")
            self._items[key] = obj
            return obj

        return deco

    def get(self, key: str) -> T:
        if key not in self._items:
            raise KeyError(f"{self.name}: unknown '{key}'; available: {sorted(self._items)}")
        return self._items[key]

    def keys(self) -> list[str]:
        return sorted(self._items)


DATASET_BUILDERS: Registry = Registry(
    "dataset_builder"
)  # "mars","ilidsvid","synthetic" -> build_index(root, split_id, **kw)
FUSION_BLOCKS: Registry = Registry("fusion_block")  # "a","b","c" -> nn.Module class
