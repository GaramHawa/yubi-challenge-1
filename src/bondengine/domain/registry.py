"""Generic convention registry for live extensibility (DOM-5)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TypeVar

from bondengine.errors import BondEngineError, ErrorCode

T = TypeVar("T")


@dataclass(frozen=True)
class RegistryEntry[T]:
    """A named convention entry with metadata."""

    key: str
    item: T
    description: str


class Registry[T]:
    """Thread-safe deterministic registry mapping convention keys to implementations."""

    def __init__(self, name: str, field_name: str) -> None:
        self.name = name
        self.field_name = field_name
        self._items: dict[str, RegistryEntry[T]] = {}
        self._aliases: dict[str, str] = {}

    def register(
        self,
        key: str,
        item: T,
        description: str = "",
        aliases: tuple[str, ...] = (),
    ) -> T:
        """Register a convention under `key` with optional aliases."""
        self._items[key] = RegistryEntry(key=key, item=item, description=description)
        for alias in aliases:
            self._aliases[alias] = key
        return item

    def canonical_key(self, key: str) -> str:
        """Resolve an alias or canonical key to its registered canonical key."""
        if key in self._items:
            return key
        if key in self._aliases:
            return self._aliases[key]
        valid = sorted(self._items.keys())
        raise BondEngineError(
            code=ErrorCode.UNKNOWN_CONVENTION,
            field=self.field_name,
            message=f"Unknown {self.name} '{key}'. Valid values: {', '.join(valid)}",
            details={"value": key, "valid_values": valid},
        )

    def get(self, key: str) -> T:
        """Look up an implementation by key or alias."""
        canon = self.canonical_key(key)
        return self._items[canon].item

    def keys(self) -> list[str]:
        """Return registered canonical keys in registration order."""
        return list(self._items.keys())

    def entries(self) -> list[RegistryEntry[T]]:
        """Return all registered entries in registration order."""
        return list(self._items.values())

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key in self._items or key in self._aliases)

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)
