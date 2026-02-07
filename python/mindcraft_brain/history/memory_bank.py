"""Trivial place-memory bank.

In-memory ``{name: [x, y, z]}`` dictionary — not persisted (matches JS behavior).
"""

from __future__ import annotations


class MemoryBank:
    """Stores named places as ``[x, y, z]`` coordinates."""

    def __init__(self) -> None:
        self._places: dict[str, list[float]] = {}

    def remember_place(self, name: str, x: float, y: float, z: float) -> None:
        """Store a named place."""
        self._places[name] = [x, y, z]

    def recall_place(self, name: str) -> list[float] | None:
        """Retrieve coordinates by name, or ``None`` if not found."""
        return self._places.get(name)

    def get_all(self) -> dict[str, list[float]]:
        """Return all stored places."""
        return dict(self._places)

    def load(self, data: dict[str, list[float]]) -> None:
        """Bulk-load places from a dictionary."""
        self._places = dict(data)

    def get_keys(self) -> list[str]:
        """Return all place names."""
        return list(self._places.keys())
