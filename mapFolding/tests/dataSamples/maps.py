"""Maps with a known number of foldings, each named by the OEIS sequence and the index that `makeMapShape` converts to a map shape.

(AI generated docstring)
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.oeis import OEISid

boxOfMaps: tuple[tuple[OEISid, int], ...] = (
	('A000136', 1), ('A000136', 2), ('A000136', 3), ('A000136', 4), ('A000136', 12)
	, ('A001415', 2), ('A001415', 3), ('A001415', 6)
	, ('A001416', 2), ('A001416', 4)
	, ('A001417', 3)
	, ('A001418', 3)
	, ('A195646', 1)
)
"""Maps that a Python algorithm counts in about a second or less. Strips, the smallest maps, and three equal dimensions are each present."""

boxOfMapsLarge: tuple[tuple[OEISid, int], ...] = (('A001415', 9), ('A001416', 6), ('A001417', 5), ('A001418', 4), ('A195646', 2))
"""Maps that a compiled algorithm counts in about a second or less, and a Python algorithm counts about a hundred times slower."""
