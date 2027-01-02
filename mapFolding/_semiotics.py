from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.theTypes import Leaf, Pile
	from typing import Final

#======== Origins identify the leaf and pile at zero ========

leafOrigin: Final[Leaf] = 0
"""The `leaf` at the origin of all dimensions, with `0` in every `DimensionIndex`."""

pileOrigin: Final[Pile] = 0
"""Identify the `pile` with stack index `0`."""
