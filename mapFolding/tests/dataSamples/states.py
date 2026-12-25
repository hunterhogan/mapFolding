"""Computation states that observe an algorithm.

(AI generated docstring)
"""
from __future__ import annotations

from mapFolding.dataBaskets import StateMapFolding
from typing import Any, override
import dataclasses

@dataclasses.dataclass
class StateMapFoldingOffsets(StateMapFolding):
	"""Record in `offsetMaximum` the largest offset that an algorithm assigns to `gap1ndex` or `gap1ndexCeiling`.

	(AI generated docstring)
	"""

	offsetMaximum: int = 0

	@override
	def __setattr__(self, name: str, value: Any) -> None:
		super().__setattr__(name, value)
		if name in {'gap1ndex', 'gap1ndexCeiling'}:
			super().__setattr__('offsetMaximum', max(self.offsetMaximum, int(value)))
