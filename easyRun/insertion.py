from __future__ import annotations

from mapFolding.algorithms import insertion, insertion2上nDimensional
from mapFolding.beDRY import mapShapeIs2上nDimensions
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit
	from pathlib import Path

if __name__ == '__main__':
	mapShape: tuple[int, ...] = (2, 2)
	CPUlimit: ConcurrencyLimit = -2
	start: float = perf_counter()

	if mapShapeIs2上nDimensions(mapShape):
		pathFilenameAlbum: Path = insertion2上nDimensional.doTheNeedful(mapShape, CPUlimit)
	else:
		pathFilenameAlbum = insertion.doTheNeedful(mapShape, CPUlimit)

	print(f"{perf_counter() - start:.2f}")
	print(pathFilenameAlbum)
