"""You can use this script to benchmark map-folding algorithms against known OEIS values."""
from __future__ import annotations

from mapFolding.basecamp import countFoldsSymmetric
from mapFolding.kitTerminal import printEasyRunHeader
from mapFolding.oeis import makeMapShape, printEasyRunBenchmark, updateValuesKnown
from typing import TYPE_CHECKING
import time

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit
	from mapFolding.oeis import OEISid
	from os import PathLike

if __name__ == '__main__':
	oeisID: OEISid = 'A007822'
	pathLikeWrite: PathLike[str] | None = None
	CPUlimit: ConcurrencyLimit = None
	flow = 'asynchronous'
	flow = 'theorem2'
	flow = 'theorem2Trimmed'
	flow = 'algorithm'
	flow = 'algorithmNumba'
	flow = 'theorem2Numba'
	flow = 'prune'
	flow = 'pruneTheorem2'
	flow = 'pruneTheorem2Trimmed'
	flow = 'pruneTheorem2Numba'

	printEasyRunHeader(oeisID, flow)
	ratio: int = 0

	for n in range(7, 9):

		mapShape: tuple[int, ...] = makeMapShape(oeisID, n)

		timeStart: float = time.perf_counter()
		totalFolds: int = countFoldsSymmetric(mapShape, flow, pathLikeWrite, CPUlimit=CPUlimit)

		printEasyRunBenchmark(oeisID, n, totalFolds, timeStart, ratio=ratio)
		updateValuesKnown(oeisID, {n: totalFolds})
