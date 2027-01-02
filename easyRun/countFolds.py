from __future__ import annotations

from mapFolding.basecamp import countFolds
from mapFolding.kitTerminal import printEasyRunHeader
from mapFolding.oeis import makeMapShape, printEasyRunBenchmark, updateValuesKnown
from typing import TYPE_CHECKING
import time

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit
	from os import PathLike

if __name__ == '__main__':

	pathLikeWrite: PathLike[str] | None = None
	computationDivisions: int | str | None = None
	CPUlimit: ConcurrencyLimit = 2
	flow = 'numba'
	flow = 'theorem2'
	flow = 'daoOfMapFolding'
	flow = 'daoOfMapFoldingNumba'
	flow = 'theorem2Numba'
	flow = 'pNxN'

	oeisID = 'A001416'
	oeisID = 'A195646'
	oeisID = 'A001417'
	oeisID = 'A000136'
	oeisID = 'A001415'
	oeisID = 'A001418'

	printEasyRunHeader(oeisID, flow)
	ratio: int = 0

	for n in range(1, 7):

		mapShape: tuple[int, ...] = makeMapShape(oeisID, n)

		timeStart: float = time.perf_counter()
		totalFolds: int = countFolds(mapShape, flow, pathLikeWrite, CPUlimit=CPUlimit, computationDivisions=computationDivisions)

		printEasyRunBenchmark(oeisID, n, totalFolds, timeStart, ratio=ratio)
		updateValuesKnown(oeisID, {n: totalFolds})
