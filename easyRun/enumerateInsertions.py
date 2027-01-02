from __future__ import annotations

from mapFolding.algorithms import insertion
from mapFolding.beDRY import getTotalLeaves, mapShapeIs2上nDimensions
from mapFolding.dataStructures import makeGroupsExchange, makeGroupsReverse
from mapFolding.kitTerminal import printEasyRunHeader
from mapFolding.oeis import makeMapShape, printEasyRunBenchmark
from time import perf_counter
from typing import TYPE_CHECKING
import time

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit
	from mapFolding.theTypes import 形ArrayTotalLeaves2D

if __name__ == '__main__':
	flow = 'insertion'
	ratio: int = 0

	oeisID = 'A001416'
	oeisID = 'A195646'
	oeisID = 'A001417'
	oeisID = 'A001418'
	oeisID = 'A001415'
	oeisID = 'A000136'

	CPUlimit: ConcurrencyLimit = -2

	n: int = 10
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)

	printEasyRunHeader(oeisID, flow)

	timeStart: float = time.perf_counter()

	foldings: 形ArrayTotalLeaves2D = insertion.doTheNeedful(mapShape, CPUlimit)

	if mapShapeIs2上nDimensions(mapShape):
		foldings = makeGroupsExchange(foldings, mapShape)
	else:
		foldings = makeGroupsReverse(foldings)
	totalFolds: int = len(foldings) * getTotalLeaves(mapShape)

	printEasyRunBenchmark(oeisID, n, totalFolds, timeStart, ratio=ratio)
