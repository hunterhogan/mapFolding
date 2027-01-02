from __future__ import annotations

from mapFolding.algorithms import insertion
from mapFolding.kitFilesystem import readPartsPermutations
from mapFolding.kitTerminal import printEasyRunHeader
from mapFolding.oeis import makeMapShape, printEasyRunBenchmark
from time import perf_counter
from typing import TYPE_CHECKING
import time

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit
	from pathlib import Path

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

	pathFilename: Path = insertion.doTheNeedful(mapShape, CPUlimit)

	totalFolds: int = readPartsPermutations(pathFilename)['everyFolding']

	printEasyRunBenchmark(oeisID, n, totalFolds, timeStart, ratio=ratio)
	print(pathFilename)
