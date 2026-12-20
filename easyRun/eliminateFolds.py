from __future__ import annotations

from mapFolding.basecamp import eliminateFolds
from mapFolding.kitTerminal import printEasyRunHeader
from mapFolding.oeis import makeMapShape, printEasyRunBenchmark, updateValuesKnown
from typing import TYPE_CHECKING
import time

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit
	from mapFolding.oeis import OEISid
	from os import PathLike

if __name__ == "__main__":

	pathLikeWrite: PathLike[str] | None = None
	oeisID: OEISid = "A001417"
	flow: str = "crease"  # 'crease' requires (2,) * n with n >= 4.
	flow = "constraintPropagation"
	CPUlimit: ConcurrencyLimit = .5

	printEasyRunHeader(oeisID, flow)
	ratio: int = 0

	for n in range(6, 7):
		mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
		timeStart: float = time.perf_counter()
		computed: int = eliminateFolds(mapShape=mapShape, pathLikeWrite=pathLikeWrite, CPUlimit=CPUlimit, flow=flow)

		printEasyRunBenchmark(oeisID, n, computed, timeStart, ratio=ratio)
		updateValuesKnown(oeisID, {n: computed})
