from __future__ import annotations

from mapFolding.basecamp import countMeanders
from mapFolding.kitTerminal import printEasyRunHeader
from mapFolding.oeis import oeisName, printEasyRunBenchmark, updateValuesKnown
from research.matrixMeanders.boundaryValues import writeBoundaryValues
from typing import TYPE_CHECKING
import time

if TYPE_CHECKING:
	from mapFolding.dataBaskets import StateMeanders
	from mapFolding.oeis import OEISid
	from typing import LiteralString

if __name__ == '__main__':
	flow = 'matrixPolars'

	boxOfKind: list[LiteralString] = ['semi']
	for kind in boxOfKind:
		oeisID: OEISid = oeisName(kind)
		printEasyRunHeader(oeisID, flow)

		boxOf_n: list[int] = []
		boxOf_n.extend(range(45, 46))

		for n in boxOf_n:
			timeStart: float = time.perf_counter()

			state: StateMeanders = countMeanders(kind, n, flow)
			writeBoundaryValues(state)

			printEasyRunBenchmark(oeisID, n, state.totalMeanders, timeStart)
			updateValuesKnown(oeisID, {n: state.totalMeanders})

r"""

sudo nice -n -10 /home/hunte/mapFolding/.venv/bin/python -X faulthandler=0 -X tracemalloc=0 -X frozen_modules=on /home/hunte/mapFolding/easyRun/collectBoundaryValues.py
"""
