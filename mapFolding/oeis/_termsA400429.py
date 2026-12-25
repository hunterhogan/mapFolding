"""Compute new terms of A400429, semi-meanders by winding number.

(AI generated docstring)

`writeTriangleRows` continues the triangle from the first unknown term. A known formula gives a term when there is one, and a transfer
matrix that starts from one arch code counts the others.
"""
from __future__ import annotations

from hunterMakesPy import oneIndexed
from mapFolding.algorithms.matrixMeanders import doTheNeedful
from mapFolding.dataBaskets import StateMeanders
from mapFolding.dataStructures import locateIndex, locateRow
from mapFolding.oeis import boxOfDiagonals, getValuesKnown, updateValuesKnown
from mapFolding.oeis._metadata import getMetadataTriangle
from more_itertools import consume
from tqdm.auto import tqdm
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.oeis._dataBaskets import MetadataOEISidTriangle
	from pathlib import Path

def countMeandersWinding(n: int, k: int) -> int:
	"""I use this function to compute the cell of A400429 in row `n` and column `k`, which counts from 0.

	(AI generated docstring)

	The cell counts the semi-meanders with `n` crossings and winding number `2 * k + n % 2`.

	Source of the Value
	-------------------
	The first source that applies gives the value:

	1. `k = 0`: a term of A005315.
	2. A diagonal in `boxOfDiagonals`: its formula. Some of these formulas are conjectures; `mapFolding.oeis.A400429` says which.
	3. `k = 1` and an even `n`: terms of A005315 and A005316.
	4. Any other cell: a count with `mapFolding.algorithms.matrixMeanders`, which starts from the one arch code of column `k`.
	"""
	aOFn下k: int = 0
	if k == 0:
		aOFn下k = getValuesKnown('A005315')[(n + 1) // 2]
	elif k in range(n // 2 - len(boxOfDiagonals), n // 2):
		diagonal: int = n // 2 - k
		aOFn下k = boxOfDiagonals[diagonal - oneIndexed](n)
	elif k == 1 and n % 2 == 0:
		aOFn下k = getValuesKnown('A005315')[n // 2 + 1] - 2 * getValuesKnown('A005316')[n]
	else:
		arcCode: int = 4 + (12 * (n & 1))
		arcCode = (arcCode << (4 * k)) - 1
		lookupMeanders: dict[int, int] = {arcCode: 1}
		state: StateMeanders = StateMeanders(n, 'semi', lookupMeanders=lookupMeanders)
		state = doTheNeedful(state)
		aOFn下k = state.totalMeanders
	return aOFn下k

def writeTerm(index: int) -> Path:
	"""I use this function to compute the term at the flat index `index`, and to add it to the computed terms.

	(AI generated docstring)
	"""
	metadata: MetadataOEISidTriangle = getMetadataTriangle('A400429')
	n, k = locateIndex(index, metadata['rowLength'], metadata['rowStart'], metadata['offset'])
	return updateValuesKnown('A400429', {index: countMeandersWinding(n, k)})

def writeTriangleRows(nStop: int) -> None:
	"""I use this function to compute each unknown term before row `nStop`, and to write each term as soon as it is known.

	(AI generated docstring)
	"""
	metadata: MetadataOEISidTriangle = getMetadataTriangle('A400429')
	consume(map(writeTerm, tqdm(range(
		metadata['valueUnknown']
		, locateRow(nStop, metadata['rowLength'], metadata['rowStart'], metadata['offset']).start
	))))
