"""Count symmetric meanders with compiled transfers in concurrent parts.

(AI generated docstring)

You can use these functions as the annex of a strip-axis counter.
`mapFolding.kitAST.matrixMeanders.makeModulesAxis.makeAxisStripNumba` puts them in place of the
functions of the counter that have the same names, and compiles every function except
`doTheNeedful`. The transfer step, the walks along a Dyck path, and the test of a completed half come
from the counter.

Parts
-----
Each half contributes to the total independently of the other halves. Therefore, you can divide the
arch codes among parts, finish each part alone, and add the totals of the parts. Two parts can reach
the same arch code, and then both parts transfer it, which costs time but needs no exchange between
the parts. `weighHalves` divides a part again whenever the part has `arcCodesMaximum` arch codes, so
the memory that a worker needs does not depend on `n`.

Integers
--------
A compiled arch code is a signed 64-bit integer, and one transfer adds at most two bits. The first
transfers stop before an arch code could outgrow 63 bits. Then `doTheNeedful` selects the few arch
codes that could outgrow 63 bits in the transfers that are left, and
`mapFolding.synthesized.matrixMeanders.matrixAxisStripOrbit` finishes them with Python integers.

Contents
--------
Functions
	advanceHalves
		Transfer halves until no boundary is left or until there are `arcCodesMaximum` arch codes.
	doTheNeedful
		Divide the halves among workers, and add the totals of the parts.
	getBitLength
		Count the bits of a compiled integer.
	makeLookupPartner
		Pair each terminal of a strip arch code with the other end of its arch.
	reflectArcCode
		Reflect a compiled strip arch code across the strip.
	weighHalves
		Finish one part, and count each orientation in which a half joins its half-turn image.

Settings
	arcCodesMaximum
		Number of arch codes at which a part is divided.
	arcCodesPart
		Number of arch codes in a new part.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from mapFolding.dataBaskets import StateMeandersAxis
from mapFolding.synthesized.matrixMeanders.matrixAxisStripOrbit import doTheNeedful as countWide, isHalfJoined吗
from mapFolding.synthesized.matrixMeanders.matrixAxisStripOrbitNumba import analyzeArcCode
from math import frexp
from numba import int64
from numba.typed import Dict
from numpy import any as numpy_any, array, array_split, empty, iinfo, int64 as numpy_int64
from tqdm.auto import tqdm
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.theTypes import 形Array1Dint64, 形ArrayBoolean1D

arcCodesMaximum: int = 2**20
arcCodesPart: int = 2**14

def advanceHalves(arrayArcCodes: 形Array1Dint64, arrayMeanders: 形Array1Dint64, boundary: int) -> tuple[形Array1Dint64, 形Array1Dint64, int]:
	"""Transfer halves until no boundary is left or until there are `arcCodesMaximum` arch codes.

	(AI generated docstring)

	Parameters
	----------
	arrayArcCodes : 形Array1Dint64
		Strip arch codes, each at most 63 bits wide after `boundary` transfers.
	arrayMeanders : 形Array1Dint64
		Number of halves that each arch code describes.
	boundary : int
		Number of transfers left.

	Returns
	-------
	arrayArcCodes, arrayMeanders, boundary : tuple[形Array1Dint64, 形Array1Dint64, int]
		The transferred halves and the number of transfers still left.
	"""
	lookupMeanders: dict[int, int] = Dict.empty(int64, int64)
	#=SIN= Numba compiles each `for` of this module into a loop over machine integers. It does not compile `consume(map(...))`.
	for 次 in range(len(arrayArcCodes)):
		lookupMeanders[arrayArcCodes[次]] = arrayMeanders[次]
	while 0 < boundary and len(lookupMeanders) < arcCodesMaximum:
		boundary -= 1
		lookupMeandersTarget: dict[int, int] = Dict.empty(int64, int64)
		for arcCode, meanders in lookupMeanders.items():
			analyzeArcCode(arcCode, meanders, lookupMeandersTarget, iinfo(numpy_int64).max)
		lookupMeanders = lookupMeandersTarget
	arrayArcCodes = empty(len(lookupMeanders), numpy_int64)
	arrayMeanders = empty(len(lookupMeanders), numpy_int64)
	for 次, (arcCode, meanders) in enumerate(lookupMeanders.items()):
		arrayArcCodes[次] = arcCode
		arrayMeanders[次] = meanders
	return arrayArcCodes, arrayMeanders, boundary

def getBitLength(integer: int) -> int:
	"""Count the bits of a compiled integer.

	(AI generated docstring)

	You can use `getBitLength(integer)` for `integer.bit_length()`, which Numba does not compile. The
	length is the exponent of the integer as a `float`. A `float` holds only 53 bits, so the function
	first clears each bit 1 that follows a higher bit 1. Then the conversion cannot round up to the
	next power of two.

	Parameters
	----------
	integer : int
		Signed 64-bit integer that is not negative.

	Returns
	-------
	bitLength : int
		Position of the highest bit 1, counted from 1.
	"""
	return frexp(integer & ~(integer >> 1))[1]

def makeLookupPartner(arcCode: int) -> 形Array1Dint64:
	"""Pair each terminal of a strip arch code with the other end of its arch.

	(AI generated docstring)

	You can make the same pairing as `mapFolding.algorithms.matrixAxis.makeLookupPartnerStrip`. An array
	halves the time that compiled code needs with a list.

	Parameters
	----------
	arcCode : int
		Strip arch code.

	Returns
	-------
	lookupPartner : 形Array1Dint64
		Partner of each circle position.
	"""
	lookupPartner: 形Array1Dint64 = empty(getBitLength(arcCode) - 1, numpy_int64)
	boxOfOpen: 形Array1Dint64 = empty(len(lookupPartner), numpy_int64)
	opened: int = 0
	for terminal in range(len(lookupPartner)):
		if arcCode >> terminal & 1:
			opened -= 1
			lookupPartner[terminal] = boxOfOpen[opened]
			lookupPartner[boxOfOpen[opened]] = terminal
		else:
			boxOfOpen[opened] = terminal
			opened += 1
	return lookupPartner

def reflectArcCode(arcCode: int) -> int:
	"""Reflect a compiled strip arch code across the strip.

	(AI generated docstring)

	You can make the same reflection as `mapFolding.algorithms.matrixAxis.reflectArcCodeStrip`. The
	function reverses 64 bits by exchanging neighbors, then pairs of neighbors, and so on up to 32
	bits. The shift discards the mark at the end of the list, and the complement writes it again.

	Parameters
	----------
	arcCode : int
		Strip arch code of at most 63 bits.

	Returns
	-------
	arcCodeReflected : int
		Strip arch code of the reflected half.
	"""
	terminals: int = getBitLength(arcCode) - 1
	arcCode = arcCode >> 1 & 0x5555555555555555 | (arcCode & 0x5555555555555555) << 1
	arcCode = arcCode >> 2 & 0x3333333333333333 | (arcCode & 0x3333333333333333) << 2
	arcCode = arcCode >> 4 & 0x0F0F0F0F0F0F0F0F | (arcCode & 0x0F0F0F0F0F0F0F0F) << 4
	arcCode = arcCode >> 8 & 0x00FF00FF00FF00FF | (arcCode & 0x00FF00FF00FF00FF) << 8
	arcCode = arcCode >> 16 & 0x0000FFFF0000FFFF | (arcCode & 0x0000FFFF0000FFFF) << 16
	arcCode = arcCode >> 32 & 0x00000000FFFFFFFF | arcCode << 32
	return arcCode >> 64 - terminals ^ (1 << terminals + 1) - 1

def weighHalves(arrayArcCodes: 形Array1Dint64, arrayMeanders: 形Array1Dint64, boundary: int) -> int:
	"""Finish one part, and count each orientation in which a half joins its half-turn image.

	(AI generated docstring)

	You can finish parts of the same count in any order and in concurrent threads. When the part
	reaches `arcCodesMaximum` arch codes, the function divides it and finishes the new parts one at a
	time.

	Parameters
	----------
	arrayArcCodes : 形Array1Dint64
		Strip arch codes, each at most 63 bits wide after `boundary` transfers.
	arrayMeanders : 形Array1Dint64
		Number of halves that each arch code describes.
	boundary : int
		Number of transfers left.

	Returns
	-------
	orientationsJoined : int
		Twice the number of symmetric meanders that the part contributes.
	"""
	arrayArcCodes, arrayMeanders, boundary = advanceHalves(arrayArcCodes, arrayMeanders, boundary)
	orientationsJoined: int = 0
	if 0 < boundary:
		for 次 in range(0, len(arrayArcCodes), arcCodesPart):
			orientationsJoined += weighHalves(arrayArcCodes[次:次 + arcCodesPart], arrayMeanders[次:次 + arcCodesPart], boundary)
	else:
		for 次 in range(len(arrayArcCodes)):
			orientationsJoined += arrayMeanders[次] * (isHalfJoined吗(arrayArcCodes[次]) + isHalfJoined吗(reflectArcCode(arrayArcCodes[次])))
	return orientationsJoined

def doTheNeedful(state: StateMeandersAxis, concurrencyLimit: int = 1) -> StateMeandersAxis:
	"""Divide the halves among workers, and add the totals of the parts.

	(AI generated docstring)

	You can count symmetric meanders with the strip-axis counter in concurrent threads. Compiled
	functions release the global interpreter lock, so the threads run at the same time.

	Parameters
	----------
	state : StateMeandersAxis
		State of kind `'strip'`. Each arch code must be at most 63 bits wide.
	concurrencyLimit : int = 1
		Maximum number of threads.

	Returns
	-------
	state : StateMeandersAxis
		Completed state. Read the total from `state.totalMeanders`.
	"""
	bitWidthMaximum: int = iinfo(numpy_int64).bits - 1
	transfersSafe: int = min(state.boundary, (bitWidthMaximum - state.bitWidthArcCode) // 2)
	arrayArcCodes, arrayMeanders, transfersLeft = advanceHalves(array(tuple(state.lookupMeanders.keys()), numpy_int64)
		, array(tuple(state.lookupMeanders.values()), numpy_int64), transfersSafe)
	boundary: int = state.boundary - transfersSafe + transfersLeft
	state.lookupMeanders = {}
	state.boundary = 0

	wide: 形ArrayBoolean1D = 2.0**(bitWidthMaximum - 2 * boundary) <= arrayArcCodes
	orientationsJoined: int = 0
	if numpy_any(wide):
		orientationsJoined = countWide(StateMeandersAxis(state.n, state.kind, boundary, dict(zip(
			arrayArcCodes[wide].tolist(), (2 * arrayMeanders[wide]).tolist(), strict=True)))).totalMeanders

	parts: int = len(arrayArcCodes) // arcCodesPart + 1
	with ThreadPoolExecutor(concurrencyLimit) as concurrencyManager:
		orientationsJoined += sum(tqdm(concurrencyManager.map(weighHalves, array_split(arrayArcCodes[~wide], parts), array_split(arrayMeanders[~wide], parts)
			, repeat(boundary)), total=parts, disable=state.n < 28))
	state.countAddend += orientationsJoined // 2
	return state
