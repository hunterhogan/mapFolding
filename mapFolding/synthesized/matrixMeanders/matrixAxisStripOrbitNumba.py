from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from mapFolding.dataBaskets import StateMeandersAxis
from mapFolding.synthesized.matrixMeanders.matrixAxisStripOrbit import doTheNeedful as countWide
from math import frexp
from numba import int64, jit
from numba.typed import Dict
from numpy import any as numpy_any, array, array_split, empty, iinfo, int64 as numpy_int64
from operator import neg
from tqdm.auto import tqdm
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Sequence
	from mapFolding.theTypes import 形ArrayBoolean1D, 形ArrayInteger1D

@jit(boundscheck=False, cache=True, error_model='numpy', nogil=True, nopython=True)
def walkDyckPathAlfa(intWithExtra_0b1: int) -> int:
	findTheExtra_0b1: int = 0
	flipExtra_0b1_Here: int = 1
	while 0 <= findTheExtra_0b1:
		flipExtra_0b1_Here <<= 1
		if intWithExtra_0b1 & flipExtra_0b1_Here == 0:
			findTheExtra_0b1 += 1
		else:
			findTheExtra_0b1 += neg(1)
	return flipExtra_0b1_Here

@jit(boundscheck=False, cache=True, error_model='numpy', nogil=True, nopython=True)
def walkDyckPathZulu(intWithExtra_0b1: int) -> int:
	findTheExtra_0b1: int = 0
	flipExtra_0b1_Here: int = 1 << getBitLength(intWithExtra_0b1) - 2
	while 0 <= findTheExtra_0b1:
		flipExtra_0b1_Here >>= 1
		if intWithExtra_0b1 & flipExtra_0b1_Here == 0:
			findTheExtra_0b1 += neg(1)
		else:
			findTheExtra_0b1 += 1
	return flipExtra_0b1_Here

@jit(boundscheck=False, cache=True, error_model='numpy', nogil=True, nopython=True)
def analyzeArcCode(arcCode: int, meanders: int, lookupMeanders: dict[int, int], arcCodeMaximum: int) -> None:
	terminals: int = getBitLength(arcCode) - 1
	arcCodeAnalysis: int = arcCode << 1 | 1 << terminals + 2
	if arcCodeAnalysis < arcCodeMaximum:
		arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCode(arcCodeAnalysis))
		lookupMeanders[arcCodeAnalysis] = lookupMeanders.get(arcCodeAnalysis, 0) + meanders
	flipAlfa: int = walkDyckPathAlfa(arcCode)
	arcCodeAnalysis = (arcCode ^ flipAlfa | 1 << terminals + 1) >> 1
	if arcCodeAnalysis < arcCodeMaximum:
		arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCode(arcCodeAnalysis))
		lookupMeanders[arcCodeAnalysis] = lookupMeanders.get(arcCodeAnalysis, 0) + meanders
	flipZulu: int = walkDyckPathZulu(arcCode)
	arcCodeAnalysis = (arcCode ^ flipZulu ^ 1 << terminals) << 1
	if arcCodeAnalysis < arcCodeMaximum:
		arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCode(arcCodeAnalysis))
		lookupMeanders[arcCodeAnalysis] = lookupMeanders.get(arcCodeAnalysis, 0) + meanders
	if 1 < flipZulu:
		arcCodeAnalysis = (arcCode ^ flipAlfa ^ flipZulu) >> 1 ^ 1 << terminals - 1
		if arcCodeAnalysis < arcCodeMaximum:
			arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCode(arcCodeAnalysis))
			lookupMeanders[arcCodeAnalysis] = lookupMeanders.get(arcCodeAnalysis, 0) + meanders

@jit(boundscheck=False, cache=True, error_model='numpy', nogil=True, nopython=True)
def isJoined吗(lookupPartner: Sequence[int] | 形ArrayInteger1D[numpy_int64]) -> bool:
	"""Check whether a half and its half-turn image form one strand through every arch.

	(AI generated docstring)

	You can follow the strand that starts at the center terminal, circle position 0. The symmetry axis
	identifies circle position `i` with circle position `N - i`, where `N` is `len(lookupPartner)`.
	The walk alternates between an arch of the half, from a position to its partner, and the
	identification at the axis. The walk ends at circle position `N / 2` or at a terminal that is its
	own partner. In a dead-end counter, the terminal that is its own partner is the start of the
	strand of leaf 1. The half joins its half-turn image when the walk uses every arch of the half
	before the walk ends.

	Parameters
	----------
	lookupPartner : Sequence[int] | 形ArrayInteger1D[numpy_int64]
		Partner of each circle position. A terminal without a partner is its own partner.

	Returns
	-------
	joined : bool
		`True` when the half and its half-turn image form one strand.
	"""
	terminal: int = lookupPartner[0]
	strands: int = 1
	while lookupPartner[terminal] != terminal and terminal << 1 != len(lookupPartner):
		terminal = lookupPartner[len(lookupPartner) - terminal]
		strands += 1
	return strands == len(lookupPartner) + 1 >> 1

@jit(boundscheck=False, cache=True, error_model='numpy', nogil=True, nopython=True)
def isHalfJoined吗(arcCode: int) -> bool:
	"""Check whether the half that a strip arch code describes joins its half-turn image.

	(AI generated docstring)

	You can decide whether a half of a strip counter completes a symmetric meander. The half joins
	when `isJoined吗` accepts the pairing of its terminals.

	Parameters
	----------
	arcCode : int
		Strip arch code.

	Returns
	-------
	halfJoined : bool
		`True` when the half and its half-turn image form one strand.
	"""
	return isJoined吗(makeLookupPartner(arcCode))

arcCodesMaximum: int = 2**20
arcCodesPart: int = 2**14

@jit(boundscheck=False, cache=True, error_model='numpy', nogil=True, nopython=True)
def advanceHalves(
	arrayArcCodes: 形ArrayInteger1D[numpy_int64], arrayMeanders: 形ArrayInteger1D[numpy_int64], boundary: int
) -> tuple[形ArrayInteger1D[numpy_int64], 形ArrayInteger1D[numpy_int64], int]:
	"""Transfer halves until no boundary is left or until there are `arcCodesMaximum` arch codes.

	(AI generated docstring)

	Parameters
	----------
	arrayArcCodes : 形ArrayInteger1D[numpy_int64]
		Strip arch codes, each at most 63 bits wide after `boundary` transfers.
	arrayMeanders : 形ArrayInteger1D[numpy_int64]
		Number of halves that each arch code describes.
	boundary : int
		Number of transfers left.

	Returns
	-------
	arrayArcCodes, arrayMeanders, boundary : tuple[形ArrayInteger1D[numpy_int64],
	形ArrayInteger1D[numpy_int64], int]
		The transferred halves and the number of transfers still left.
	"""
	lookupMeanders: dict[int, int] = Dict.empty(int64, int64)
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
	return (arrayArcCodes, arrayMeanders, boundary)

@jit(boundscheck=False, cache=True, error_model='numpy', nogil=True, nopython=True)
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

@jit(boundscheck=False, cache=True, error_model='numpy', nogil=True, nopython=True)
def makeLookupPartner(arcCode: int) -> 形ArrayInteger1D[numpy_int64]:
	"""Pair each terminal of a strip arch code with the other end of its arch.

	(AI generated docstring)

	You can make the same pairing as `mapFolding.algorithms.matrixAxis.makeLookupPartnerStrip`. An
	array halves the time that compiled code needs with a list.

	Parameters
	----------
	arcCode : int
		Strip arch code.

	Returns
	-------
	lookupPartner : 形ArrayInteger1D[numpy_int64]
		Partner of each circle position.
	"""
	lookupPartner: 形ArrayInteger1D[numpy_int64] = empty(getBitLength(arcCode) - 1, numpy_int64)
	boxOfOpen: 形ArrayInteger1D[numpy_int64] = empty(len(lookupPartner), numpy_int64)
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

@jit(boundscheck=False, cache=True, error_model='numpy', nogil=True, nopython=True)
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
	arcCode = arcCode >> 1 & 6148914691236517205 | (arcCode & 6148914691236517205) << 1
	arcCode = arcCode >> 2 & 3689348814741910323 | (arcCode & 3689348814741910323) << 2
	arcCode = arcCode >> 4 & 1085102592571150095 | (arcCode & 1085102592571150095) << 4
	arcCode = arcCode >> 8 & 71777214294589695 | (arcCode & 71777214294589695) << 8
	arcCode = arcCode >> 16 & 281470681808895 | (arcCode & 281470681808895) << 16
	arcCode = arcCode >> 32 & 4294967295 | arcCode << 32
	return arcCode >> 64 - terminals ^ (1 << terminals + 1) - 1

@jit(boundscheck=False, cache=True, error_model='numpy', nogil=True, nopython=True)
def weighHalves(arrayArcCodes: 形ArrayInteger1D[numpy_int64], arrayMeanders: 形ArrayInteger1D[numpy_int64], boundary: int) -> int:
	"""Finish one part, and count each orientation in which a half joins its half-turn image.

	(AI generated docstring)

	You can finish parts of the same count in any order and in concurrent threads. When the part
	reaches `arcCodesMaximum` arch codes, the function divides it and finishes the new parts one at a
	time.

	Parameters
	----------
	arrayArcCodes : 形ArrayInteger1D[numpy_int64]
		Strip arch codes, each at most 63 bits wide after `boundary` transfers.
	arrayMeanders : 形ArrayInteger1D[numpy_int64]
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
			orientationsJoined += weighHalves(arrayArcCodes[次 : 次 + arcCodesPart], arrayMeanders[次 : 次 + arcCodesPart], boundary)
	else:
		for 次 in range(len(arrayArcCodes)):
			orientationsJoined += arrayMeanders[次] * (
				isHalfJoined吗(arrayArcCodes[次]) + isHalfJoined吗(reflectArcCode(arrayArcCodes[次]))
			)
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
	arrayArcCodes, arrayMeanders, transfersLeft = advanceHalves(
		array(tuple(state.lookupMeanders.keys()), numpy_int64), array(tuple(state.lookupMeanders.values()), numpy_int64), transfersSafe
	)
	boundary: int = state.boundary - transfersSafe + transfersLeft
	state.lookupMeanders = {}
	state.boundary = 0
	wide: 形ArrayBoolean1D = 2.0 ** (bitWidthMaximum - 2 * boundary) <= arrayArcCodes
	orientationsJoined: int = 0
	if numpy_any(wide):
		orientationsJoined = countWide(
			StateMeandersAxis(
				state.n, state.kind, boundary, dict(zip(arrayArcCodes[wide].tolist(), (2 * arrayMeanders[wide]).tolist(), strict=True))
			)
		).totalMeanders
	parts: int = len(arrayArcCodes) // arcCodesPart + 1
	with ThreadPoolExecutor(concurrencyLimit) as concurrencyManager:
		orientationsJoined += sum(
			tqdm(
				concurrencyManager.map(
					weighHalves, array_split(arrayArcCodes[~wide], parts), array_split(arrayMeanders[~wide], parts), repeat(boundary)
				),
				total=parts,
				disable=state.n < 28,
			)
		)
	state.countAddend += orientationsJoined // 2
	return state
