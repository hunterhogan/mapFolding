from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from hunterMakesPy import oneIndexed
from hunterMakesPy.parseParameters import defineConcurrencyLimit
from itertools import batched, chain, repeat
from mapFolding import leafOrigin
from typing import TYPE_CHECKING
import gc
import numpy

if TYPE_CHECKING:
	from collections.abc import Callable, Iterable
	from hunterMakesPy import ConcurrencyLimit
	from mapFolding.theTypes import CrossingToDo, Folding, Leaf, 形Array1Dint32, 形Array1Dint64, 形Array2Dint32, 形Array2Duint8, 形ArrayBoolean1D

# The arrays of this many crossings fit in the cache of one processor: fewer would multiply the calls to NumPy, and more would use slower memory.
crossingsPerBlockHARDCODED: int = 10000
crossingsPerBlock: int = crossingsPerBlockHARDCODED
crossingsPerTaskHARDCODED: int = 5
crossingsPerTask: int = crossingsPerTaskHARDCODED
n下iPerTaskHARDCODED: int = 9
n下iPerTask: int = n下iPerTaskHARDCODED
# Below this, starting the processes takes longer than enumerating.
nConcurrencyHARDCODED: int = 18
nConcurrency: int = nConcurrencyHARDCODED

def makeCrossingToDo(n: int) -> CrossingToDo:
	# The low bits of a coordinate hold its leaf, so `numpy.int32` holds every coordinate if `n` is less than 27.
	displacement: int = 2**(n + n.bit_length()) // 4
	wind: int = 0
	windStop: bool = False
	boxOfMilepost: list[tuple[int, ...]] = [(0, 1, 2, -displacement // 2, wind)]
	if 1 < n and n % 2 == 0:
		boxOfMilepost.append((0, 2, 1, displacement // 2, wind))
	return (2
		, tuple(numpy.array([(0, 0, 0, 0, windStop), (-displacement, 0, 0, 0, windStop), (displacement, 0, 0, 0, not windStop)], numpy.int32).T)
		, numpy.array(boxOfMilepost, numpy.int32).T
		, numpy.full((1, n), leafOrigin, numpy.int32))

def crossRoads(n下i: int, boxOfInterval: tuple[形Array1Dint32, ...], boxOfMilepost: 形Array2Dint32, boxOfCoordinates: 形Array2Dint32) -> CrossingToDo:
	n: int = boxOfCoordinates.shape[1]
	coordinate, milepostNext, complementNext, distal, windStop = boxOfInterval
	次Coordinates, milepost, complement, displacement, wind = boxOfMilepost
	windShort = n下i + wind < n
	windStopProximal = numpy.zeros_like(milepost)
	crossing: 形Array2Dint32 = numpy.stack((milepost, numpy.zeros_like(milepost), numpy.arange(milepost.size, dtype=numpy.int32), windStopProximal))
	boxOfCrossing: list[形Array2Dint32] = [crossing[:, :0]]
	boxOfPassed: list[形Array2Dint32] = [crossing[:2, :0]]
	intervalsTotal: int = coordinate.size

	while crossing.size:
		milepost, proximal, 次Milepost, windStopProximal = crossing
		boxOfCrossing.append(crossing.compress(windStop.take(milepost) | windShort.take(次Milepost), axis=1))
		crossing = crossing.compress(distal.take(milepost), axis=1)
		boxOfPassed.append(crossing[:2])
		milepost, proximal, 次Milepost, windStopProximal = crossing
		crossing = numpy.stack((
			distal.take(milepost)
			, numpy.arange(intervalsTotal, intervalsTotal + milepost.size, dtype=numpy.int32)
			, 次Milepost
			, windStopProximal | windStop.take(milepost)
		))
		intervalsTotal += milepost.size

	milepost, proximal, 次Milepost, windStopProximal = numpy.concatenate(boxOfCrossing, axis=1)
	coordinateMilepost = coordinate.take(milepost)
	boxOfCoordinates = boxOfCoordinates.take(次Coordinates.take(次Milepost), axis=0)
	leaf: Leaf = n下i - oneIndexed
	boxOfCoordinates[:, leaf] = coordinateMilepost + leaf

	_次Coordinates, _milepost, complement, displacement, wind = boxOfMilepost.take(次Milepost, axis=1)
	boxOfMilepost = boxOfMilepost[:, :0]
	if n下i < n:
		windStopMilepost = windStop.take(milepost)
		passed, proximalPassed = numpy.concatenate(boxOfPassed, axis=1)
		boxOfInterval = (
			numpy.concatenate((coordinate, coordinate.take(passed), coordinateMilepost + displacement, coordinateMilepost - displacement))
			, numpy.concatenate((milepostNext, complementNext.take(passed), distal.take(milepost), proximal))
			, numpy.concatenate((complementNext, milepostNext.take(passed), complement, numpy.zeros_like(proximal)))
			, numpy.concatenate((distal, proximalPassed, milepostNext.take(milepost), complementNext.take(milepost)))
			, numpy.concatenate((windStop, windStop.take(passed), (windStopProximal | (windStopMilepost & (0 < wind))) ^ 1, windStopProximal))
		)
		次Coordinates = numpy.arange(milepost.size, dtype=numpy.int32)
		milepost = numpy.arange(intervalsTotal, intervalsTotal + milepost.size, dtype=numpy.int32)
		complement = milepost + milepost.size
		displacement //= 2
		wind = numpy.maximum(0, wind + 1 - 2 * windStopMilepost)
		boxOfMilepost = numpy.concatenate((
			numpy.stack((次Coordinates, milepost, complement, displacement, wind))
			, numpy.stack((次Coordinates, complement, milepost, -displacement, wind))
		), axis=1)
	return n下i + 1, boxOfInterval, boxOfMilepost, boxOfCoordinates

def divideCrossings(toDo: CrossingToDo, crossingsMaximum: int) -> Iterable[CrossingToDo]:
	n下i, boxOfInterval, boxOfMilepost, boxOfCoordinates = toDo
	return zip(repeat(n下i), repeat(boxOfInterval)
		, numpy.array_split(boxOfMilepost, 1 + boxOfMilepost.shape[1] // crossingsMaximum, axis=1), repeat(boxOfCoordinates), strict=False)

def addReversed(foldings: 形Array2Duint8) -> 形Array2Duint8:
	return numpy.concatenate((foldings, foldings[:, ::-1]))

def foldingsCanonical吗(foldings: 形Array2Duint8) -> 形ArrayBoolean1D:
	n: int = foldings.shape[1]
	placeValue: 形Array1Dint64 = n ** (numpy.abs(numpy.arange(1 - n, n, 2)) // 2)
	return ((foldings[(foldings == leafOrigin) | (foldings == n - 1)][::2] == leafOrigin)
		& (foldings @ placeValue <= numpy.arange(n) @ placeValue))

def makeFoldings(boxOfCoordinates: 形Array2Dint32, *, equivalenceClasses: bool) -> 形Array2Duint8:
	n: int = boxOfCoordinates.shape[1]
	foldings: 形Array2Duint8 = (numpy.sort(boxOfCoordinates) & (2**n.bit_length() - 1)).astype(numpy.uint8)
	if 1 < n and n % 2:
		foldings = addReversed(foldings)
	if equivalenceClasses:
		foldings = foldings[foldingsCanonical吗(foldings)]
	return foldings

def enumerateFoldings(toDo: CrossingToDo, *, equivalenceClasses: bool) -> list[形Array2Duint8]:
	boxOfFoldings: list[形Array2Duint8] = []
	toDoLIFO: list[CrossingToDo] = [toDo]
	while toDoLIFO:
		n下i, boxOfInterval, boxOfMilepost, boxOfCoordinates = toDoLIFO.pop()
		if n下i <= boxOfCoordinates.shape[1]:
			toDoLIFO.extend(divideCrossings(crossRoads(n下i, boxOfInterval, boxOfMilepost, boxOfCoordinates), crossingsPerBlock))
		else:
			boxOfFoldings.append(makeFoldings(boxOfCoordinates, equivalenceClasses=equivalenceClasses))
	return boxOfFoldings

def makeAlbum(foldings: 形Array2Duint8) -> Iterable[Folding]:
	album: Iterable[Folding] = map(tuple, foldings.tolist())
	if foldings.size:
		album = batched(foldings.tobytes(), foldings.shape[1], strict=True)
	return album

def doTheNeedful(n: int, *, equivalenceClasses: bool, CPUlimit: ConcurrencyLimit = None) -> list[Folding]:
	workersMaximum: int = defineConcurrencyLimit(limit=CPUlimit)
	toDo: CrossingToDo = makeCrossingToDo(n)
	boxOfToDo: Iterable[CrossingToDo] = (toDo,)
	with ExitStack() as resourceManager:
		# The tuples of an album cannot form a cycle, but the garbage collector would examine them repeatedly as the album grows.
		if gc.isenabled():
			resourceManager.callback(gc.enable)
			gc.disable()
		mapToDo: Callable[[Callable[[CrossingToDo], list[形Array2Duint8]], Iterable[CrossingToDo]], Iterable[list[形Array2Duint8]]] = map
		if 1 < workersMaximum and nConcurrency <= n:
			while toDo[0] < min(n, n下iPerTask):
				toDo = crossRoads(*toDo)
			boxOfToDo = divideCrossings(toDo, crossingsPerTask)
			# Each worker has one task to execute and one that waits: fewer would idle the worker, and more would only use memory.
			mapToDo = partial(resourceManager.enter_context(ProcessPoolExecutor(workersMaximum)).map, buffersize=2 * workersMaximum)
		boxOfFoldings: Iterable[形Array2Duint8] = chain.from_iterable(mapToDo(partial(enumerateFoldings, equivalenceClasses=equivalenceClasses), boxOfToDo))
		return list(chain.from_iterable(map(makeAlbum, boxOfFoldings)))
