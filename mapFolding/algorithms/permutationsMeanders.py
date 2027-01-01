from __future__ import annotations

from hunterMakesPy import oneIndexed
from typing import TYPE_CHECKING
import numpy

if TYPE_CHECKING:
	from mapFolding.theTypes import CrossingToDo, Folding, Interval, Milepost, 形Array2Dint64, 形ArrayBoolean1D

def enumerateCrossings(n: int) -> list[tuple[int, ...]]:
	boxOfCoordinates: list[tuple[int, ...]] = []
	displacement: int = 2**(n - 2)
	wind: int = 0
	windStop: bool = False
	milepost: tuple[Interval, Milepost] = ((-displacement, (), (), windStop), ())
	milepostComplement: tuple[Interval, Milepost] = ((displacement, (), (), not windStop), ())
	toDoLIFO: list[CrossingToDo] = [(2, milepost, milepostComplement, (), -displacement // 2, (0,), wind, windStop)]
	if n % 2 == 0:
		toDoLIFO.append((2, milepostComplement, milepost, (), displacement // 2, (0,), wind, windStop))

	while toDoLIFO:
		n下i, milepost, complement, proximal, displacement, coordinates, wind, windStopProximal = toDoLIFO.pop()
		(coordinate, milepostNext, complementNext, windStop), distal = milepost
		if distal:
			toDoLIFO.append((n下i, distal, complement, ((coordinate, complementNext, milepostNext, windStop), proximal), displacement, coordinates
				, wind, windStopProximal or windStop))

		if windStop or n下i + wind < n:
			coordinates = (*coordinates, coordinate)
			if n下i < n:
				milepostNext = ((coordinate + displacement, distal, complement, not (windStopProximal or (windStop and 0 < wind))), milepostNext)
				complementNext = ((coordinate - displacement, proximal, (), windStopProximal), complementNext)
				displacement //= 2
				wind = max(0, wind + 1 - 2 * windStop)
				windStopProximal = False
				toDoLIFO.extend((
					(n下i + 1, complementNext, milepostNext, (), -displacement, coordinates, wind, windStopProximal)
					, (n下i + 1, milepostNext, complementNext, (), displacement, coordinates, wind, windStopProximal)
				))
			else:
				boxOfCoordinates.append(coordinates)
	return boxOfCoordinates

def makeFoldings(boxOfCoordinates: list[tuple[int, ...]]) -> 形Array2Dint64:
	return numpy.argsort(numpy.array(boxOfCoordinates, numpy.int64)) + oneIndexed

def addReversed(foldings: 形Array2Dint64) -> 形Array2Dint64:
	return numpy.concatenate((foldings, foldings[:, ::-1]))

def foldingsCanonical吗(foldings: 形Array2Dint64) -> 形ArrayBoolean1D:
	differences: 形Array2Dint64 = foldings + foldings[:, ::-1] - (foldings.shape[1] + 1)
	次Difference = numpy.argmax(differences != 0, axis=1, keepdims=True)
	return (numpy.argmin(foldings, axis=1) <= numpy.argmax(foldings, axis=1)) & (numpy.take_along_axis(differences, 次Difference, axis=1)[:, 0] <= 0)

def makeAlbum(foldings: 形Array2Dint64) -> list[Folding]:
	return list(map(tuple, foldings.tolist()))

def enumerateFoldings(n: int, *, equivalenceClasses: bool) -> 形Array2Dint64:
	boxOfCoordinates: list[tuple[int, ...]] = [(0,) * n]
	if 1 < n:
		boxOfCoordinates = enumerateCrossings(n)
	foldings: 形Array2Dint64 = makeFoldings(boxOfCoordinates)
	if 1 < n and n % 2:
		foldings = addReversed(foldings)
	if equivalenceClasses:
		foldings = foldings[foldingsCanonical吗(foldings)]
	return foldings

def doTheNeedful(n: int, *, equivalenceClasses: bool) -> list[Folding]:
	return makeAlbum(enumerateFoldings(n, equivalenceClasses=equivalenceClasses))
