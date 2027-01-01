from __future__ import annotations

from hunterMakesPy import oneIndexed
from mapFolding import leafOrigin
from typing import TYPE_CHECKING
import numpy

if TYPE_CHECKING:
	from mapFolding.theTypes import Folding, 形Array2Dint64, 形ArrayBoolean1D
type Milepost = tuple[()] | tuple[Interval, Milepost]
type Interval = tuple[int, Milepost, Milepost]
type CrossingToDo = tuple[int, tuple[Interval, Milepost], Milepost, Milepost, int, tuple[int, ...]]

def enumerateCrossings(n: int) -> list[tuple[int, ...]]:
	boxOfCoordinates: list[tuple[int, ...]] = []
	displacement: int = 2 ** (n - 2)
	milepost: tuple[Interval, Milepost] = ((-displacement, (), ()), ())
	milepostComplement: tuple[Interval, Milepost] = ((displacement, (), ()), ())
	toDoLIFO: list[CrossingToDo] = [(2, milepost, milepostComplement, (), -displacement // 2, (0,))]
	while toDoLIFO:
		n下i, milepost, complement, proximal, displacement, coordinates = toDoLIFO.pop()
		(coordinate, milepostNext, complementNext), distal = milepost
		if distal:
			toDoLIFO.append((n下i, distal, complement, ((coordinate, complementNext, milepostNext), proximal), displacement, coordinates))
		coordinates = (*coordinates, coordinate)
		if n下i < n:
			milepostNext = ((coordinate + displacement, distal, complement), milepostNext)
			complementNext = ((coordinate - displacement, proximal, ()), complementNext)
			displacement //= 2
			toDoLIFO.extend(
				(
					(n下i + 1, complementNext, milepostNext, (), -displacement, coordinates),
					(n下i + 1, milepostNext, complementNext, (), displacement, coordinates),
				)
			)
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
	return (numpy.argmin(foldings, axis=1) <= numpy.argmax(foldings, axis=1)) & (
		numpy.take_along_axis(differences, 次Difference, axis=1)[:, 0] <= 0
	)

def makeAlbum(foldings: 形Array2Dint64) -> list[Folding]:
	return list(map(tuple, foldings.tolist()))

def enumerateFoldings(n: int, *, equivalenceClasses: bool) -> 形Array2Dint64:
	boxOfCoordinates: list[tuple[int, ...]] = [(0,) * (n - 1)]
	if 1 < n - 1:
		boxOfCoordinates = enumerateCrossings(n - 1)
	foldings: 形Array2Dint64 = makeFoldings(boxOfCoordinates)
	if 1 < n - 1:
		foldings = addReversed(foldings)
	foldings = numpy.insert(foldings + oneIndexed, 0, leafOrigin + oneIndexed, axis=1)
	foldings = foldings[:, numpy.add.outer(numpy.arange(n), numpy.arange(n)) % n].reshape(-1, n)
	if equivalenceClasses:
		foldings = foldings[foldingsCanonical吗(foldings)]
	return foldings

def doTheNeedful(n: int, *, equivalenceClasses: bool) -> list[Folding]:
	return makeAlbum(enumerateFoldings(n, equivalenceClasses=equivalenceClasses))
