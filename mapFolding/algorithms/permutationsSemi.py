from __future__ import annotations

from hunterMakesPy import oneIndexed
from mapFolding import leafOrigin
from mapFolding.algorithms.permutationsShare import addReversed, makeAlbum, makeFoldings
from typing import TYPE_CHECKING
import numpy

if TYPE_CHECKING:
	from mapFolding.theTypes import Folding, 形Array2Dint64

type Milepost = tuple[()] | tuple[Interval, Milepost]
type Interval = tuple[int, Milepost, Milepost]

def enumerateCrossings(n: int) -> list[tuple[int, ...]]:
	boxOfCoordinates: list[tuple[int, ...]] = []
	displacement: int = 2**(n - 2)
	milepost: tuple[Interval, Milepost] = ((-displacement, (), ()), ())
	milepostComplement: tuple[Interval, Milepost] = ((displacement, (), ()), ())
	toDoLIFO: list[tuple[int, tuple[Interval, Milepost], Milepost, Milepost, int, tuple[int, ...]]] = [
		(2, milepost, milepostComplement, (), -displacement // 2, (0,))]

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
			toDoLIFO.extend((
				(n下i + 1, complementNext, milepostNext, (), -displacement, coordinates)
				, (n下i + 1, milepostNext, complementNext, (), displacement, coordinates)
			))
		else:
			boxOfCoordinates.append(coordinates)
	return boxOfCoordinates

def enumerateFoldings(n: int, *, symmetric: bool) -> 形Array2Dint64:
	boxOfCoordinates: list[tuple[int, ...]] = [(0,) * n]
	if 1 < n:
		boxOfCoordinates = enumerateCrossings(n)
	foldings: 形Array2Dint64 = makeFoldings(boxOfCoordinates)
	if not symmetric:
		if 1 < n:
			foldings = addReversed(foldings)
		foldings = numpy.insert(foldings + oneIndexed, 0, leafOrigin + oneIndexed, axis=1)
	return foldings

def doTheNeedful(n: int, *, symmetric: bool) -> list[Folding]:
	return makeAlbum(enumerateFoldings(n, symmetric=symmetric))
