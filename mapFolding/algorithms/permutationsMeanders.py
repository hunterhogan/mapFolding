from __future__ import annotations

from mapFolding.algorithms.permutationsShare import addReversed, foldingsCanonical吗, makeAlbum, makeFoldings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.theTypes import Folding, 形Array2Dint64

type Milepost = tuple[()] | tuple[Interval, Milepost]
type Interval = tuple[int, Milepost, Milepost, bool]

def enumerateCrossings(n: int) -> list[tuple[int, ...]]:
	boxOfCoordinates: list[tuple[int, ...]] = []
	displacement: int = 2**(n - 2)
	milepost: tuple[Interval, Milepost] = ((-displacement, (), (), False), ())
	milepostComplement: tuple[Interval, Milepost] = ((displacement, (), (), True), ())
	toDoLIFO: list[tuple[int, tuple[Interval, Milepost], Milepost, Milepost, int, tuple[int, ...], int, bool]] = [
		(2, milepost, milepostComplement, (), -displacement // 2, (0,), 0, False)]
	if n % 2 == 0:
		toDoLIFO.append((2, milepostComplement, milepost, (), displacement // 2, (0,), 0, False))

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
				toDoLIFO.extend((
					(n下i + 1, complementNext, milepostNext, (), -displacement, coordinates, wind, False)
					, (n下i + 1, milepostNext, complementNext, (), displacement, coordinates, wind, False)
				))
			else:
				boxOfCoordinates.append(coordinates)
	return boxOfCoordinates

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
