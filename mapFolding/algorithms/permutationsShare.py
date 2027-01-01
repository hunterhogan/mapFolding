from __future__ import annotations

from hunterMakesPy import oneIndexed
from typing import TYPE_CHECKING
import numpy

if TYPE_CHECKING:
	from mapFolding.theTypes import Folding, 形Array2Dint64, 形ArrayBoolean1D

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
