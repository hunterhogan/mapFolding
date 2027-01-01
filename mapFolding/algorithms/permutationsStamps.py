from __future__ import annotations

from mapFolding.algorithms import permutationsSemi
from mapFolding.algorithms.permutationsShare import foldingsCanonical吗, makeAlbum
from typing import TYPE_CHECKING
import numpy

if TYPE_CHECKING:
	from mapFolding.theTypes import Folding, 形Array2Dint64

def enumerateFoldings(n: int, *, equivalenceClasses: bool) -> 形Array2Dint64:
	foldings: 形Array2Dint64 = permutationsSemi.enumerateFoldings(n - 1, symmetric=False)
	foldings = foldings[:, numpy.add.outer(numpy.arange(n), numpy.arange(n)) % n].reshape(-1, n)
	if equivalenceClasses:
		foldings = foldings[foldingsCanonical吗(foldings)]
	return foldings

def doTheNeedful(n: int, *, equivalenceClasses: bool) -> list[Folding]:
	return makeAlbum(enumerateFoldings(n, equivalenceClasses=equivalenceClasses))
