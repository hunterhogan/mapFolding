"""Foldings of an n × n map counted by leaf insertion with a symmetric core."""
from __future__ import annotations

from itertools import repeat
from mapFolding.algorithms import pNxN
from mapFolding.beDRY import dotProduct
from mapFolding.tests import assertEqualTo
from operator import itemgetter
from typing import TYPE_CHECKING
import numpy
import pytest

if TYPE_CHECKING:
	from mapFolding.oeis import OEISid
	from mapFolding.theTypes import 形Array1Dint64, 形Array2Dint64

@pytest.mark.parametrize('oeisID', ('A001418',))
@pytest.mark.parametrize('n', (1, 2, 3, 4))
def test_pNxN(oeisID: OEISid, n: int, expected: int) -> None:
	"""Gap: a(5) takes more than a minute, and a(6), the smallest index that counts orbits of the core, takes far longer."""
	assertEqualTo(pNxN.doTheNeedful(n), expected, pNxN.doTheNeedful.__name__, n)

@pytest.mark.parametrize('oeisID', ('A001418',))
@pytest.mark.parametrize('n, coreLength, leafBelow', (
	pytest.param(4, 2, numpy.array((1, 2, 0, *repeat(0, 13)), dtype=numpy.int64), id='4-2'),
	pytest.param(5, 3, numpy.array((1, 2, 0, *repeat(0, 22)), dtype=numpy.int64), id='5-3'),
))
def test_deduplicateFolds(oeisID: OEISid, n: int, coreLength: int, leafBelow: 形Array1Dint64, expected: int) -> None:
	"""The orbits of the foldings of the central core, each counted once and weighted by its size, count the foldings of the map.

	(AI generated docstring)

	`leafBelow` starts the stack with leaves 0, 1, and 2, as `doTheNeedful` does for n ≥ 6.
	"""
	edges: 形Array2Dint64 = pNxN.makeEdges(pNxN.makeLeafByCoordinate(n))
	boxOfFoldsWeighted: list[tuple[形Array1Dint64, int]] = pNxN.deduplicateFolds(pNxN.generateFolds(leafBelow, 3, edges, coreLength ** 2), coreLength)
	assertEqualTo(n ** 2 * dotProduct(map(itemgetter(1), boxOfFoldsWeighted)
		, map(pNxN.count, map(itemgetter(0), boxOfFoldsWeighted), repeat(coreLength ** 2), repeat(edges)), strict=True)
		, expected, pNxN.deduplicateFolds.__name__, n, coreLength)

def test_makeOrbit() -> None:
	"""The rotations of the 2 × 2 map keep the stack, and its reflections and the reversal of the stack reverse it.

	(AI generated docstring)
	"""
	assertEqualTo(pNxN.makeOrbit(numpy.array((1, 2, 3, 0), dtype=numpy.int64), pNxN.makePermutations(2)), {(1, 2, 3, 0), (3, 0, 1, 2)}
		, pNxN.makeOrbit.__name__, (1, 2, 3, 0))

@pytest.mark.parametrize('n, leafBelow, leafAbove', (
	pytest.param(2, (1, 2, 3, 0), (3, 0, 1, 2), id='2'),
	pytest.param(3, (7, 2, 3, 0, 1, 4, 5, 8, 6), (3, 4, 1, 2, 5, 6, 8, 0, 7), id='3'),
))
def test_makeOrbitReversal(n: int, leafBelow: tuple[int, ...], leafAbove: tuple[int, ...]) -> None:
	"""The orbit holds the folding and the reversal of its stack.

	(AI generated docstring)

	No symmetry of the square maps the 3 × 3 folding to the reversal of its stack.
	"""
	assertEqualTo({leafBelow, leafAbove}.difference(pNxN.makeOrbit(numpy.array(leafBelow, dtype=numpy.int64), pNxN.makePermutations(n))), set()
		, pNxN.makeOrbit.__name__, leafBelow)
