"""Neighbors of the newest leaf in the search for symmetric foldings, `mapFolding.algorithms.foldsSymmetric`.

(AI generated docstring)
"""
from __future__ import annotations

from mapFolding.algorithms.foldsSymmetric import findNeighbors, neighborsAreSymmetric吗
from mapFolding.dataBaskets import StateMapFoldingSymmetric
from mapFolding.tests import assertEqualTo
import numpy
import pytest

@pytest.mark.parametrize('mapShape, leaf1ndex, expected', (
	pytest.param((1, 20), 15, (13, 7), id='p1x20-15')
	, pytest.param((1, 200), 150, (148, 52), id='p1x200-150')
	, pytest.param((1, 254), 250, (248, 6), id='p1x254-250')
	, pytest.param((1, 300), 250, (248, 52), id='p1x300-250')
))
def test_findNeighbors(mapShape: tuple[int, ...], leaf1ndex: int, expected: tuple[int, int]) -> None:
	"""The leaves are in numerical order, so the neighbors of the newest leaf and of its complement are the adjacent numbers.

	(AI generated docstring)

	With 128 to 254 leaves, the arrays have elements of 8 bits, and the sum of two leaves can be more than 255.
	"""
	state: StateMapFoldingSymmetric = StateMapFoldingSymmetric(mapShape)
	state.leaf1ndex = leaf1ndex
	state.leafAbove[:-1] = numpy.arange(1, state.totalLeaves + 1)
	state.leafBelow[1:] = numpy.arange(state.totalLeaves)
	state = findNeighbors(state)
	assertEqualTo((int(state.leafConnectee), int(state.次Leaf)), expected, findNeighbors.__name__, mapShape, leaf1ndex)
	assert bool(neighborsAreSymmetric吗(state)) is True
