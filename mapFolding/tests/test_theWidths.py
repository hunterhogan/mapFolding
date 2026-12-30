"""The largest value of each datatype, and the narrowest datatype that holds it, `mapFolding.theWidths`.

(AI generated docstring)
"""
from __future__ import annotations

from mapFolding.algorithms.daoOfMapFolding import doTheNeedful
from mapFolding.dataBaskets import StateMapFolding, StateMeanders
from mapFolding.kitAST.RecipeJob import 工boxOfSettings形
from mapFolding.tests import assertEqualTo, messageTestFailure
from mapFolding.tests.dataSamples.states import StateMapFoldingOffsets
from mapFolding.theWidths import (
	工ceilingArcCode, 工ceilingArrayArcCode, 工ceilingMaximumGaps, 工ceilingMeanders, 工ceilingTotalLeaves, 工datatype)
from math import comb as nCr
from operator import attrgetter
from typing import TYPE_CHECKING
import numpy
import pytest

if TYPE_CHECKING:
	from numpy import unsignedinteger

@pytest.mark.parametrize('mapShape, expected', (
	pytest.param((2,), 2, id='p2')
	, pytest.param((5,), 10, id='p5')
	, pytest.param((30,), 254, id='p30')
	, pytest.param((31,), 270, id='p31')
	, pytest.param((2, 2), 7, id='p2x2')
	, pytest.param((1, 4), 7, id='p1x4')
	, pytest.param((3, 3), 32, id='p3x3')
	, pytest.param((2, 7), 65, id='p2x7')
	, pytest.param((5, 7), 384, id='p5x7')
	, pytest.param((2, 2, 2), 24, id='p2x2x2')
	, pytest.param((2,) * 7, 4352, id='mapShape2上7Dimensional')
))
def test_工ceilingMaximumGaps(mapShape: tuple[int, ...], expected: int) -> None:
	"""In one dimension, `k(1)` is 1, and `k(l)` is `(l + 3) // 2` for each larger `l`. A dimension of length 1 constrains no leaf."""
	assertEqualTo(工ceilingMaximumGaps(StateMapFolding(mapShape)), expected, 工ceilingMaximumGaps.__name__, mapShape)

@pytest.mark.parametrize('mapShape', ((3, 3), (2, 7), (2, 2, 2), (5, 7), (2,) * 7), ids=('p3x3', 'p2x7', 'p2x2x2', 'p5x7', 'mapShape2上7Dimensional'))
def test_工ceilingMaximumGapsLimit(mapShape: tuple[int, ...]) -> None:
	"""Leaf `l` has at most `l` gaps, so the bound is never more than the sum for a map without constraints."""
	state: StateMapFolding = StateMapFolding(mapShape)
	assert 工ceilingMaximumGaps(state) <= nCr(state.totalLeaves, 2) + 1

@pytest.mark.parametrize('mapShape', ((3,), (9,), (2, 2), (2, 5), (3, 4), (2, 2, 2), (2, 2, 3)), ids=('p3', 'p9', 'p2x2', 'p2x5', 'p3x4', 'p2x2x2', 'p2x2x3'))
def test_工ceilingMaximumGapsCount(mapShape: tuple[int, ...]) -> None:
	"""No offset in a count is more than the bound."""
	state: StateMapFoldingOffsets = StateMapFoldingOffsets(mapShape)
	ceilingMaximumGaps: int = 工ceilingMaximumGaps(state)
	doTheNeedful(state)
	assert 0 < state.offsetMaximum <= ceilingMaximumGaps, messageTestFailure(state.offsetMaximum, ceilingMaximumGaps, 工ceilingMaximumGaps.__name__, mapShape)

@pytest.mark.parametrize('mapShape, expected', (pytest.param((254,), 255, id='p254'), pytest.param((3, 5), 16, id='p3x5')))
def test_工ceilingTotalLeaves(mapShape: tuple[int, ...], expected: int) -> None:
	assertEqualTo(工ceilingTotalLeaves(StateMapFolding(mapShape)), expected, 工ceilingTotalLeaves.__name__, mapShape)

@pytest.mark.parametrize('lookupMeanders, expectedArcCode, expectedMeanders', (
	pytest.param({0b1: 1}, 31, 4, id='bits1')
	, pytest.param({0b1010: 1, 0b101: 12}, 255, 52, id='bits4')
	, pytest.param({0b1: 100, 0b10110: 156}, 511, 1024, id='bits5')
))
def test_ceilingMeanders(lookupMeanders: dict[int, int], expectedArcCode: int, expectedMeanders: int) -> None:
	"""An arch code of `w` bits needs `w + 4` bits, a transfer multiplies the total of the counts by at most 4, and one array of both needs the larger."""
	state: StateMeanders = StateMeanders(13, 'semi', lookupMeanders=lookupMeanders)
	assertEqualTo(工ceilingArcCode(state), expectedArcCode, 工ceilingArcCode.__name__, lookupMeanders)
	assertEqualTo(工ceilingMeanders(state), expectedMeanders, 工ceilingMeanders.__name__, lookupMeanders)
	assertEqualTo(工ceilingArrayArcCode(state), max(expectedArcCode, expectedMeanders), 工ceilingArrayArcCode.__name__, lookupMeanders)

@pytest.mark.parametrize('名Type', ('形TotalLeaves', '形NumPyTotalLeaves', '形ArrayTotalLeaves1D', '形ArrayTotalLeaves2D', '形ArrayTotalLeaves3D'))
@pytest.mark.parametrize('mapShape, expected', (pytest.param((254,), numpy.uint8, id='p254'), pytest.param((255,), numpy.uint16, id='p255')))
def test_工datatypeTotalLeaves(mapShape: tuple[int, ...], 名Type: str, expected: type[unsignedinteger]) -> None:
	assertEqualTo(工datatype(名Type, StateMapFolding(mapShape)), expected, 工datatype.__name__, 名Type, mapShape)

@pytest.mark.parametrize('名Type', ('形MaximumGaps', '形NumPyMaximumGaps', '形ArrayMaximumGaps1D'))
@pytest.mark.parametrize('mapShape, expected', (pytest.param((30,), numpy.uint8, id='p30'), pytest.param((31,), numpy.uint16, id='p31')))
def test_工datatypeMaximumGaps(mapShape: tuple[int, ...], 名Type: str, expected: type[unsignedinteger]) -> None:
	assertEqualTo(工datatype(名Type, StateMapFolding(mapShape)), expected, 工datatype.__name__, 名Type, mapShape)

@pytest.mark.parametrize('名Type, lookupMeanders, expected', (
	pytest.param('形ArcCode', {1 << 3: 1}, numpy.uint8, id='arcCode-bits4')
	, pytest.param('形ArcCode', {1 << 4: 1}, numpy.uint16, id='arcCode-bits5')
	, pytest.param('形ArcCode', {1 << 11: 1}, numpy.uint16, id='arcCode-bits12')
	, pytest.param('形ArcCode', {1 << 12: 1}, numpy.uint32, id='arcCode-bits13')
	, pytest.param('形ArcCode', {1 << 27: 1}, numpy.uint32, id='arcCode-bits28')
	, pytest.param('形ArcCode', {1 << 28: 1}, numpy.uint64, id='arcCode-bits29')
	, pytest.param('形Meanders', {1: 63}, numpy.uint8, id='meanders-active63')
	, pytest.param('形Meanders', {1: 32, 2: 32}, numpy.uint16, id='meanders-active64')
	, pytest.param('形ArrayArcCode', {1: 63}, numpy.uint8, id='array-bits1-active63')
	, pytest.param('形ArrayArcCode', {1: 64}, numpy.uint16, id='array-bits1-active64')
	, pytest.param('形ArrayArcCode', {1 << 12: 1}, numpy.uint32, id='array-bits13-active1')
))
def test_工datatypeMeanders(名Type: str, lookupMeanders: dict[int, int], expected: type[unsignedinteger]) -> None:
	assertEqualTo(工datatype(名Type, StateMeanders(31, 'semi', lookupMeanders=lookupMeanders)), expected, 工datatype.__name__, 名Type, lookupMeanders)

@pytest.mark.parametrize('mapShape, expectedTotalLeaves, expectedMaximumGaps', (
	pytest.param((2, 14), 'uint8', 'uint8', id='p2x14')
	, pytest.param((2, 22), 'uint8', 'uint16', id='p2x22')
	, pytest.param((3, 3, 3), 'uint8', 'uint16', id='p3x3x3')
	, pytest.param((1, 32), 'uint8', 'uint16', id='p1x32')
	, pytest.param((30,), 'uint8', 'uint8', id='p30')
	, pytest.param((31,), 'uint8', 'uint16', id='p31')
	, pytest.param((254,), 'uint8', 'uint16', id='p254')
	, pytest.param((255,), 'uint16', 'uint16', id='p255')
))
def test_widthsArrays(mapShape: tuple[int, ...], expectedTotalLeaves: str, expectedMaximumGaps: str) -> None:
	"""The arrays of a state and the settings of a generated job have the same widths."""
	state: StateMapFolding = StateMapFolding(mapShape)
	assertEqualTo(tuple(map(attrgetter('dtype.name'), attrgetter('connectionGraph', 'countDimensionsGapped', 'gapsWhere', 'leafAbove', 'leafBelow')(state)))
		, (expectedTotalLeaves,) * 5, StateMapFolding.__name__, mapShape)
	assertEqualTo(state.gapRangeStart.dtype.name, expectedMaximumGaps, StateMapFolding.__name__, mapShape)
	assertEqualTo(dict(map(attrgetter('名TypeOriginal', '名Type'), 工boxOfSettings形(state, 'numba', 'uint64')))
		, {'形TotalLeaves': expectedTotalLeaves, '形MaximumGaps': expectedMaximumGaps, '形TotalFolds': 'uint64', '形ArrayTotalLeaves1D': expectedTotalLeaves
			, '形ArrayMaximumGaps1D': expectedMaximumGaps, '形ArrayTotalLeaves3D': expectedTotalLeaves}
		, 工boxOfSettings形.__name__, mapShape)
