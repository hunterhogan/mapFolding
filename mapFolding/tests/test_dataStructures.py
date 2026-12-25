"""Connections between leaves, triangle diagonals and flattening, and array shapes and slicers inside Numba-compiled code."""
from __future__ import annotations

from mapFolding.dataStructures import (
	flattenTriangle, locateIndex, locateRow, makeConnectionGraph, makeLookupDiagonal, makeTriangle, ShapeSlicer)
from mapFolding.tests import assert_array_equal, assertEqualTo
from mapFolding.tests.dataSamples.callables import assignShapeSlicersNumba
from mapFolding.tests.dataSamples.triangles import triangleBeyondInt64, triangleDense, triangleInt64Edges
from typing import TYPE_CHECKING
import numpy
import pytest

if TYPE_CHECKING:
	from collections.abc import Callable, Iterable
	from mapFolding.theTypes import 形Array2Dint64, 形Triangle
	from numpy import unsignedinteger

@pytest.mark.parametrize('mapShape, totalLeaves, expected', (
	pytest.param((3,), 3, [[[0, 0, 0, 0], [0, 1, 0, 0], [0, 2, 1, 0], [0, 1, 3, 2]]], id='p3')
	, pytest.param((2, 2), 4, [
		[[0, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 2, 1, 0, 0], [0, 1, 2, 3, 0], [0, 2, 1, 4, 3]]
		, [[0, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 1, 2, 0, 0], [0, 3, 2, 1, 0], [0, 3, 4, 1, 2]]], id='p2x2')
))
def test_makeConnectionGraph(mapShape: tuple[int, ...], totalLeaves: int, expected: list[list[list[int]]]) -> None:
	assert_array_equal(makeConnectionGraph(mapShape, totalLeaves, numpy.dtype(numpy.uint8)), numpy.array(expected, dtype=numpy.uint8), makeConnectionGraph.__name__
		, mapShape, totalLeaves, numpy.uint8)

@pytest.mark.parametrize('mapShape, totalLeaves, datatype', (
	pytest.param((255,), 255, numpy.dtype(numpy.uint8), id='p255')
	, pytest.param((256,), 256, numpy.dtype(numpy.uint16), id='p256')
	, pytest.param((257,), 257, numpy.dtype(numpy.uint16), id='p257')
))
def test_makeConnectionGraphLeafLast(mapShape: tuple[int, ...], totalLeaves: int, datatype: numpy.dtype[unsignedinteger]) -> None:
	"""In a strip, the last leaf and the leaf before it are connected, and the labels are correct on both sides of 255 leaves."""
	assert_array_equal(makeConnectionGraph(mapShape, totalLeaves, datatype)[0, totalLeaves, totalLeaves - 1:]
		, numpy.array([totalLeaves, totalLeaves - 1], dtype=datatype), makeConnectionGraph.__name__, mapShape, totalLeaves, datatype)

@pytest.mark.parametrize('triangle, 次diagonal, rowLength, expected', (
	pytest.param(triangleDense, 1, int, {2: 13, 3: 23}, id='triangleDense-1')
	, pytest.param(triangleDense, 2, int, {2: 11, 3: 19}, id='triangleDense-2')
	, pytest.param(triangleDense, 0, int, {}, id='triangleDense-0')
	, pytest.param(triangleDense, 6, int, {}, id='triangleDense-6')
	, pytest.param(triangleInt64Edges, 1, int, {2: 9223372036854775807, 3: 9007199254740991}, id='triangleInt64Edges-1')
	, pytest.param(triangleBeyondInt64, 1, int, {2: 9223372036854775808, 3: 2 ** 100}, id='triangleBeyondInt64-1')
))
def test_makeLookupDiagonal(triangle: 形Triangle, 次diagonal: int, rowLength: Callable[[int], int], expected: dict[int, int]) -> None:
	"""Select the cell at column `rowLength(n) - j`.

	(AI generated docstring)

	The samples have n cells in a complete row n, so `int` supplies
	the complete row length. Row 5 has only its first cell.
	"""
	assertEqualTo(makeLookupDiagonal(triangle, 次diagonal, rowLength), expected, makeLookupDiagonal.__name__, triangle, 次diagonal, rowLength)

@pytest.mark.parametrize('boxOfIntegers, expected', (
	pytest.param((), {}, id='empty')
	, pytest.param((11, 13, 17, 19, 23), {2: [11, 13], 3: [17, 19, 23]}, id='completeRows')
	, pytest.param((11, 13, 17, 19), {2: [11, 13], 3: [17, 19]}, id='partialLastRow')
))
def test_makeTriangle(boxOfIntegers: Iterable[int], expected: dict[int, list[int]]) -> None:
	"""Allow the last row to contain fewer terms.

	(AI generated docstring)

	Row 2 takes two terms, then row 3 takes up to three terms.
	"""
	assertEqualTo(makeTriangle(iter(boxOfIntegers), int, 2), expected, makeTriangle.__name__, boxOfIntegers, int, 2)

@pytest.mark.parametrize('triangle, rowLength, rowStart, offset, expected', (
	pytest.param(triangleDense, int, 2, 1, {1: 11, 2: 13, 3: 17, 4: 19, 5: 23, 10: 29}, id='triangleDense')
	, pytest.param(triangleInt64Edges, int, 2, 1, {1: -9223372036854775808, 2: 9223372036854775807, 3: 0, 4: -1, 5: 9007199254740991}
		, id='triangleInt64Edges')
	, pytest.param(triangleBeyondInt64, int, 2, 1, {1: -9223372036854775809, 2: 9223372036854775808, 3: 9007199254740992, 4: 9007199254740993
		, 5: 2 ** 100}, id='triangleBeyondInt64')
	, pytest.param(triangleDense, int, 2, 9223372036854775808, {9223372036854775808: 11, 9223372036854775809: 13, 9223372036854775810: 17
		, 9223372036854775811: 19, 9223372036854775812: 23, 9223372036854775817: 29}, id='triangleDense-offsetBeyondInt64')
))
def test_flattenTriangle(triangle: 形Triangle, rowLength: Callable[[int], int], rowStart: int, offset: int, expected: dict[int, int]) -> None:
	"""Leave a gap in the indices for each absent row and cell."""
	assertEqualTo(flattenTriangle(triangle, rowLength, rowStart, offset), expected, flattenTriangle.__name__, triangle, rowLength, rowStart, offset)

@pytest.mark.parametrize('index, rowLength, rowStart, offset, expected', (
	pytest.param(1, int, 2, 1, (2, 0), id='offset')
	, pytest.param(5, int, 2, 1, (3, 2), id='rowEnd')
	, pytest.param(6, int, 2, 1, (4, 0), id='rowFirst')
	, pytest.param(7, (1, 2, 0, 3).__getitem__, 0, 4, (3, 0), id='afterRowEmpty')
))
def test_locateIndex(index: int, rowLength: Callable[[int], int], rowStart: int, offset: int, expected: tuple[int, int]) -> None:
	"""Count columns from zero, and skip a row without cells."""
	assertEqualTo(locateIndex(index, rowLength, rowStart, offset), expected, locateIndex.__name__, index, rowLength, rowStart, offset)

@pytest.mark.parametrize('n, rowLength, rowStart, offset, expected', (
	pytest.param(2, int, 2, 1, range(1, 3), id='rowFirst')
	, pytest.param(4, int, 2, 1, range(6, 10), id='rowThird')
	, pytest.param(2, (1, 2, 0, 3).__getitem__, 0, 4, range(7, 7), id='rowEmpty')
))
def test_locateRow(n: int, rowLength: Callable[[int], int], rowStart: int, offset: int, expected: range) -> None:
	"""The range has one index for each cell of the complete row."""
	assertEqualTo(locateRow(n, rowLength, rowStart, offset), expected, locateRow.__name__, n, rowLength, rowStart, offset)

@pytest.mark.parametrize('length, indexes, values, expected', (
	pytest.param(3, 5, (2, 3, 5), numpy.array([[0, 0, 1, 0, 0], [0, 0, 1, 3, 0], [0, 0, 2, 5, 0]], dtype=numpy.int64), id='shape3x5'),
))
def test_ShapeSlicer(length: int, indexes: int, values: tuple[int, ...], expected: 形Array2Dint64) -> None:
	"""`ShapeArray` and `ShapeSlicer`, constructed with keywords, shape and index arrays inside Numba-compiled code."""
	assert_array_equal(assignShapeSlicersNumba(length, indexes, values), expected, ShapeSlicer.__name__, length, indexes, values)
