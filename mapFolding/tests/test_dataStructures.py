"""Triangle diagonals and flattening, and array shapes and slicers inside Numba-compiled code."""
from __future__ import annotations

from mapFolding.dataStructures import flattenTriangle, makeLookupDiagonal, makeTriangle, ShapeSlicer
from mapFolding.tests import assert_array_equal, assertEqualTo
from mapFolding.tests.dataSamples.callables import assignShapeSlicersNumba
from mapFolding.tests.dataSamples.triangles import triangleBeyondInt64, triangleDense, triangleInt64Edges
from typing import TYPE_CHECKING
import numpy
import pytest

if TYPE_CHECKING:
	from collections.abc import Callable, Iterable
	from mapFolding.theTypes import 形Array2Dint64, 形Triangle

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
	"""Reference: hand-derived from the docstring: row n starts at index `offset` plus the lengths of the rows from `rowStart` before n,
	whether or not those rows are present.
	"""
	assertEqualTo(flattenTriangle(triangle, rowLength, rowStart, offset), expected, flattenTriangle.__name__, triangle, rowLength, rowStart, offset)

@pytest.mark.parametrize('length, indexes, values, expected', (
	pytest.param(3, 5, (2, 3, 5), numpy.array([[0, 0, 1, 0, 0], [0, 0, 1, 3, 0], [0, 0, 2, 5, 0]], dtype=numpy.int64), id='shape3x5'),
))
def test_ShapeSlicer(length: int, indexes: int, values: tuple[int, ...], expected: 形Array2Dint64) -> None:
	"""`ShapeArray` and `ShapeSlicer`, constructed with keywords, shape and index arrays inside Numba-compiled code.

	Reference: hand-derived from the docstring of `assignShapeSlicersNumba`: index 2 holds (2, 3, 5) >> 1 = (1, 1, 2), and index 3 holds
	(0, 3, 5).
	"""
	assert_array_equal(assignShapeSlicersNumba(length, indexes, values), expected, ShapeSlicer.__name__, length, indexes, values)
