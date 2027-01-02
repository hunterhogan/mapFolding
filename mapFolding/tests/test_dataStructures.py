"""Connections between leaves, groups of symmetric foldings, the parts of the foldings of a map, triangle diagonals and flattening, and array shapes and slicers inside Numba-compiled code."""
from __future__ import annotations

from collections import Counter
from functools import partial
from humpyToolz import compose
from itertools import pairwise, repeat, starmap
from mapFolding import leafOrigin, pileOrigin
from mapFolding.algorithms.iff import foldingValid吗
from mapFolding.dataStructures import (
	flattenTriangle, locateIndex, locateRow, makeConnectionGraph, makeGroupsCycle, makeGroupsExchange, makeGroupsReverse, makeLookupDiagonal,
	makePartsFoldings, makeTriangle, selectFoldingOfGroup, ShapeSlicer)
from mapFolding.oeis import makeMapShape
from mapFolding.tests import assert_array_equal, assertEqualTo
from mapFolding.tests.dataSamples.callables import assignShapeSlicersNumba
from mapFolding.tests.dataSamples.triangles import triangleBeyondInt64, triangleDense, triangleInt64Edges
from operator import attrgetter, floordiv, itemgetter, methodcaller
from pyarrow import schema, uint8
from typing import TYPE_CHECKING
import numpy
import pytest

if TYPE_CHECKING:
	from collections.abc import Callable, Iterable
	from mapFolding.oeis import OEISid
	from mapFolding.theTypes import Folding, 形ArrayInteger2D, 形PartFoldings, 形Triangle
	from numpy import unsignedinteger
	from pyarrow import Table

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

markParametrizeAlbums: pytest.MarkDecorator = pytest.mark.parametrize('oeisID, n, albumKnown', (
	pytest.param('A000136', 2, (1, 2), id='p1x2')
	, pytest.param('A000136', 5, (1, 5), id='p1x5')
	, pytest.param('A001415', 3, (2, 3), id='p2x3')
	, pytest.param('A001415', 6, (2, 6), id='p2x6')
	, pytest.param('A001416', 4, (3, 4), id='p3x4')
	, pytest.param('A001418', 3, (3, 3), id='p3x3')
	, pytest.param('A001417', 3, (2, 2, 2), id='p2x2x2')
	, pytest.param('A001417', 4, (2, 2, 2, 2), id='p2x2x2x2')
), indirect=['albumKnown'])

@pytest.mark.parametrize('foldings, expected', (
	pytest.param([(0,)], [(0,)], id='p1')
	, pytest.param([(0, 1)], [(0, 1), (1, 0)], id='p1x2')
	, pytest.param([(0, 2, 1), (0, 1, 2)], [(0, 2, 1), (2, 1, 0), (1, 0, 2), (0, 1, 2), (1, 2, 0), (2, 0, 1)], id='p1x3')
	, pytest.param([(0, 1, 3, 2)], [(0, 1, 3, 2), (1, 3, 2, 0), (3, 2, 0, 1), (2, 0, 1, 3)], id='p2x2')
))
def test_makeGroupsCycle(foldings: list[Folding], expected: list[Folding]) -> None:
	groups: 形ArrayInteger2D[numpy.uint8] = makeGroupsCycle(numpy.array(foldings, dtype=numpy.uint8))
	assert_array_equal(groups[:len(foldings)], numpy.array(foldings, dtype=numpy.uint8), makeGroupsCycle.__name__, foldings)
	assertEqualTo(Counter(map(tuple, groups.tolist())), Counter(expected), makeGroupsCycle.__name__, foldings)

@pytest.mark.parametrize('foldings, mapShape, expected', (
	pytest.param([(0,)], (1,), [(0,)], id='p1')
	, pytest.param([(0, 1)], (1, 2), [(0, 1)], id='p1x2')
	, pytest.param([(0, 2, 1), (0, 1, 2)], (1, 1, 3), [(0, 2, 1), (0, 1, 2)], id='p1x1x3')
	, pytest.param([(0, 1, 3, 2)], (2, 2), [(0, 1, 3, 2), (0, 2, 3, 1)], id='p2x2')
	, pytest.param([(0, 1, 3, 2, 4, 5)], (2, 3), [(0, 1, 3, 2, 4, 5)], id='p2x3')
	, pytest.param([(0, 1, 2, 5, 4, 3, 6, 7, 8)], (3, 3), [(0, 1, 2, 5, 4, 3, 6, 7, 8), (0, 3, 6, 7, 4, 1, 2, 5, 8)], id='p3x3')
	, pytest.param([(0, 1, 3, 2, 4, 5, 11, 10, 8, 9, 7, 6)], (2, 3, 2)
		, [(0, 1, 3, 2, 4, 5, 11, 10, 8, 9, 7, 6), (0, 6, 8, 2, 4, 10, 11, 5, 3, 9, 7, 1)], id='p2x3x2')
	, pytest.param([(0, 1, 3, 2, 6, 7, 5, 4)], (2, 2, 2), [(0, 1, 3, 2, 6, 7, 5, 4), (0, 1, 5, 4, 6, 7, 3, 2), (0, 2, 3, 1, 5, 7, 6, 4)
		, (0, 2, 6, 4, 5, 7, 3, 1), (0, 4, 5, 1, 3, 7, 6, 2), (0, 4, 6, 2, 3, 7, 5, 1)], id='p2x2x2')
))
def test_makeGroupsExchange(foldings: list[Folding], mapShape: tuple[int, ...], expected: list[Folding]) -> None:
	groups: 形ArrayInteger2D[numpy.uint8] = makeGroupsExchange(numpy.array(foldings, dtype=numpy.uint8), mapShape)
	assert_array_equal(groups[:len(foldings)], numpy.array(foldings, dtype=numpy.uint8), makeGroupsExchange.__name__, foldings, mapShape)
	assertEqualTo(Counter(map(tuple, groups.tolist())), Counter(expected), makeGroupsExchange.__name__, foldings, mapShape)

@pytest.mark.parametrize('foldings, expected', (
	pytest.param([(0,)], [(0,)], id='p1')
	, pytest.param([(0, 1)], [(0, 1)], id='p1x2')
	, pytest.param([(0, 1, 2)], [(0, 1, 2), (0, 2, 1)], id='p1x3')
	, pytest.param([(0, 1, 3, 2)], [(0, 1, 3, 2), (0, 2, 3, 1)], id='p2x2')
	, pytest.param([(0, 1, 3, 2, 4, 5), (0, 1, 5, 3, 2, 4)], [(0, 1, 3, 2, 4, 5), (0, 1, 5, 3, 2, 4), (0, 5, 4, 2, 3, 1), (0, 4, 2, 3, 5, 1)], id='p2x3')
))
def test_makeGroupsReverse(foldings: list[Folding], expected: list[Folding]) -> None:
	"""With one leaf or two leaves, the reverse is the same folding, so each folding appears once."""
	groups: 形ArrayInteger2D[numpy.uint8] = makeGroupsReverse(numpy.array(foldings, dtype=numpy.uint8))
	assert_array_equal(groups[:len(foldings)], numpy.array(foldings, dtype=numpy.uint8), makeGroupsReverse.__name__, foldings)
	assertEqualTo(Counter(map(tuple, groups.tolist())), Counter(expected), makeGroupsReverse.__name__, foldings)

@pytest.mark.parametrize('foldings, mapShape, expected', (
	pytest.param([(0, 1, 3, 2)], (2, 2), {(0, 1, 3, 2): 2, (0, 2, 3, 1): 2}, id='p2x2'),
))
def test_makeGroupsReverseExchange(foldings: list[Folding], mapShape: tuple[int, ...], expected: dict[Folding, int]) -> None:
	"""In a 2 × 2 map, the reverse and the exchange make the same folding, so using both makes each folding twice.

	(AI generated docstring)
	"""
	groups: 形ArrayInteger2D[numpy.uint8] = makeGroupsReverse(makeGroupsExchange(numpy.array(foldings, dtype=numpy.uint8), mapShape))
	assertEqualTo(Counter(map(tuple, groups.tolist())), Counter(expected), makeGroupsReverse.__name__, foldings, mapShape)

@markParametrizeAlbums
def test_makeGroupsCycleAlbum(albumKnown: tuple[Folding, ...], oeisID: OEISid, n: int) -> None:
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
	foldings: 形ArrayInteger2D[numpy.uint8] = numpy.array(albumKnown, dtype=numpy.uint8)
	groups: 形ArrayInteger2D[numpy.uint8] = makeGroupsCycle(foldings)
	assert_array_equal(groups[:len(foldings)], foldings, makeGroupsCycle.__name__, mapShape)
	assertEqualTo(all(map(partial(foldingValid吗, mapShape=mapShape), map(tuple, groups.tolist()))), True, makeGroupsCycle.__name__, mapShape)

@markParametrizeAlbums
def test_makeGroupsExchangeAlbum(albumKnown: tuple[Folding, ...], oeisID: OEISid, n: int) -> None:
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
	foldings: 形ArrayInteger2D[numpy.uint8] = numpy.array(albumKnown, dtype=numpy.uint8)
	groups: 形ArrayInteger2D[numpy.uint8] = makeGroupsExchange(foldings, mapShape)
	assert_array_equal(groups[:len(foldings)], foldings, makeGroupsExchange.__name__, mapShape)
	assertEqualTo(all(map(partial(foldingValid吗, mapShape=mapShape), map(tuple, groups.tolist()))), True, makeGroupsExchange.__name__, mapShape)

@markParametrizeAlbums
def test_makeGroupsReverseAlbum(albumKnown: tuple[Folding, ...], oeisID: OEISid, n: int) -> None:
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
	foldings: 形ArrayInteger2D[numpy.uint8] = numpy.array(albumKnown, dtype=numpy.uint8)
	groups: 形ArrayInteger2D[numpy.uint8] = makeGroupsReverse(foldings)
	assert_array_equal(groups[:len(foldings)], foldings, makeGroupsReverse.__name__, mapShape)
	assertEqualTo(all(map(partial(foldingValid吗, mapShape=mapShape), map(tuple, groups.tolist()))), True, makeGroupsReverse.__name__, mapShape)

@pytest.mark.parametrize('foldings, makeGroups, expected', (
	pytest.param([(0,)], makeGroupsReverse, [(0,)], id='p1-reverse')
	, pytest.param([(0, 1)], makeGroupsReverse, [(0, 1)], id='p1x2-reverse')
	, pytest.param([(0, 2, 1)], makeGroupsReverse, [(0, 2, 1)], id='p1x3-reverse')
	, pytest.param([(0, 2, 1), (0, 1, 2)], partial(makeGroupsExchange, mapShape=(1, 1, 3)), [(0, 2, 1), (0, 1, 2)], id='p1x1x3-exchange')
	, pytest.param([(0, 2, 3, 1)], compose(makeGroupsReverse, partial(makeGroupsExchange, mapShape=(2, 2))), [(0, 2, 3, 1)], id='p2x2-reverseExchange')
	, pytest.param([(0, 5, 4, 2, 3, 1), (0, 1, 5, 3, 2, 4)], makeGroupsReverse, [(0, 5, 4, 2, 3, 1), (0, 1, 5, 3, 2, 4)], id='p2x3-reverse')
))
def test_selectFoldingOfGroup(foldings: list[Folding], makeGroups: Callable[[形ArrayInteger2D[numpy.uint8]], 形ArrayInteger2D[numpy.uint8]], expected: list[Folding]) -> None:
	"""Each group has one member among `foldings`, so every folding is selected, in the order of `foldings`.

	(AI generated docstring)
	"""
	assert_array_equal(selectFoldingOfGroup(numpy.array(foldings, dtype=numpy.uint8), makeGroups), numpy.array(expected, dtype=numpy.uint8)
		, selectFoldingOfGroup.__name__, foldings, makeGroups)

@markParametrizeAlbums
def test_selectFoldingOfGroupAlbum(albumKnown: tuple[Folding, ...], oeisID: OEISid, n: int, expected: int) -> None:
	"""The album lacks some members of each group, and the groups of the selected foldings are every folding of the map, each once.

	(AI generated docstring)

	The album of a map with at least three dimensions, all of length two, has two members of each group. A map of 2 × 2 is absent,
	because its reverse and its exchange make the same folding.
	"""
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
	makeGroups: Callable[[形ArrayInteger2D[numpy.uint8]], 形ArrayInteger2D[numpy.uint8]] = compose(makeGroupsReverse, partial(makeGroupsExchange, mapShape=mapShape))
	foldings: 形ArrayInteger2D[numpy.uint8] = selectFoldingOfGroup(numpy.array(albumKnown, dtype=numpy.uint8), makeGroups)
	album: tuple[Folding, ...] = tuple(map(tuple, foldings.tolist()))
	assertEqualTo(album, tuple(filter(set(album).__contains__, albumKnown)), selectFoldingOfGroup.__name__, mapShape)
	albumGroups: list[Folding] = list(map(tuple, makeGroupsCycle(makeGroups(foldings)).tolist()))
	assertEqualTo(len(albumGroups), expected, selectFoldingOfGroup.__name__, mapShape)
	assertEqualTo(len(set(albumGroups)), expected, selectFoldingOfGroup.__name__, mapShape)
	assertEqualTo(all(map(partial(foldingValid吗, mapShape=mapShape), albumGroups)), True, selectFoldingOfGroup.__name__, mapShape)

@markParametrizeAlbums
def test_selectFoldingOfGroupComplete(albumKnown: tuple[Folding, ...], oeisID: OEISid, n: int, expected: int) -> None:
	"""From every folding of the map, in another order than `makeGroups` makes them, one folding of each group is selected.

	(AI generated docstring)
	"""
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
	makeGroups: Callable[[形ArrayInteger2D[numpy.uint8]], 形ArrayInteger2D[numpy.uint8]] = compose(makeGroupsCycle, makeGroupsReverse, partial(makeGroupsExchange, mapShape=mapShape))
	foldingsMap: 形ArrayInteger2D[numpy.uint8] = makeGroups(selectFoldingOfGroup(numpy.array(albumKnown, dtype=numpy.uint8), makeGroups))[::-1]
	foldings: 形ArrayInteger2D[numpy.uint8] = selectFoldingOfGroup(foldingsMap, makeGroups)
	album: tuple[Folding, ...] = tuple(map(tuple, foldings.tolist()))
	assertEqualTo(album, tuple(filter(set(album).__contains__, map(tuple, foldingsMap.tolist()))), selectFoldingOfGroup.__name__, mapShape)
	albumGroups: list[Folding] = list(map(tuple, makeGroups(foldings).tolist()))
	assertEqualTo(len(albumGroups), expected, selectFoldingOfGroup.__name__, mapShape)
	assertEqualTo(len(set(albumGroups)), expected, selectFoldingOfGroup.__name__, mapShape)

@pytest.mark.parametrize('foldings, mapShape, expected', (
	pytest.param([(0,)], (1,), {'foldingOfGroup': [(0,)], 'leavesOrdered': [(0,)], 'leafOriginFirst': [(0,)], 'everyFolding': [(0,)]}, id='p1')
	, pytest.param([(0, 1)], (2,), {'foldingOfGroup': [(0, 1)], 'leavesOrdered': [(0, 1)], 'leafOriginFirst': [(0, 1)]
		, 'everyFolding': [(0, 1), (1, 0)]}, id='p2')
	, pytest.param([(0, 1, 2)], (1, 1, 3), {'foldingOfGroup': [(0, 1, 2)], 'leavesOrdered': [(0, 1, 2)], 'leafOriginFirst': [(0, 1, 2), (0, 2, 1)]
		, 'everyFolding': [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]}, id='p1x1x3')
	, pytest.param([(0, 1, 3, 2)], (2, 2), {'foldingOfGroup': [(0, 1, 3, 2)], 'leavesOrdered': [(0, 1, 3, 2)]
		, 'leafOriginFirst': [(0, 1, 3, 2), (0, 2, 3, 1)], 'everyFolding': [(0, 1, 3, 2), (0, 2, 3, 1), (1, 0, 2, 3), (1, 3, 2, 0)
			, (2, 0, 1, 3), (2, 3, 1, 0), (3, 1, 0, 2), (3, 2, 0, 1)]}, id='p2x2')
	, pytest.param([(0, 1, 3, 2)], (2, 1, 2), {'foldingOfGroup': [(0, 1, 3, 2)], 'leavesOrdered': [(0, 1, 3, 2)]
		, 'leafOriginFirst': [(0, 1, 3, 2), (0, 2, 3, 1)], 'everyFolding': [(0, 1, 3, 2), (0, 2, 3, 1), (1, 0, 2, 3), (1, 3, 2, 0)
			, (2, 0, 1, 3), (2, 3, 1, 0), (3, 1, 0, 2), (3, 2, 0, 1)]}, id='p2x1x2')
))
def test_makePartsFoldings(foldings: list[Folding], mapShape: tuple[int, ...], expected: dict[形PartFoldings, list[Folding]]) -> None:
	"""Each part is a table with one column of bytes for each pile.

	(AI generated docstring)

	With one leaf or two leaves, the reverse of a folding is the same folding. In a 2 × 2 map, the reverse and the exchange make the
	same folding, so the first part has one row instead of one half.
	"""
	parts: dict[形PartFoldings, Table] = dict(makePartsFoldings(numpy.array(foldings, dtype=numpy.uint8), mapShape))
	assertEqualTo(dict(zip(parts, map(list, starmap(zip, map(dict.values, map(methodcaller('to_pydict'), parts.values())))), strict=True)), expected
		, makePartsFoldings.__name__, foldings, mapShape)
	assertEqualTo(list(map(attrgetter('schema'), parts.values())), [schema(zip(map('pile{}'.format, range(len(foldings[0]))), repeat(uint8())))] * 4
		, makePartsFoldings.__name__, foldings, mapShape)

@pytest.mark.parametrize('oeisID, n, albumKnown, divisors', (
	pytest.param('A000136', 2, (1, 2), (2, 2, 2, 1), id='p1x2')
	, pytest.param('A000136', 5, (1, 5), (10, 10, 5, 1), id='p1x5')
	, pytest.param('A001415', 2, (2, 2), (8, 8, 4, 1), id='p2x2')
	, pytest.param('A001415', 3, (2, 3), (12, 12, 6, 1), id='p2x3')
	, pytest.param('A001415', 6, (2, 6), (24, 24, 12, 1), id='p2x6')
	, pytest.param('A001416', 4, (3, 4), (24, 24, 12, 1), id='p3x4')
	, pytest.param('A001418', 3, (3, 3), (36, 18, 9, 1), id='p3x3')
	, pytest.param('A001417', 3, (2, 2, 2), (96, 48, 8, 1), id='p2x2x2')
	, pytest.param('A001417', 4, (2, 2, 2, 2), (768, 384, 16, 1), id='p2x2x2x2')
), indirect=['albumKnown'])
def test_makePartsFoldingsAlbum(albumKnown: tuple[Folding, ...], oeisID: OEISid, n: int, divisors: tuple[int, int, int, int], expected: int) -> None:
	"""Each part includes the part before it, and its number of rows is a(n) divided by the product of the symmetries that it omits.

	(AI generated docstring)

	The last part is every folding of the map, and the groups of the first part are every folding with leaf 0 first.
	"""
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
	parts: dict[形PartFoldings, Table] = dict(makePartsFoldings(numpy.array(albumKnown, dtype=numpy.uint8), mapShape))
	lookupAlbums: dict[形PartFoldings, set[Folding]] = dict(zip(parts
		, map(set, starmap(zip, map(dict.values, map(methodcaller('to_pydict'), parts.values())))), strict=True))

	assertEqualTo(list(map(attrgetter('num_rows'), parts.values())), list(map(floordiv, repeat(expected, 4), divisors, strict=True)), makePartsFoldings.__name__, mapShape)
	assertEqualTo(list(map(len, lookupAlbums.values())), list(map(floordiv, repeat(expected, 4), divisors, strict=True)), makePartsFoldings.__name__, mapShape)
	assertEqualTo(list(starmap(set.issubset, pairwise(lookupAlbums.values()))), [True] * 3, makePartsFoldings.__name__, mapShape)
	assertEqualTo(lookupAlbums['leavesOrdered'], set(albumKnown), makePartsFoldings.__name__, mapShape)
	assertEqualTo(lookupAlbums['leafOriginFirst'], set(filter(compose(leafOrigin.__eq__, itemgetter(pileOrigin)), lookupAlbums['everyFolding']))
		, makePartsFoldings.__name__, mapShape)
	assertEqualTo(all(map(partial(foldingValid吗, mapShape=mapShape), lookupAlbums['everyFolding'])), True, makePartsFoldings.__name__, mapShape)
	assertEqualTo(set(map(tuple, makeGroupsReverse(makeGroupsExchange(
			numpy.array(tuple(lookupAlbums['foldingOfGroup']), dtype=numpy.uint8), mapShape)).tolist())), lookupAlbums['leafOriginFirst']
		, makePartsFoldings.__name__, mapShape)

@pytest.mark.parametrize('partKnown', ('leavesOrdered', 'leafOriginFirst', 'everyFolding'))
@pytest.mark.parametrize(markParametrizeAlbums.args[0], (*markParametrizeAlbums.args[1], pytest.param('A001415', 2, (2, 2), id='p2x2'))
	, **markParametrizeAlbums.kwargs)
def test_makePartsFoldingsPartKnown(albumKnown: tuple[Folding, ...], oeisID: OEISid, n: int, partKnown: 形PartFoldings) -> None:
	"""The foldings of `partKnown`, in the opposite order, make the same parts as the album.

	(AI generated docstring)

	The part `foldingOfGroup` is not in the domain, because it lacks foldings of the part `leavesOrdered`.
	"""
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
	parts: dict[形PartFoldings, Table] = dict(makePartsFoldings(numpy.array(albumKnown, dtype=numpy.uint8), mapShape))
	foldings: 形ArrayInteger2D[numpy.uint8] = numpy.column_stack(parts[partKnown].columns)[::-1]
	assertEqualTo(dict(makePartsFoldings(foldings, mapShape)), parts, makePartsFoldings.__name__, partKnown, mapShape)

@pytest.mark.parametrize('partLast, expected', (
	pytest.param('foldingOfGroup', ['foldingOfGroup'], id='foldingOfGroup')
	, pytest.param('leavesOrdered', ['foldingOfGroup', 'leavesOrdered'], id='leavesOrdered')
	, pytest.param('leafOriginFirst', ['foldingOfGroup', 'leavesOrdered', 'leafOriginFirst'], id='leafOriginFirst')
	, pytest.param('everyFolding', ['foldingOfGroup', 'leavesOrdered', 'leafOriginFirst', 'everyFolding'], id='everyFolding')
))
@pytest.mark.parametrize('mapShape, albumKnown', (pytest.param((2, 3), (2, 3), id='p2x3'), pytest.param((2, 2, 2), (2, 2, 2), id='p2x2x2'))
	, indirect=['albumKnown'])
def test_makePartsFoldingsPartLast(albumKnown: tuple[Folding, ...], mapShape: tuple[int, ...], partLast: 形PartFoldings, expected: list[形PartFoldings]) -> None:
	"""The parts end with `partLast`, and they are the same as without a limit.

	(AI generated docstring)
	"""
	foldings: 形ArrayInteger2D[numpy.uint8] = numpy.array(albumKnown, dtype=numpy.uint8)
	parts: list[tuple[形PartFoldings, Table]] = list(makePartsFoldings(foldings, mapShape, partLast))
	assertEqualTo(list(map(itemgetter(0), parts)), expected, makePartsFoldings.__name__, mapShape, partLast)
	assertEqualTo(parts, list(makePartsFoldings(foldings, mapShape))[:len(expected)], makePartsFoldings.__name__, mapShape, partLast)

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
def test_ShapeSlicer(length: int, indexes: int, values: tuple[int, ...], expected: 形ArrayInteger2D[numpy.int64]) -> None:
	"""`ShapeArray` and `ShapeSlicer`, constructed with keywords, shape and index arrays inside Numba-compiled code."""
	assert_array_equal(assignShapeSlicersNumba(length, indexes, values), expected, ShapeSlicer.__name__, length, indexes, values)
