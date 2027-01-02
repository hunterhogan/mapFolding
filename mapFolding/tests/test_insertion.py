"""Representative foldings from the insertion algorithm, `mapFolding.algorithms.insertion.doTheNeedful`."""
from __future__ import annotations

from functools import partial
from humpyToolz import compose
from itertools import repeat
from mapFolding import leafOrigin, pileOrigin
from mapFolding.algorithms import insertion
from mapFolding.algorithms.iff import foldingValid吗
from mapFolding.beDRY import getTotalLeaves
from mapFolding.tests import assertEqualTo
from mapFolding.theTypes import 形NumPyTotalLeaves
from operator import itemgetter
from typing import TYPE_CHECKING
import pytest

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit
	from mapFolding.theTypes import Folding, 形ArrayTotalLeaves2D
	from pathlib import Path

@pytest.mark.parametrize('CPUlimit', (1, 2))
@pytest.mark.parametrize('repositoryDataRoot', (
	pytest.param({(7,): [(0, 1, 2, 3, 4, 5, 6)]}, id='mapAnteAbsent')
	, pytest.param({
		(2,): [(0, 1)]
		, (2, 2): [(0, 1, 3, 2)]
		, (2, 3): [(0, 1, 3, 2, 4, 5), (0, 1, 5, 3, 2, 4), (0, 1, 3, 5, 4, 2), (0, 1, 4, 5, 3, 2), (0, 4, 5, 1, 3, 2)]
		, (2, 2, 2): [(0, 1, 3, 2, 6, 7, 5, 4), (0, 1, 5, 7, 3, 2, 6, 4)]
	}, id='mapAnte')
), indirect=True)
@pytest.mark.parametrize('mapShape, expected, albumKnown', (
	pytest.param((1,), 1, None, id='p1')
	, pytest.param((2,), 1, (2,), id='p2')
	, pytest.param((1, 2), 1, (1, 2), id='p1x2')
	, pytest.param((1, 5), 5, (1, 5), id='p1x5')
	, pytest.param((5,), 5, (1, 5), id='p5')
	, pytest.param((2, 2), 1, (2, 2), id='p2x2')
	, pytest.param((2, 2, 2), 2, (2, 2, 2), id='p2x2x2')
	, pytest.param((2, 3), 5, (2, 3), id='p2x3')
	, pytest.param((2, 1, 3), 5, (2, 3), id='p2x1x3')
	, pytest.param((2, 4), 20, (2, 4), id='p2x4')
	, pytest.param((2, 5), 99, (2, 5), id='p2x5')
	, pytest.param((2, 6), 438, (2, 6), id='p2x6')
	, pytest.param((3, 2), 5, None, id='p3x2')
	, pytest.param((3, 4), 648, (3, 4), id='p3x4')
	, pytest.param((2, 3, 2), 102, None, id='p2x3x2')
	, pytest.param((2, 2, 3), 102, None, id='p2x2x3')
	, pytest.param((2, 2, 2, 2), 12, (2, 2, 2, 2), id='p2x2x2x2')
	, pytest.param((3, 3), 76, (3, 3), id='p3x3')
), indirect=['albumKnown'])
def test_insertion(repositoryDataRoot: Path, albumKnown: tuple[Folding, ...], mapShape: tuple[int, ...], CPUlimit: ConcurrencyLimit, expected: int) -> None:
	"""The distinct representatives are valid foldings of every leaf, whether or not the dataset has a smaller map.

	(AI generated docstring)

	By the docstring, each representative has the origin leaf at the origin pile, and leaf one precedes leaf two in it. A map of
	fewer than three leaves has the leaves of `(1, 2)` that exist. The representatives include every folding of the sample map named by
	`albumKnown`. By the docstring, `p2x2x3` does not extend `p2x2x2`, which lacks representatives.
	"""
	foldings: 形ArrayTotalLeaves2D = insertion.doTheNeedful(mapShape, CPUlimit)
	album: list[Folding] = list(map(tuple, foldings.tolist()))
	totalLeaves: int = getTotalLeaves(mapShape)

	assertEqualTo((foldings.shape, foldings.dtype), ((expected, totalLeaves), 形NumPyTotalLeaves), insertion.doTheNeedful.__name__, mapShape, CPUlimit)
	assertEqualTo(len(set(album)), expected, insertion.doTheNeedful.__name__, mapShape, CPUlimit)
	assertEqualTo(set(map(frozenset, album)), {frozenset(range(totalLeaves))}, insertion.doTheNeedful.__name__, mapShape, CPUlimit)
	assertEqualTo(set(map(itemgetter(pileOrigin), album)), {leafOrigin}, insertion.doTheNeedful.__name__, mapShape, CPUlimit)
	assertEqualTo(set(map(tuple, map(filter, repeat((1, 2).__contains__), album))), {(1, 2)[:totalLeaves - 1]}, insertion.doTheNeedful.__name__
		, mapShape, CPUlimit)
	assertEqualTo(all(map(partial(foldingValid吗, mapShape=mapShape), album)), True, insertion.doTheNeedful.__name__, mapShape, CPUlimit)
	assertEqualTo(set(albumKnown).difference(album), set(), insertion.doTheNeedful.__name__, mapShape, CPUlimit)

@pytest.mark.parametrize('mapShape, albumKnown, repositoryDataRoot, foldingAnte', (
	pytest.param((2, 5), (2, 5), {(2, 4): [(0, 1, 5, 7, 3, 2, 6, 4)]}, (0, 1, 5, 7, 3, 2, 6, 4), id='p2x5-p2x4')
	, pytest.param((3, 4), (3, 4), {(3, 3): [(0, 1, 7, 4, 5, 8, 2, 3, 6)]}, (0, 1, 7, 4, 5, 8, 2, 3, 6), id='p3x4-p3x3')
	, pytest.param((2, 2, 2, 2), (2, 2, 2, 2), {(2, 2, 2): [(0, 1, 5, 7, 3, 2, 6, 4)]}, (0, 1, 5, 7, 3, 2, 6, 4), id='p2x2x2x2-p2x2x2')
	, pytest.param((2, 5), (2, 5), {(2, 3): [(0, 1, 5, 3, 2, 4)]}, (0,), id='p2x5-p2x3')
), indirect=['albumKnown', 'repositoryDataRoot'])
def test_insertionFoldingAnte(repositoryDataRoot: Path, albumKnown: tuple[Folding, ...], mapShape: tuple[int, ...], foldingAnte: Folding) -> None:
	"""The dataset has one folding of a smaller map, so the result has only the foldings that extend `foldingAnte`, and the dataset does not change.

	(AI generated docstring)

	The foldings that extend `foldingAnte` are the foldings in which its leaves have the same order. `p2x5` extends only `p2x4`, so with
	`p2x3` alone, it starts from one leaf.
	"""
	boxOfPathFilenames: set[Path] = set(repositoryDataRoot.rglob('*'))
	assertEqualTo(sorted(map(tuple, insertion.doTheNeedful(mapShape, 1).tolist()))
		, sorted(filter(compose(foldingAnte.__eq__, tuple, partial(filter, len(foldingAnte).__gt__)), albumKnown)), insertion.doTheNeedful.__name__, mapShape)
	assertEqualTo(set(repositoryDataRoot.rglob('*')), boxOfPathFilenames, insertion.doTheNeedful.__name__, mapShape)

@pytest.mark.parametrize('CPUlimit', (1, 2))
@pytest.mark.parametrize('mapShape, expected, match', (
	pytest.param((), ValueError, 'did not receive a value for `mapShape`', id='noDimensions')
	, pytest.param((-2, 3), ValueError, 'at least one positive integer dimension', id='negativeDimension')
	, pytest.param((0,), ValueError, 'at least one leaf', id='zeroLeaves')
	, pytest.param((2, 0), ValueError, 'at least one leaf', id='p2x0')
))
def test_insertionError(mapShape: tuple[int, ...], CPUlimit: ConcurrencyLimit, expected: type[Exception], match: str) -> None:
	with pytest.raises(expected, match=match):
		insertion.doTheNeedful(mapShape, CPUlimit)
