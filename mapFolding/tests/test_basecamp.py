"""Count and enumerate foldings and meanders with each algorithm.

Each `flow` that selects an algorithm is a dimension, so a `flow` added to a parametrization meets every map there.
"""
from __future__ import annotations

from collections import Counter
from itertools import chain, product as CartesianProduct, repeat
from mapFolding.algorithms.matrixMeandersShare import getTotalBuckets
from mapFolding.basecamp import countFolds, countFoldsSymmetric, countMeanders, enumerateSequences
from mapFolding.dataBaskets import StateMeanders
from mapFolding.kitFilesystem import readAlbum, readText
from mapFolding.oeis import makeMapShape
from mapFolding.tests import assertEqualTo, messageTestFailure
from mapFolding.tests.dataSamples.albums import (
	albumMeanders3, albumMeanders4, albumMeanderShapes4, albumSemi4, albumSemi6, albumSemi7, albumSemiSymmetric4, albumSemiSymmetric7,
	albumStamps4, albumStampsBlank4, contentsAlbumSemi4)
from operator import attrgetter
from pathlib import Path
from typing import Literal, LiteralString, TYPE_CHECKING
import pytest

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit
	from mapFolding.oeis import OEISid
	from mapFolding.theTypes import Folding

@pytest.mark.parametrize('oeisID, n, flow', tuple(chain(
	CartesianProduct(('A000136',), (2, 3, 12), (boxOfFlowsNumba := ('numba', 'theorem2Numba', 'daoOfMapFoldingNumba')))
	, CartesianProduct(('A001415',), (2, 3, 9), boxOfFlowsNumba)
	, CartesianProduct(('A001416',), (2, 4, 6), boxOfFlowsNumba)
	, CartesianProduct(('A001417',), (3, 5), boxOfFlowsNumba)
	, CartesianProduct(('A001418',), (4,), boxOfFlowsNumba)
	, CartesianProduct(('A195646',), (2,), boxOfFlowsNumba)
	, CartesianProduct(('A001418',), (1, 2, 3, 5), ('pNxN',))
	, CartesianProduct(('A000136',), (2, 3, 12), (boxOfFlowsPython := ('daoOfMapFolding', 'theorem2', 'theorem2Trimmed')))
	, CartesianProduct(('A001415',), (2, 3, 6), boxOfFlowsPython)
	, CartesianProduct(('A001416',), (2, 4), boxOfFlowsPython)
	, CartesianProduct(('A001417',), (3,), boxOfFlowsPython)
	, CartesianProduct(('A001418',), (3,), boxOfFlowsPython)
	, CartesianProduct(('A195646',), (1,), boxOfFlowsPython)
)))
def test_countFolds(oeisID: OEISid, n: int, flow: LiteralString, expected: int) -> None:
	"""Each sequence starts at its smallest index above the offset. The Python flows run about a hundred times slower, so they stop
	sooner. `'pNxN'` counts only the square maps of A001418.
	"""
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
	assertEqualTo(countFolds(mapShape, flow), expected, countFolds.__name__, mapShape, flow)

@pytest.mark.parametrize('oeisID, n, computationDivisions', (('A001417', 5, 'maximum'), ('A001415', 6, 'cpu'), ('A001416', 4, 3)))
def test_countFoldsDivided(oeisID: OEISid, n: int, computationDivisions: int | str, expected: int) -> None:
	"""A task count above one selects the parallel implementation regardless of `flow`."""
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
	assertEqualTo(countFolds(mapShape, computationDivisions=computationDivisions), expected, countFolds.__name__, mapShape
		, computationDivisions=computationDivisions)

markParametrizeFoldsWritten: pytest.MarkDecorator = pytest.mark.parametrize('oeisID, n', (('A000136', 5), ('A001415', 3)))

markParametrizePathLikeWrite: pytest.MarkDecorator = pytest.mark.parametrize('pathLikeWrite', (
	pytest.param('.', id='directoryExisting'), pytest.param('nested/sequences.album', id='pathFilenameRelative')), indirect=True)

@markParametrizePathLikeWrite
@markParametrizeFoldsWritten
def test_countFoldsWrite(pathRootJobDEFAULT: Path, oeisID: OEISid, n: int, pathLikeWrite: Path, expected: int) -> None:
	"""The only file in the job directory holds the count as decimal text."""
	countFolds(makeMapShape(oeisID, n), None, pathLikeWrite)
	assertEqualTo(tuple(map(readText, filter(Path.is_file, pathRootJobDEFAULT.rglob('*')))), (str(expected),), countFolds.__name__
		, makeMapShape(oeisID, n), None, pathLikeWrite)

@pytest.mark.parametrize('CPUlimit, computationDivisions, expected', (
	pytest.param(None, {'wrong': 'value'}, ValueError, id='computationDivisionsMapping')
	, pytest.param({'invalid': True}, 'cpu', TypeError, id='CPUlimitMapping')
	, pytest.param(['weird'], 'cpu', TypeError, id='CPUlimitList')
))
@pytest.mark.parametrize('mapShape', (pytest.param((1, 3), id='p1x3'), pytest.param((2, 3), id='p2x3')))
def test_countFoldsError(mapShape: tuple[int, ...], CPUlimit: ConcurrencyLimit, computationDivisions: int | str | None, expected: type[Exception]) -> None:
	with pytest.raises(expected):
		countFolds(mapShape, CPUlimit=CPUlimit, computationDivisions=computationDivisions)

@pytest.mark.filterwarnings('ignore::numba.core.errors.NumbaPendingDeprecationWarning')
@pytest.mark.parametrize('oeisID, n, flow', tuple(chain(
	CartesianProduct(('A007822',), (2, 7), ('algorithmNumba', 'pruneTheorem2Numba', 'theorem2Numba'))
	, CartesianProduct(('A007822',), (14,), ('pruneTheorem2Numba',))
	, CartesianProduct(('A007822',), (1,), ('algorithm', 'prune'))
	, CartesianProduct(('A007822',), (2, 5), ('algorithm', 'prune', 'pruneTheorem2', 'pruneTheorem2Trimmed', 'theorem2', 'theorem2Trimmed'))
	, CartesianProduct(('A007822',), (1, 2, 5, 17), ('matrixAxisStrip', 'matrixAxisStripOrbit'))
	, CartesianProduct(('A007822',), (1, 2, 5, 17), ('matrixAxisPileDeadEnd', 'matrixAxisPileDeadEndOrbit'))
)))
def test_countFoldsSymmetric(oeisID: OEISid, n: int, flow: LiteralString, expected: int) -> None:
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
	assertEqualTo(countFoldsSymmetric(mapShape, flow), expected, countFoldsSymmetric.__name__, mapShape, flow)

markParametrizeFlowsRestricted: pytest.MarkDecorator = pytest.mark.parametrize('flow', ('matrixAxisPileDeadEnd', 'matrixAxisPileDeadEndOrbit'
	, 'matrixAxisStrip', 'matrixAxisStripOrbit', 'pruneTheorem2', 'pruneTheorem2Numba', 'pruneTheorem2Trimmed', 'theorem2', 'theorem2Numba', 'theorem2Trimmed'))

@pytest.mark.filterwarnings('ignore::numba.core.errors.NumbaPendingDeprecationWarning')
@markParametrizeFlowsRestricted
@pytest.mark.parametrize('mapShape, expected', (pytest.param((6, 1), 3, id='p6x1'),))
def test_countFoldsSymmetricStripTransposed(mapShape: tuple[int, ...], flow: LiteralString, expected: int) -> None:
	"""A strip can have its length in either dimension."""
	assertEqualTo(countFoldsSymmetric(mapShape, flow), expected, countFoldsSymmetric.__name__, mapShape, flow)

@markParametrizeFlowsRestricted
@pytest.mark.parametrize('pathLikeWrite', ('.',), indirect=True, ids=['directoryExisting'])
@pytest.mark.parametrize('mapShape, expected', (pytest.param((4, 3), NotImplementedError, id='p4x3'), pytest.param((1, 5), NotImplementedError, id='p1x5')))
def test_countFoldsSymmetricError(pathRootJobDEFAULT: Path, mapShape: tuple[int, ...], flow: LiteralString, pathLikeWrite: Path
		, expected: type[Exception]) -> None:
	"""The exception comes before the function creates an output file."""
	with pytest.raises(expected):
		countFoldsSymmetric(mapShape, flow, pathLikeWrite)
	assertEqualTo(tuple(filter(Path.is_file, pathRootJobDEFAULT.rglob('*'))), (), countFoldsSymmetric.__name__, mapShape, flow, pathLikeWrite)

@pytest.mark.parametrize('flow, n, kind, oeisID', tuple(chain(
	CartesianProduct(('matrixMeanders', 'matrixPandas', 'matrixNumPy', 'matrixPolars'), (1, 2, 3, 11, 20, 32), ('semi',), ('A000682',))
	, CartesianProduct(('matrixMeanders', 'matrixPandas', 'matrixNumPy', 'matrixPolars'), (1, 2, 3, 11, 20, 32), ('meanders',), ('A005316',))
	, CartesianProduct(('prune', 'pruneNumPy', 'prunePandas'), (1, 2, 3, 22, 23, 30), ('semi',), ('A000682',))
	, CartesianProduct(('prune', 'pruneNumPy', 'prunePandas'), (1, 2, 3, 22, 23, 30), ('meanders',), ('A005316',))
	, CartesianProduct(('matrixAxisPile', 'matrixAxisPileNumPy', 'matrixAxisPileOrbit'), (0, 1, 2, 3, 11, 16), ('symmetric',), ('A223096',))
	, CartesianProduct(('matrixAxisPileDeadEnd', 'matrixAxisPileDeadEndOrbit'), (0, 1, 2, 3, 11, 16), ('symmetric',), ('A223096',))
	, CartesianProduct(('matrixAxisStripGap', 'matrixAxisStripGapOrbit'), (0, 1, 2, 3, 11, 16), ('symmetric',), ('A223096',))
)))
def test_countMeanders(kind: LiteralString, n: int, flow: LiteralString, oeisID: OEISid, expected: int) -> None:
	"""At n = 32, the arch codes of the matrix flows outgrow fixed-width integers, and the flows continue with Python integers.

	(AI generated docstring)

	Gap: the arch codes of the prune flows stay within fixed-width integers through n = 36, so no test reaches their Python-integer
	steps.
	"""
	assertEqualTo(countMeanders(kind, n, flow).totalMeanders, expected, countMeanders.__name__, kind, n, flow)

@pytest.mark.parametrize('bitWidthLimit', (8, 16, 32))
@pytest.mark.parametrize('flow', ('matrixNumPy', 'matrixPandas', 'pruneNumPy', 'prunePandas'))
@pytest.mark.parametrize('n, kind, oeisID', ((11, 'semi', 'A000682'), (20, 'semi', 'A000682'), (11, 'meanders', 'A005316'), (20, 'meanders', 'A005316')))
def test_countMeandersBitWidthLimit(kind: LiteralString, n: int, flow: LiteralString, bitWidthLimit: int, oeisID: OEISid, expected: int) -> None:
	"""A transfer that needs more bits than `bitWidthLimit` runs with Python integers, so a smaller limit changes only the speed.

	`'matrixPolars'` always uses its own limit of 128.
	"""
	assertEqualTo(countMeanders(flow=flow, state=StateMeanders(n, kind, bitWidthLimit=bitWidthLimit)).totalMeanders, expected, countMeanders.__name__
		, kind, n, flow, bitWidthLimit=bitWidthLimit)

@pytest.mark.parametrize('flow', ('matrixNumPy', 'matrixPandas', 'matrixPolars', 'pruneNumPy', 'prunePandas'))
@pytest.mark.parametrize('n, kind, oeisID', ((32, 'semi', 'A000682'), (32, 'meanders', 'A005316')))
def test_countMeandersBitWidthLimitWide(kind: LiteralString, n: int, flow: LiteralString, oeisID: OEISid, expected: int) -> None:
	"""A limit of 128 bits is more than NumPy and pandas can use, and the first transfers of `'semi'` need more than 64 bits."""
	assertEqualTo(countMeanders(flow=flow, state=StateMeanders(n, kind, bitWidthLimit=128)).totalMeanders, expected, countMeanders.__name__
		, kind, n, flow, bitWidthLimit=128)

@pytest.mark.parametrize('flow', ('matrixMeanders', 'matrixNumPy', 'matrixPandas', 'matrixPolars', 'prune', 'pruneNumPy', 'prunePandas'))
@pytest.mark.parametrize('lookupMeanders', (pytest.param({1 << 20: 1}, id='arcCodeBits21'),))
def test_countMeandersArcCodesNone(lookupMeanders: dict[int, int], flow: LiteralString) -> None:
	"""The arch code is more than the maximum of every boundary, so the first transfer removes it, and no meander remains."""
	assertEqualTo(countMeanders(flow=flow, state=StateMeanders(5, 'semi', boundary=2, lookupMeanders=dict(lookupMeanders))).totalMeanders, 0
		, countMeanders.__name__, 'semi', 5, flow, lookupMeanders=lookupMeanders)

@pytest.mark.parametrize('totalArcCodes, totalRecords', (
	pytest.param(12, 44, id='semi-n32-prune')
	, pytest.param(21, 77, id='semi-n38-prune')
	, pytest.param(177, 636, id='semi-n60-diagonal9')
	, pytest.param(2425, 8672, id='semi-n60-diagonal9-later')
	, pytest.param(228288, 796391, id='meanders-n60')
))
def test_getTotalBuckets(totalArcCodes: int, totalRecords: int) -> None:
	"""The allocation holds every record that one transfer writes, also for a dictionary that starts from one diagonal.

	(AI generated docstring)
	"""
	assert totalRecords <= getTotalBuckets(StateMeanders(60, 'semi'), totalArcCodes)

@pytest.mark.parametrize('boundary, totalArcCodes, expected', (
	pytest.param(1, 4, 3, id='boundary1-all')
	, pytest.param(7, 2950, 4087, id='boundary7-all')
	, pytest.param(7, 5, 20, id='boundary7-small')
	, pytest.param(14, 11543292, 25134208, id='boundary14-semi-n38-prune')
	, pytest.param(40, 65536, 262144, id='boundary40-small')
	, pytest.param(40, 65537, 262148, id='boundary40-large')
	, pytest.param(40, 1000000, 4000000, id='boundary40-larger')
))
def test_getTotalBucketsMaximum(boundary: int, totalArcCodes: int, expected: int) -> None:
	"""A401694 counts the moves from every arch code that the boundary allows, so no allocation is larger.

	Each arch code has at most four moves, so below that limit, every number of arch codes receives four rows for each code.

	(AI generated docstring)
	"""
	assertEqualTo(getTotalBuckets(StateMeanders(60, 'semi', boundary=boundary, lookupMeanders={3: 1}), totalArcCodes), expected
		, getTotalBuckets.__name__, boundary, totalArcCodes)

markParametrizeSequencesWritten: pytest.MarkDecorator = pytest.mark.parametrize('n, kind, oeisID', (
	pytest.param(1, 'meanders', 'A005316', id='1-meanders')
	, pytest.param(3, 'meanders', 'A005316', id='3-meanders')
	, pytest.param(4, 'meanders', 'A005316', id='4-meanders')
	, pytest.param(1, 'meander shapes', 'A077055', id='1-meanderShapes')
	, pytest.param(4, 'meander shapes', 'A077055', id='4-meanderShapes')
	, pytest.param(1, None, 'A000682', id='1-None')
	, pytest.param(4, None, 'A000682', id='4-None')
	, pytest.param(2, 'semi', 'A000682', id='2-semi')
	, pytest.param(4, 'semi', 'A000682', id='4-semi')
	, pytest.param(6, 'semi', 'A000682', id='6-semi')
	, pytest.param(7, 'semi', 'A000682', id='7-semi')
	, pytest.param(2, 'semi-meanders symmetric', 'A000560', id='2-semiMeandersSymmetric')
	, pytest.param(4, 'semi-meanders symmetric', 'A000560', id='4-semiMeandersSymmetric')
	, pytest.param(7, 'semi-meanders symmetric', 'A000560', id='7-semiMeandersSymmetric')
	, pytest.param(1, 'stamps', 'A000136', id='1-stamps')
	, pytest.param(4, 'stamps', 'A000136', id='4-stamps')
	, pytest.param(1, 'stamps blank', 'A001011', id='1-stampsBlank')
	, pytest.param(4, 'stamps blank', 'A001011', id='4-stampsBlank')
))

markParametrizePathAlbumEmpty: pytest.MarkDecorator = pytest.mark.parametrize('pathAlbum', (pytest.param(None, id='pathAlbumEmpty'),), indirect=True)

@markParametrizePathAlbumEmpty
@pytest.mark.parametrize('flow', (None, 'permutations'))
@pytest.mark.parametrize(markParametrizeSequencesWritten.args[0]
	, (pytest.param(0, 'meanders', 'A005316', id='0-meanders'), *markParametrizeSequencesWritten.args[1]), **markParametrizeSequencesWritten.kwargs)
def test_enumerateSequences(pathRootJobDEFAULT: Path, pathAlbum: Path, n: int, kind: LiteralString | None, flow: Literal['permutations'] | None, oeisID: OEISid, expected: int) -> None:
	"""The album has a(n) distinct foldings, and `pathLikeWrite=None` writes no file in the job directory.

	`readAlbum` skips empty records, so the album of zero meanders, which holds one empty folding, is not among the written albums.
	"""
	album: list[Folding] | int = enumerateSequences(n, kind, flow)
	assert isinstance(album, list), messageTestFailure(type(album), list, enumerateSequences.__name__, n, kind, flow)
	assertEqualTo(len(album), expected, enumerateSequences.__name__, n, kind, flow)
	assertEqualTo(len(set(album)), expected, enumerateSequences.__name__, n, kind, flow)
	assertEqualTo(tuple(pathRootJobDEFAULT.iterdir()), (), enumerateSequences.__name__, n, kind, flow)

@markParametrizePathAlbumEmpty
@pytest.mark.parametrize('flow', (None, 'permutations'))
@pytest.mark.parametrize('n, kind, expected', (
	pytest.param(3, 'meanders', albumMeanders3, id='3-meanders')
	, pytest.param(4, 'meanders', albumMeanders4, id='4-meanders')
	, pytest.param(4, 'meander shapes', albumMeanderShapes4, id='4-meanderShapes')
	, pytest.param(4, 'semi', albumSemi4, id='4-semi')
	, pytest.param(6, 'semi', albumSemi6, id='6-semi')
	, pytest.param(7, 'semi', albumSemi7, id='7-semi')
	, pytest.param(4, 'semi-meanders symmetric', albumSemiSymmetric4, id='4-semiMeandersSymmetric')
	, pytest.param(7, 'semi-meanders symmetric', albumSemiSymmetric7, id='7-semiMeandersSymmetric')
	, pytest.param(4, 'stamps', albumStamps4, id='4-stamps')
	, pytest.param(4, 'stamps blank', albumStampsBlank4, id='4-stampsBlank')
))
def test_enumerateSequencesAlbum(pathAlbum: Path, n: int, kind: LiteralString, flow: Literal['permutations'] | None, expected: list[Folding]) -> None:
	"""The album holds the recorded foldings. The docstring promises no order, so the albums are compared as collections."""
	album: list[Folding] | int = enumerateSequences(n, kind, flow)
	assert isinstance(album, list), messageTestFailure(type(album), list, enumerateSequences.__name__, n, kind, flow)
	assertEqualTo(Counter(album), Counter(expected), enumerateSequences.__name__, n, kind, flow)

@markParametrizePathAlbumEmpty
@pytest.mark.parametrize('flow', (None, 'permutations'))
@pytest.mark.parametrize('n, kind, expected', (
	pytest.param(1, None, ('p1x1.permutations',), id='1-None')
	, pytest.param(4, None, ('p1x4.permutations',), id='4-None')
	, pytest.param(2, 'semi', ('p1x2.permutations',), id='2-semi')
	, pytest.param(7, 'semi', ('p1x7.permutations',), id='7-semi')
	, pytest.param(4, 'meanders', (), id='4-meanders')
	, pytest.param(4, 'meander shapes', (), id='4-meanderShapes')
	, pytest.param(4, 'semi-meanders symmetric', (), id='4-semiMeandersSymmetric')
	, pytest.param(4, 'stamps', (), id='4-stamps')
	, pytest.param(4, 'stamps blank', (), id='4-stampsBlank')
))
def test_enumerateSequencesWritePermutations(pathAlbum: Path, n: int, kind: LiteralString | None, flow: Literal['permutations'] | None, expected: tuple[str, ...]) -> None:
	"""Without `pathLikeWrite`, the album directory receives only the semi-meanders, in `p1x{n}.permutations`, which holds the returned album.

	(AI generated docstring)
	"""
	album: list[Folding] | int = enumerateSequences(n, kind, flow)
	assert isinstance(album, list), messageTestFailure(type(album), list, enumerateSequences.__name__, n, kind, flow)
	boxOfPathFilenames: tuple[Path, ...] = tuple(pathAlbum.iterdir())
	assertEqualTo(dict(zip(map(attrgetter('name'), boxOfPathFilenames), map(readAlbum, boxOfPathFilenames), strict=True))
		, dict(zip(expected, repeat(tuple(album)))), enumerateSequences.__name__, n, kind, flow)

@markParametrizePathAlbumEmpty
@pytest.mark.parametrize('flow', (None, 'permutations'))
@pytest.mark.parametrize('n, kind, expected, match', (
	pytest.param(4, None, FileExistsError, r"'p1x4\.permutations'` already exists", id='4-None')
	, pytest.param(5, 'semi', FileExistsError, r"'p1x5\.permutations'` already exists", id='5-semi')
))
def test_enumerateSequencesWritePermutationsError(pathAlbum: Path, n: int, kind: LiteralString | None, flow: Literal['permutations'] | None
	, expected: type[Exception], match: str) -> None:
	"""The second enumeration finds the `p1x{n}.permutations` that the first one wrote.

	(AI generated docstring)
	"""
	enumerateSequences(n, kind, flow)
	with pytest.raises(expected, match=match):
		enumerateSequences(n, kind, flow)

markParametrizeSuffix: pytest.MarkDecorator = pytest.mark.parametrize('suffix', (pytest.param('.album', id='album'), pytest.param('.csv', id='csv')))

markParametrizeSequencesBilateral: pytest.MarkDecorator = pytest.mark.parametrize('n, kind, oeisID', (
	pytest.param(1, 'semi', 'A000682', id='1-semi')
	, pytest.param(2, 'semi', 'A000682', id='2-semi')
	, pytest.param(4, 'semi', 'A000682', id='4-semi')
	, pytest.param(7, 'semi', 'A000682', id='7-semi')
	, pytest.param(2, 'semi-meanders symmetric', 'A000560', id='2-semiMeandersSymmetric')
	, pytest.param(4, 'semi-meanders symmetric', 'A000560', id='4-semiMeandersSymmetric')
	, pytest.param(7, 'semi-meanders symmetric', 'A000560', id='7-semiMeandersSymmetric')
))
"""The bilateral flows count only semi-meanders and symmetric semi-meanders."""

markParametrizeFlowsBilateral: pytest.MarkDecorator = pytest.mark.parametrize('flow, CPUlimit', (
	pytest.param('bilateral', None, id='bilateral')
	, pytest.param('bilateralConcurrent', 1, id='bilateralConcurrent-1')
	, pytest.param('bilateralConcurrent', 2, id='bilateralConcurrent-2')
))

@markParametrizePathAlbumEmpty
@markParametrizeFlowsBilateral
@markParametrizeSequencesBilateral
def test_enumerateSequencesBilateral(pathAlbum: Path, n: int, kind: LiteralString, flow: Literal['bilateral', 'bilateralConcurrent'], CPUlimit: ConcurrencyLimit, oeisID: OEISid, expected: int) -> None:
	"""The album directory stays empty.

	(AI generated docstring)
	"""
	assertEqualTo(enumerateSequences(n, kind, flow, CPUlimit=CPUlimit), expected, enumerateSequences.__name__, n, kind, flow, CPUlimit=CPUlimit)
	assertEqualTo(tuple(pathAlbum.iterdir()), (), enumerateSequences.__name__, n, kind, flow, CPUlimit=CPUlimit)

@markParametrizePathAlbumEmpty
@markParametrizeSuffix
@markParametrizePathLikeWrite
@pytest.mark.parametrize('flow', (None, 'permutations'))
@markParametrizeSequencesWritten
def test_enumerateSequencesWriteAlbum(pathRootJobDEFAULT: Path, pathAlbum: Path, n: int, kind: LiteralString | None, flow: Literal['permutations'] | None, pathLikeWrite: Path, suffix: str, oeisID: OEISid) -> None:
	"""The only file in the job directory holds the returned album, and the album directory stays empty."""
	album: list[Folding] | int = enumerateSequences(n, kind, flow, pathLikeWrite, suffix=suffix)
	assert isinstance(album, list), messageTestFailure(type(album), list, enumerateSequences.__name__, n, kind, flow)
	assertEqualTo(tuple(map(readAlbum, filter(Path.is_file, pathRootJobDEFAULT.rglob('*')))), (tuple(album),), enumerateSequences.__name__
		, n, kind, flow, pathLikeWrite, suffix=suffix)
	assertEqualTo(tuple(pathAlbum.iterdir()), (), enumerateSequences.__name__, n, kind, flow, pathLikeWrite, suffix=suffix)

@markParametrizePathAlbumEmpty
@markParametrizeSuffix
@markParametrizePathLikeWrite
@markParametrizeFlowsBilateral
@markParametrizeSequencesBilateral
def test_enumerateSequencesWriteCount(pathRootJobDEFAULT: Path, pathAlbum: Path, n: int, kind: LiteralString, flow: Literal['bilateral', 'bilateralConcurrent'], pathLikeWrite: Path, CPUlimit: ConcurrencyLimit, suffix: str
	, oeisID: OEISid, expected: int) -> None:
	"""The only file in the job directory holds the count as decimal text, whatever its suffix, and the album directory stays empty."""
	enumerateSequences(n, kind, flow, pathLikeWrite, CPUlimit=CPUlimit, suffix=suffix)
	assertEqualTo(tuple(map(readText, filter(Path.is_file, pathRootJobDEFAULT.rglob('*')))), (str(expected),), enumerateSequences.__name__
		, n, kind, flow, pathLikeWrite, CPUlimit=CPUlimit, suffix=suffix)
	assertEqualTo(tuple(pathAlbum.iterdir()), (), enumerateSequences.__name__, n, kind, flow, pathLikeWrite, CPUlimit=CPUlimit, suffix=suffix)

@pytest.mark.parametrize('n, kind, flow, pathFilename, CPUlimit, expected, match', (
	pytest.param(6, 'unknown', 'permutations', None, None, KeyError, "'UNKNOWN'", id='kindUnknown-permutations')
	, pytest.param(4, '', 'permutations', None, None, KeyError, "^''$", id='kindEmpty-permutations')
	, pytest.param(0, 'meander shapes', 'permutations', None, None, ArithmeticError, 'not defined for values below `offset = 1`', id='0-meanderShapes')
	, pytest.param(1, 'semi-meanders symmetric', 'permutations', None, None, ArithmeticError, 'not defined for values below `offset = 2`', id='1-semiMeandersSymmetric')
	, pytest.param(4, 'semi', 'permutations', contentsAlbumSemi4, None, FileExistsError, 'exists', id='albumExists-permutations')
	, pytest.param(4, 'semi', 'bilateral', contentsAlbumSemi4, None, FileExistsError, 'exists', id='albumExists-bilateral')
	, pytest.param(4, 'semi', 'bilateralConcurrent', contentsAlbumSemi4, 2, FileExistsError, 'exists', id='albumExists-bilateralConcurrent')
	, pytest.param(4, 'stamps', 'bilateral', None, None, KeyError, "'stamps'", id='stamps-bilateral')
	, pytest.param(4, 'stamps blank', 'bilateral', None, None, KeyError, "'stamps blank'", id='stampsBlank-bilateral')
	, pytest.param(4, 'meanders', 'bilateral', None, None, KeyError, "'meanders'", id='meanders-bilateral')
	, pytest.param(4, 'meander shapes', 'bilateral', None, None, KeyError, "'meander shapes'", id='meanderShapes-bilateral')
	, pytest.param(4, 'stamps', 'bilateralConcurrent', None, 2, KeyError, "'stamps'", id='stamps-bilateralConcurrent')
	, pytest.param(4, 'stamps blank', 'bilateralConcurrent', None, 2, KeyError, "'stamps blank'", id='stampsBlank-bilateralConcurrent')
	, pytest.param(4, 'meanders', 'bilateralConcurrent', None, 2, KeyError, "'meanders'", id='meanders-bilateralConcurrent')
	, pytest.param(4, 'meander shapes', 'bilateralConcurrent', None, 2, KeyError, "'meander shapes'", id='meanderShapes-bilateralConcurrent')
), indirect=['pathFilename'])
def test_enumerateSequencesError(n: int, kind: LiteralString, flow: Literal['permutations', 'bilateral', 'bilateralConcurrent'], pathFilename: Path, CPUlimit: ConcurrencyLimit, expected: type[Exception], match: str) -> None:
	with pytest.raises(expected, match=match):
		enumerateSequences(n, kind, flow, pathFilename, CPUlimit=CPUlimit)
