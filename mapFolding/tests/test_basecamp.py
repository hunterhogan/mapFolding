"""Count and enumerate foldings and meanders with each algorithm.

Each `flow` that selects an algorithm is a dimension, so a `flow` added to a parametrization meets every map there.
"""
from __future__ import annotations

from collections import Counter
from functools import partial
from importlib.util import find_spec
from itertools import chain, product as CartesianProduct, repeat
from mapFolding.basecamp import countFolds, countFoldsSymmetric, countMeanders, eliminateFolds, enumerateSequences
from mapFolding.dataBaskets import StateElimination
from mapFolding.kitFilesystem import readAlbum, readText
from mapFolding.oeis import makeMapShape
from mapFolding.pinIt import (
	pin3beans2, pinLeaf首零Plus零, pinLeavesDimension0, pinLeavesDimensions0零一, pinLeavesDimension一, pinLeavesDimension二, pinLeavesDimension零,
	pinLeavesDimension首二, pinPilesAtEnds, pinPile零Ante首零, pin首beans)
from mapFolding.tests import assertEqualTo, messageTestFailure
from mapFolding.tests.dataSamples.albums import (
	albumMeanders3, albumMeanders4, albumMeanderShapes4, albumSemi4, albumSemi6, albumSemi7, albumSemiSymmetric4, albumSemiSymmetric7,
	albumStamps4, albumStampsBlank4, contentsAlbumSemi4)
from operator import attrgetter
from pathlib import Path
from typing import Literal, LiteralString, TYPE_CHECKING
import pytest

if TYPE_CHECKING:
	from collections.abc import Callable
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

@pytest.mark.parametrize('CPUlimit, computationDivisions, expected, match', (
	pytest.param(None, {'wrong': 'value'}, ValueError, 'the type dict is not supported', id='computationDivisionsMapping')
	, pytest.param({'invalid': True}, 'cpu', TypeError, "not supported between instances of 'int' and 'dict'", id='CPUlimitMapping')
	, pytest.param(['weird'], 'cpu', TypeError, "not supported between instances of 'int' and 'list'", id='CPUlimitList')
))
@pytest.mark.parametrize('mapShape', (pytest.param((1, 3), id='p1x3'), pytest.param((2, 3), id='p2x3')))
def test_countFoldsError(mapShape: tuple[int, ...], CPUlimit: ConcurrencyLimit, computationDivisions: int | str | None, expected: type[Exception], match: str) -> None:
	with pytest.raises(expected, match=match):
		countFolds(mapShape, CPUlimit=CPUlimit, computationDivisions=computationDivisions)

@pytest.mark.filterwarnings('ignore::numba.core.errors.NumbaPendingDeprecationWarning')
@pytest.mark.parametrize('oeisID, n, flow', tuple(chain(
	CartesianProduct(('A007822',), (2, 7), ('numba', 'theorem2Numba', 'algorithmNumba'))
	, CartesianProduct(('A007822',), (2, 5), ('algorithm', 'theorem2', 'theorem2Trimmed'))
	, CartesianProduct(('A007822',), (1, 2, 5, 17), ('matrixAxisStrip', 'matrixAxisStripOrbit'))
	, CartesianProduct(('A007822',), (1, 2, 5, 17), ('matrixAxisPileDeadEnd', 'matrixAxisPileDeadEndOrbit'))
)))
def test_countFoldsSymmetric(oeisID: OEISid, n: int, flow: LiteralString, expected: int) -> None:
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
	assertEqualTo(countFoldsSymmetric(mapShape, flow), expected, countFoldsSymmetric.__name__, mapShape, flow)

@pytest.mark.parametrize('flow, n, kind, oeisID', tuple(chain(
	CartesianProduct(('matrixMeanders', 'matrixPandas', 'matrixNumPy', 'matrixPolars'), (1, 2, 3, 11, 20, 32), ('semi',), ('A000682',))
	, CartesianProduct(('matrixMeanders', 'matrixPandas', 'matrixNumPy', 'matrixPolars'), (1, 2, 3, 11, 20, 32), ('meanders',), ('A005316',))
	, CartesianProduct(('prune', 'pruneNumPy'), (1, 2, 3, 22, 23, 30), ('semi',), ('A000682',))
	, CartesianProduct(('prunePandas',), (1, 2, 3, 22, 23), ('semi',), ('A000682',))
	, (pytest.param('prunePandas', 30, 'semi', 'A000682', marks=pytest.mark.xfail(strict=True, raises=UserWarning
		, reason='getTotalBuckets underestimates the dataframeAnalyzed allocation; repair pending.')),)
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

markOrtoolsMissing: pytest.MarkDecorator = pytest.mark.skipif(find_spec('ortools') is None, reason='constraintPropagation requires ortools.')

@pytest.mark.parametrize('oeisID, n, flow, CPUlimit', (
	pytest.param('A001417', 4, 'crease', 0.99, id='A001417-4-crease')
	, pytest.param('A000136', 3, 'elimination', 0.99, id='A000136-3-elimination')
	, pytest.param('A001415', 3, 'elimination', 0.99, id='A001415-3-elimination')
	, pytest.param('A001416', 2, 'elimination', 0.99, id='A001416-2-elimination')
	, pytest.param('A001417', 3, 'elimination', 0.99, id='A001417-3-elimination')
	, pytest.param('A001418', 2, 'elimination', 0.99, id='A001418-2-elimination')
	, pytest.param('A195646', 1, 'elimination', 0.99, id='A195646-1-elimination')
	, pytest.param('A000136', 1, 'constraintPropagation', 1, marks=markOrtoolsMissing, id='A000136-1-constraintPropagation')
	, pytest.param('A000136', 2, 'constraintPropagation', 1, marks=markOrtoolsMissing, id='A000136-2-constraintPropagation')
	, pytest.param('A000136', 5, 'constraintPropagation', 0.99, marks=markOrtoolsMissing, id='A000136-5-constraintPropagation')
	, pytest.param('A001415', 0, 'constraintPropagation', 1, marks=markOrtoolsMissing, id='A001415-0-constraintPropagation')
	, pytest.param('A001415', 1, 'constraintPropagation', 1, marks=markOrtoolsMissing, id='A001415-1-constraintPropagation')
	, pytest.param('A001415', 5, 'constraintPropagation', 0.99, marks=markOrtoolsMissing, id='A001415-5-constraintPropagation')
	, pytest.param('A001416', 0, 'constraintPropagation', 1, marks=markOrtoolsMissing, id='A001416-0-constraintPropagation')
	, pytest.param('A001416', 1, 'constraintPropagation', 1, marks=markOrtoolsMissing, id='A001416-1-constraintPropagation')
	, pytest.param('A001416', 4, 'constraintPropagation', 0.99, marks=markOrtoolsMissing, id='A001416-4-constraintPropagation')
	, pytest.param('A001417', 1, 'constraintPropagation', 1, marks=markOrtoolsMissing, id='A001417-1-constraintPropagation')
	, pytest.param('A001417', 4, 'constraintPropagation', 0.99, marks=markOrtoolsMissing, id='A001417-4-constraintPropagation')
	, pytest.param('A001418', 1, 'constraintPropagation', 1, marks=markOrtoolsMissing, id='A001418-1-constraintPropagation')
	, pytest.param('A001418', 2, 'constraintPropagation', 1, marks=markOrtoolsMissing, id='A001418-2-constraintPropagation')
	, pytest.param('A001418', 3, 'constraintPropagation', 0.99, marks=markOrtoolsMissing, id='A001418-3-constraintPropagation')
	, pytest.param('A195646', 1, 'constraintPropagation', 1, marks=markOrtoolsMissing, id='A195646-1-constraintPropagation')
	, pytest.param('A195646', 2, 'constraintPropagation', 0.99, marks=markOrtoolsMissing, id='A195646-2-constraintPropagation')
))
def test_eliminateFolds(oeisID: OEISid, n: int, CPUlimit: ConcurrencyLimit, flow: LiteralString, expected: int) -> None:
	mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
	assertEqualTo(eliminateFolds(mapShape, CPUlimit=CPUlimit, flow=flow), expected, eliminateFolds.__name__, mapShape, CPUlimit=CPUlimit, flow=flow)

@markParametrizePathLikeWrite
@markParametrizeFoldsWritten
def test_eliminateFoldsWrite(pathRootJobDEFAULT: Path, oeisID: OEISid, n: int, pathLikeWrite: Path, expected: int) -> None:
	"""The only file in the job directory holds the count as decimal text."""
	eliminateFolds(makeMapShape(oeisID, n), None, pathLikeWrite, CPUlimit=1, flow='elimination')
	assertEqualTo(tuple(map(readText, filter(Path.is_file, pathRootJobDEFAULT.rglob('*')))), (str(expected),), eliminateFolds.__name__
		, makeMapShape(oeisID, n), None, pathLikeWrite, CPUlimit=1, flow='elimination')

@pytest.mark.parametrize('oeisID, n, flow, CPUlimit, expected, match', (
	pytest.param('A001415', 3, 'crease', 0.99, NotImplementedError, 'restricted to `mapShape`', id='A001415-3-crease')
	, pytest.param('A001417', 3, 'crease', 0.99, NotImplementedError, 'restricted to `mapShape`', id='A001417-3-crease')
	, pytest.param('A001417', 0, 'constraintPropagation', 1, ValueError, 'unable to select a `mapShape`', marks=markOrtoolsMissing, id='A001417-0-constraintPropagation')
	, pytest.param('A195646', 0, 'constraintPropagation', 1, ValueError, 'unable to select a `mapShape`', marks=markOrtoolsMissing, id='A195646-0-constraintPropagation')
))
def test_eliminateFoldsError(oeisID: OEISid, n: int, CPUlimit: ConcurrencyLimit, flow: LiteralString, expected: type[Exception], match: str) -> None:
	"""`'crease'` requires `(2,) * n` for n >= 4."""
	with pytest.raises(expected, match=match):
		eliminateFolds(makeMapShape(oeisID, n), CPUlimit=CPUlimit, flow=flow)

@pytest.mark.parametrize('oeisID, n', (('A001417', 4),))
@pytest.mark.parametrize('pin', (
	pytest.param(pinPilesAtEnds, id='pinPilesAtEnds')
	, pytest.param(partial(pinPilesAtEnds, pileDepth=2), id='pinPilesAtEndsPileDepth2')
	, pytest.param(partial(pinPilesAtEnds, pileDepth=3), id='pinPilesAtEndsPileDepth3')
	, pytest.param(pinPile零Ante首零, id='pinPile零Ante首零')
	, pytest.param(pinLeavesDimension0, id='pinLeavesDimension0')
	, pytest.param(pinLeaf首零Plus零, id='pinLeaf首零Plus零')
	, pytest.param(pinLeavesDimension零, id='pinLeavesDimension零')
	, pytest.param(pinLeavesDimension一, id='pinLeavesDimension一')
	, pytest.param(pinLeavesDimensions0零一, id='pinLeavesDimensions0零一')
	, pytest.param(pinLeavesDimension二, id='pinLeavesDimension二')
	, pytest.param(pinLeavesDimension首二, id='pinLeavesDimension首二')
	, pytest.param(pin3beans2, id='pin3beans2')
	, pytest.param(pin首beans, id='pin首beans')
))
def test_eliminateFoldsPinned(pin: Callable[..., StateElimination], oeisID: OEISid, n: int, expected: int) -> None:
	"""Eliminating the foldings of a pinned state counts every folding of the map."""
	state: StateElimination = pin(StateElimination(makeMapShape(oeisID, n)), CPUlimit=0.99)
	assertEqualTo(eliminateFolds(state.mapShape, state, CPUlimit=0.99, flow='crease'), expected, eliminateFolds.__name__, 'pin', state.mapShape)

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
