"""Albums of 2^n-dimensional maps extended from the album of the map with one fewer dimension."""
from __future__ import annotations

from mapFolding.algorithms import insertion2上nDimensional
from mapFolding.kitFilesystem import readAlbum
from mapFolding.tests import assertEqualTo
from typing import TYPE_CHECKING
import pytest

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit
	from mapFolding.theTypes import Folding
	from pathlib import Path

@pytest.mark.parametrize('CPUlimit', (1, 2))
@pytest.mark.parametrize('mapShape, pathAlbum, albumKnown', (
	pytest.param((2, 2, 2), (2, 2), (2, 2, 2), id='p2x2x2-p2x2'),
	pytest.param((2, 2, 2, 2), (2, 2, 2), (2, 2, 2, 2), id='p2x2x2x2-p2x2x2'),
), indirect=['pathAlbum', 'albumKnown'])
def test_insertion2上nDimensional(pathAlbum: Path, albumKnown: tuple[Folding, ...], mapShape: tuple[int, ...], CPUlimit: ConcurrencyLimit) -> None:
	"""The only new file in the album directory is the returned album, which holds the foldings of the sample album in ascending order."""
	boxOfPathFilenames: set[Path] = set(pathAlbum.iterdir())
	pathFilenameAlbum: Path = insertion2上nDimensional.doTheNeedful(mapShape, CPUlimit)
	assertEqualTo((set(pathAlbum.iterdir()).difference(boxOfPathFilenames), readAlbum(pathFilenameAlbum)), ({pathFilenameAlbum}, albumKnown)
		, insertion2上nDimensional.doTheNeedful.__name__, mapShape, CPUlimit)

@pytest.mark.parametrize('mapShape, pathAlbum, albumKnown, expected, match', (
	pytest.param((2, 2, 2), (2, 2, 2), (2, 2, 2), FileExistsError, r"'p2x2x2\.album'` already exists", id='albumExists'),
), indirect=['pathAlbum', 'albumKnown'])
def test_insertion2上nDimensionalError(pathAlbum: Path, albumKnown: tuple[Folding, ...], mapShape: tuple[int, ...], expected: type[Exception]
	, match: str) -> None:
	"""The call raises before computing, and the album directory still holds exactly the sample album that `pathAlbum` copied into it."""
	with pytest.raises(expected, match=match):
		insertion2上nDimensional.doTheNeedful(mapShape)
	assertEqualTo(tuple(map(readAlbum, pathAlbum.iterdir())), (albumKnown,), insertion2上nDimensional.doTheNeedful.__name__, mapShape)
