from __future__ import annotations

from functools import partial
from mapFolding.kitFilesystem import copyTexts, makePathFilenameFolds
from mapFolding.kitHuggingFace import downloadPathAbsent
from mapFolding.theSSOT import settingsPackage
from more_itertools import consume
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Iterable

def copyAlbums(boxOfMapShape: Iterable[tuple[int, ...]] = (
		(2,), (1, 2), (1, 5), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (3, 3), (3, 4), (2, 2, 2), (2, 2, 2, 2))) -> Path:
	"""Copy the album of each `mapShape` from `settingsPackage.Z0Z_pathHuggingFace` to `settingsPackage.pathTestsDataSamples`.

	(AI generated docstring)

	You can use this function to update the albums that the tests read. An album that is absent from
	`settingsPackage.Z0Z_pathHuggingFace` is first downloaded from `settingsPackage.repositoryDataRoot`. Existing
	sample albums are replaced.

	Parameters
	----------
	boxOfMapShape : Iterable[tuple[int, ...]]
		Map shapes of the albums to copy. The default is every album that the tests read.

	Returns
	-------
	pathTestsDataSamples : Path
		The directory that received the albums.
	"""
	boxOfRelativePath: tuple[PurePosixPath, ...] = tuple(map(partial(makePathFilenameFolds, path=PurePosixPath(), suffix='.album'), boxOfMapShape))
	consume(map(partial(downloadPathAbsent, pathRepository=settingsPackage.Z0Z_pathHuggingFace, repo_id=settingsPackage.repositoryDataRoot), boxOfRelativePath))
	return copyTexts(boxOfRelativePath, settingsPackage.Z0Z_pathHuggingFace, settingsPackage.pathTestsDataSamples)
