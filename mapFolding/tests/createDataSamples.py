from __future__ import annotations

from huggingface_hub import snapshot_download
from humpyToolz import compose
from mapFolding.beDRY import makeIdentifierMap
from mapFolding.theSSOT import settingsPackage
from pathlib import Path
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
	return Path(snapshot_download(settingsPackage.repositoryDataRoot, repo_type='dataset', local_dir=settingsPackage.pathTestsDataSamples
		, allow_patterns=['README.md', *map(compose('{}/*'.format, makeIdentifierMap), boxOfMapShape)]))
