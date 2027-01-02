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
		# `datasets` reads the files of the first map in `README.md` to determine their format, so (1, 1) is necessary.
		(1, 1), (2,), (1, 2), (1, 5), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (3, 3), (3, 4), (2, 2, 2), (2, 2, 2, 2))) -> Path:
	"""Download the dataset splits of the maps used by the tests.

	(AI generated docstring)

	You can update the foldings that the tests read directly from `settingsPackage.repositoryDataRoot`
	into `settingsPackage.pathTestsDataSamples`. Existing samples of the same maps are replaced.
	The dataset's `README.md` is downloaded too, because `datasets.load_dataset` finds the maps in
	it. The card also names maps that are not downloaded; `load_dataset` ignores those until you
	ask for one. No separate local dataset clone is needed.

	Parameters
	----------
	boxOfMapShape : Iterable[tuple[int, ...]]
		Map shapes to download. The default is every map that the tests read. Nothing reports a
		map that the dataset lacks.

	Returns
	-------
	pathTestsDataSamples : Path
		The directory that received the files.
	"""
	return Path(snapshot_download(settingsPackage.repositoryDataRoot, repo_type='dataset', local_dir=settingsPackage.pathTestsDataSamples
		, allow_patterns=['README.md', *map(compose('{}/*'.format, makeIdentifierMap), boxOfMapShape)]))
