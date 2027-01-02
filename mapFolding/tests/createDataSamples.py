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
	"""Download every split of each `mapShape` from `settingsPackage.repositoryDataRoot` to `settingsPackage.pathTestsDataSamples`.

	(AI generated docstring)

	You can use this function to update the foldings that the tests read. Existing samples of the same maps are replaced. The `README.md`
	of the dataset is necessary because `datasets.load_dataset` finds the maps in it. It also names the maps that you do not download,
	and `load_dataset` ignores them until you ask for one.

	Parameters
	----------
	boxOfMapShape : Iterable[tuple[int, ...]]
		Map shapes to download. The default is every map that the tests read. Nothing reports a map that the dataset lacks.

	Returns
	-------
	pathTestsDataSamples : Path
		The directory that received the files.
	"""
	return Path(snapshot_download(settingsPackage.repositoryDataRoot, repo_type='dataset', local_dir=settingsPackage.pathTestsDataSamples
		, allow_patterns=['README.md', *map(compose('{}/*'.format, makeIdentifierMap), boxOfMapShape)]))
