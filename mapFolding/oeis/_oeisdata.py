from __future__ import annotations

from functools import partial
from itertools import filterfalse
from mapFolding.kitFilesystem import copyTexts, removeDirectoriesEmpty
from mapFolding.oeis import settingsOEIS
from mapFolding.oeis._kitFilesystem import filterEntryAbsent, makeBoxOfPathFilename, removeTermsPublished
from more_itertools import consume
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Sequence
	from mapFolding.oeis import OEISid

def checkout_oeisdata(boxOfOEISid: Sequence[OEISid] | None = None, pathRepository_oeisdata: Path | None = None, path_oeisdata: Path | None = None) -> Path:
	#ruff: ignore[import-outside-top-level] #=SIN= Import inside a function: `mapFolding.kitGit` needs `dulwich`, which is optional.
	from mapFolding.kitGit import checkoutPaths, 工repo

	if boxOfOEISid is None:
		boxOfOEISid = settingsOEIS.boxOfIDs
	pathRepository_oeisdata = pathRepository_oeisdata or settingsOEIS.pathRepository_oeisdata
	path_oeisdata = path_oeisdata or settingsOEIS.path_oeisdata
	with 工repo(pathRepository_oeisdata, settingsOEIS.urlRepository) as repo:
		checkoutPaths(makeBoxOfPathFilename(boxOfOEISid, PurePosixPath()), repo)
	return copyTexts(makeBoxOfPathFilename(boxOfOEISid, PurePosixPath()), pathRepository_oeisdata, path_oeisdata)

def update_oeisdata(boxOfOEISid: Sequence[OEISid] | None = None, pathRepository_oeisdata: Path | None = None, path_oeisdata: Path | None = None
		, pathTerms: Path | None = None) -> Path:
	#ruff: ignore[import-outside-top-level] #=SIN= Import inside a function: `mapFolding.kitGit` needs `dulwich`, which is optional.
	from mapFolding.kitGit import updateRepo, 工repo

	pathTerms = pathTerms or settingsOEIS.pathTerms
	if boxOfOEISid is None:
		boxOfOEISid = settingsOEIS.boxOfIDs
	with 工repo(pathRepository_oeisdata or settingsOEIS.pathRepository_oeisdata, settingsOEIS.urlRepository) as repo:
		updateRepo(repo)
	path_oeisdata = checkout_oeisdata(boxOfOEISid, pathRepository_oeisdata, path_oeisdata)
	consume(map(partial(removeTermsPublished, path_oeisdata=path_oeisdata, pathTerms=pathTerms)
		, filterfalse(filterEntryAbsent(boxOfOEISid, path_oeisdata).__contains__, boxOfOEISid)))
	removeDirectoriesEmpty(pathTerms)
	return path_oeisdata

if __name__ == "__main__":
	update_oeisdata()
