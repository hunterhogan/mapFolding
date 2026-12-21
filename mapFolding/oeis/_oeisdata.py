from __future__ import annotations

from functools import partial
from itertools import filterfalse
from mapFolding.kitFilesystem import copyTexts, removeDirectoriesEmpty
from mapFolding.oeis import settingsOEIS
from mapFolding.oeis._kitFilesystem import filterEntryAbsent, makeBoxOfPathFilename, removeTermsPublished
from more_itertools import consume
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
#=SIN= `subprocess`: only the `git` command line fetches the file contents that a partial clone lacks; `dulwich` raises `BlobNotFoundError`.
# ruff: ignore[suspicious-subprocess-import]
import subprocess

if TYPE_CHECKING:
	from collections.abc import Sequence
	from mapFolding.oeis import OEISid

def addSparseCheckout(boxOfOEISid: Sequence[OEISid], pathRepository_oeisdata: Path) -> Path:
	boxOfOEISidAbsent: tuple[OEISid, ...] = filterEntryAbsent(boxOfOEISid, pathRepository_oeisdata)
	if boxOfOEISidAbsent:
		git: tuple[str, ...] = ('git', '-C', str(pathRepository_oeisdata), 'sparse-checkout')
		boxOfPatterns: tuple[str, ...] = tuple(filterfalse(
			subprocess.run((*git, 'list'), check=False, encoding='utf-8', stdout=subprocess.PIPE).stdout.splitlines().__contains__
			, map(str, makeBoxOfPathFilename(boxOfOEISidAbsent, PurePosixPath('/')))))
		if boxOfPatterns:
			subprocess.run((*git, 'add', *boxOfPatterns), check=False)
	return pathRepository_oeisdata

def copy_oeisdata(boxOfOEISid: Sequence[OEISid] | None = None, pathRepository_oeisdata: Path | None = None, path_oeisdata: Path | None = None) -> Path:
	if boxOfOEISid is None:
		boxOfOEISid = settingsOEIS.boxOfIDs
	return copyTexts(makeBoxOfPathFilename(boxOfOEISid, PurePosixPath())
		, addSparseCheckout(boxOfOEISid, pathRepository_oeisdata or settingsOEIS.pathRepository_oeisdata), path_oeisdata or settingsOEIS.path_oeisdata)

def update_oeisdata(boxOfOEISid: Sequence[OEISid] | None = None, pathRepository_oeisdata: Path | None = None, path_oeisdata: Path | None = None
		, pathTerms: Path | None = None) -> Path:
	#ruff: ignore[import-outside-top-level] #=SIN= Import inside a function: `dulwich` is optional.
	from dulwich import porcelain

	pathTerms = pathTerms or settingsOEIS.pathTerms
	if boxOfOEISid is None:
		boxOfOEISid = settingsOEIS.boxOfIDs
	porcelain.pull(pathRepository_oeisdata or settingsOEIS.pathRepository_oeisdata)
	path_oeisdata = copy_oeisdata(boxOfOEISid, pathRepository_oeisdata, path_oeisdata)
	consume(map(partial(removeTermsPublished, path_oeisdata=path_oeisdata, pathTerms=pathTerms)
		, filterfalse(filterEntryAbsent(boxOfOEISid, path_oeisdata).__contains__, boxOfOEISid)))
	removeDirectoriesEmpty(pathTerms)
	return path_oeisdata

if __name__ == "__main__":
	update_oeisdata()
