"""Locate, read, and write the files of sequences in the directory layout of oeis/oeisdata.

(AI generated docstring)

Three directory trees have the same layout: the local clone of oeis/oeisdata, the snapshot in the package, and each directory of
computed terms. For A000682, the entry is `seq/A000/A000682.seq` and the b-file is `files/A000/b000682.txt`.

A published term comes from the clone or the snapshot. A computed term is a term that the package computed, and a directory of
computed terms has only b-files.
"""
from __future__ import annotations

from functools import partial
from humpyToolz import first, juxt, merge_with
from itertools import chain, filterfalse, repeat
from mapFolding.kitFilesystem import filterPathAbsent, makePathFilename, readText, writeText
from mapFolding.oeis import format_bFile
from mapFolding.oeis._beDRY import makeValuesKnown, parse_bFile
from oeis_tools import oeis_bfile
from pathlib import PurePath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator, Mapping
	from mapFolding.oeis import OEISid
	from pathlib import Path

def makePathFilename_bFile[形PurePath: PurePath](oeisID: OEISid, path_oeisdata: 形PurePath) -> 形PurePath:
	"""I use this function to locate the b-file of `oeisID` in a directory with the layout of oeisdata.

	(AI generated docstring)
	"""
	return makePathFilename(path_oeisdata / 'files' / oeisID[0:4], oeis_bfile(oeisID))

def makePathFilenameEntry[形PurePath: PurePath](oeisID: OEISid, path_oeisdata: 形PurePath) -> 形PurePath:
	"""I use this function to locate the entry of `oeisID`, a `.seq` file, in a directory with the layout of oeisdata.

	(AI generated docstring)
	"""
	return makePathFilename(path_oeisdata / 'seq' / oeisID[0:4], oeisID, suffix='.seq')

def makeBoxOfPathFilename[形PurePath: PurePath](boxOfOEISid: Iterable[OEISid], path_oeisdata: 形PurePath) -> Iterator[形PurePath]:
	"""I use this function to locate both files of each sequence: the entry, and then the b-file.

	(AI generated docstring)

	The files do not have to exist: many sequences have no uploaded b-file. With an empty `path_oeisdata`, the paths are relative, and
	they are correct for each directory with this layout.
	"""
	#=SIN= Type-checker suppression: ty joins the type variables of the functions in `juxt` with a union, https://github.com/astral-sh/ty/issues/2799.
	# ty: ignore[invalid-explicit-return]
	return chain.from_iterable(map(juxt(makePathFilenameEntry, makePathFilename_bFile), boxOfOEISid, repeat(path_oeisdata), strict=False))

def filterEntryAbsent(boxOfOEISid: Iterable[OEISid], path_oeisdata: Path) -> tuple[OEISid, ...]:
	"""I use this function to find the sequences in `boxOfOEISid` that have no entry in `path_oeisdata`.

	(AI generated docstring)
	"""
	return filterPathAbsent(boxOfOEISid, partial(makePathFilenameEntry, path_oeisdata=path_oeisdata))

def readValuesPublished(oeisID: OEISid, path_oeisdata: Path) -> dict[int, int]:
	"""I use this function to read the terms that OEIS has: from the b-file, or from the entry if there is no b-file.

	(AI generated docstring)
	"""
	return readTerms(oeisID, path_oeisdata) or makeValuesKnown(readText(makePathFilenameEntry(oeisID, path_oeisdata)))

def readValuesComputed(oeisID: OEISid, boxOfPathsTerms: Iterable[Path]) -> dict[int, int]:
	"""I use this function to combine the computed terms of `oeisID` from several directories.

	(AI generated docstring)

	If two directories have a value for one index, the first directory in `boxOfPathsTerms` has precedence.
	"""
	return merge_with(first, *map(partial(readTerms, oeisID), boxOfPathsTerms))

def readTerms(oeisID: OEISid, pathTerms: Path) -> dict[int, int]:
	"""I use this function to read the b-file of `oeisID` in `pathTerms`. A missing b-file has no terms.

	(AI generated docstring)
	"""
	return parse_bFile(readText(makePathFilename_bFile(oeisID, pathTerms), default=''))

def removeTermsPublished(oeisID: OEISid, path_oeisdata: Path, pathTerms: Path) -> Path:
	"""I use this function to remove from the computed terms each term that OEIS published.

	(AI generated docstring)

	The function removes a record only if the published record is the same text. If a computed value and the published value are
	different, the computed record stays in the file. The function removes the file if nothing remains in it.

	Returns
	-------
	pathFilename : Path
		Path of the b-file of computed terms, which possibly does not exist.
	"""
	pathFilename: Path = makePathFilename_bFile(oeisID, pathTerms)
	boxOfRecordsPublished: set[str] = set(format_bFile(readValuesPublished(oeisID, path_oeisdata)).splitlines(keepends=True))
	contents: str = readText(pathFilename, default='')
	contentsUnpublished: str = ''.join(filterfalse(boxOfRecordsPublished.__contains__, contents.splitlines(keepends=True)))
	if not contentsUnpublished:
		pathFilename.unlink(missing_ok=True)
	elif contentsUnpublished != contents:
		writeText(contentsUnpublished, pathFilename)
	return pathFilename

def updateTerms(oeisID: OEISid, sequence: Mapping[int, int], pathTerms: Path) -> Path:
	"""I use this function to add terms to the b-file of computed terms.

	(AI generated docstring)

	A term that is already in the file keeps its value. The function writes the file only if `sequence` has a new index. It keeps the
	comment lines, puts them first, and writes the records in the order of the index.

	Returns
	-------
	pathFilename : Path
		Path of the b-file of computed terms.
	"""
	pathFilename: Path = makePathFilename_bFile(oeisID, pathTerms)
	contents: str = readText(pathFilename, default='')
	terms: dict[int, int] = parse_bFile(contents)
	if sequence.keys() - terms.keys():
		comments: str = ''.join(map('{}\n'.format, filter(lambda record: record.lstrip().startswith('#'), contents.splitlines())))
		writeText(comments + format_bFile({**sequence, **terms}), pathFilename)
	return pathFilename
