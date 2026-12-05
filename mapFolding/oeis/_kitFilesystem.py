from __future__ import annotations

from functools import partial
from humpy_cytoolz import compose_left, first, juxt, merge_with
from itertools import chain, filterfalse, repeat
from mapFolding.kitFilesystem import filterPathAbsent, makePathFilename, readText, writeText
from mapFolding.oeis import format_bFile
from mapFolding.oeis._beDRY import makeValuesKnown, parse_bFile, parseEntry
from oeis_tools import oeis_bfile
from pathlib import PurePath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator
	from mapFolding.oeis import OEISid
	from pathlib import Path

def makePathFilename_bFile[形PurePath: PurePath](oeisID: OEISid, path_oeisdata: 形PurePath) -> 形PurePath:
	return makePathFilename(path_oeisdata / 'files' / oeisID[0:4], oeis_bfile(oeisID))

def makePathFilenameEntry[形PurePath: PurePath](oeisID: OEISid, path_oeisdata: 形PurePath) -> 形PurePath:
	return makePathFilename(path_oeisdata / 'seq' / oeisID[0:4], oeisID, suffix='.seq')

def makeBoxOfPathFilename[形PurePath: PurePath](boxOfOEISid: Iterable[OEISid], path_oeisdata: 形PurePath) -> Iterator[形PurePath]:
	#=SIN= Type-checker suppression: ty joins the type variables of the functions in `juxt` with a union, https://github.com/astral-sh/ty/issues/2799.
	# ty: ignore[invalid-explicit-return]
	return chain.from_iterable(map(juxt(makePathFilenameEntry, makePathFilename_bFile), boxOfOEISid, repeat(path_oeisdata), strict=False))

def filterEntryAbsent(boxOfOEISid: Iterable[OEISid], path_oeisdata: Path) -> tuple[OEISid, ...]:
	return filterPathAbsent(boxOfOEISid, partial(makePathFilenameEntry, path_oeisdata=path_oeisdata))

def readValuesPublished(oeisID: OEISid, path_oeisdata: Path) -> dict[int, int]:
	contents: str = readText(makePathFilename_bFile(oeisID, path_oeisdata), default='')
	if contents:
		valuesPublished: dict[int, int] = parse_bFile(contents)
	else:
		valuesPublished = makeValuesKnown(parseEntry(readText(makePathFilenameEntry(oeisID, path_oeisdata))))
	return valuesPublished

def readValuesComputed(oeisID: OEISid, boxOfPathsTerms: Iterable[Path]) -> dict[int, int]:
	return merge_with(first, *map(parse_bFile, filter(None, map(compose_left(
		partial(makePathFilename_bFile, oeisID), partial(readText, default='')), boxOfPathsTerms))))

def removeTermsPublished(oeisID: OEISid, path_oeisdata: Path, pathTerms: Path) -> Path:
	pathFilename: Path = makePathFilename_bFile(oeisID, pathTerms)
	boxOfRecordsPublished: set[str] = set(format_bFile(readValuesPublished(oeisID, path_oeisdata)).splitlines(keepends=True))
	contents: str = readText(pathFilename, default='')
	contentsUnpublished: str = ''.join(filterfalse(boxOfRecordsPublished.__contains__, contents.splitlines(keepends=True)))
	if not contentsUnpublished:
		pathFilename.unlink(missing_ok=True)
	elif contentsUnpublished != contents:
		writeText(contentsUnpublished, pathFilename)
	return pathFilename
