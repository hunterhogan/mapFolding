from __future__ import annotations

from functools import partial
from humpy_cytoolz import first, juxt, merge_with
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
	return readTerms(oeisID, path_oeisdata) or makeValuesKnown(readText(makePathFilenameEntry(oeisID, path_oeisdata)))

def readValuesComputed(oeisID: OEISid, boxOfPathsTerms: Iterable[Path]) -> dict[int, int]:
	return merge_with(first, *map(partial(readTerms, oeisID), boxOfPathsTerms))

def readTerms(oeisID: OEISid, pathTerms: Path) -> dict[int, int]:
	return parse_bFile(readText(makePathFilename_bFile(oeisID, pathTerms), default=''))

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

def updateTerms(oeisID: OEISid, sequence: Mapping[int, int], pathTerms: Path) -> Path:
	pathFilename: Path = makePathFilename_bFile(oeisID, pathTerms)
	contents: str = readText(pathFilename, default='')
	terms: dict[int, int] = parse_bFile(contents)
	if sequence.keys() - terms.keys():
		comments: str = ''.join(map('{}\n'.format, filter(lambda record: record.lstrip().startswith('#'), contents.splitlines())))
		writeText(comments + format_bFile({**sequence, **terms}), pathFilename)
	return pathFilename
