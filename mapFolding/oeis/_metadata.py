from __future__ import annotations

from functools import cache, partial
from humpyToolz import compose_left, cons, dissociatePile, get_in, merge
from hunterMakesPy import errorL33T
from itertools import chain, count, filterfalse, islice, repeat, takewhile
from mapFolding.dataStructures import flattenTriangle, makeLookupDiagonal, makeTriangle
from mapFolding.kitFilesystem import readText
from mapFolding.oeis import MetadataOEISid, settingsOEIS
from mapFolding.oeis._beDRY import formatOEISid, formatOEISname, parseEntry, parseOffset
from mapFolding.oeis._dataBaskets import MetadataOEISidTriangle
from mapFolding.oeis._kitFilesystem import (
	filterEntryAbsent, makePathFilenameEntry, readTerms, readValuesComputed, readValuesPublished, updateTerms)
from mapFolding.theSSOT import settingsPackage
from more_itertools import consume
from operator import add, methodcaller
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
	from collections.abc import Callable, Iterator, Mapping
	from mapFolding.oeis import OEISid
	from mapFolding.theTypes import 形Triangle
	from pathlib import Path
	from typing import LiteralString

#================== Sausage =======================================================================

@cache
def getMetadata(oeisID: OEISid) -> MetadataOEISid:
	"""Retrieve metadata for a specified OEIS sequence.

	(AI generated docstring)

	You can use this function to inspect a registered sequence's description, starting index, and
	known values. This function normalizes `oeisID` with `mapFolding.oeis._beDRY.formatOEISid`
	and returns the corresponding entry from `dictionaryOEIS`.

	Parameters
	----------
	oeisID : OEISid
		Registered sequence identifier. Lookup ignores letter case and surrounding whitespace.

	Returns
	-------
	metadata : MetadataOEISid
		Shared metadata dictionary described by `mapFolding.oeis._dataBaskets.MetadataOEISid`.
		The result is not copied.

	Unknown Sequences
	-----------------
	This function propagates `KeyError` when the normalized `oeisID` is absent from
	`dictionaryOEIS`.

	Caching
	-------
	Metadata is loaded during module import and refreshed in place by `configureStorage`.
	`functools.cache` retains lookup results for each argument; this function does not read files.
	"""
	return dictionaryOEIS[formatOEISid(oeisID)]

@cache
def getValuesKnown(oeisID: OEISid) -> dict[int, int]:
	"""Retrieve known sequence values for a specified OEIS sequence.

	(AI generated docstring)

	You can use this function to look up the values loaded for `oeisID` during import or configuration. This
	function normalizes `oeisID` with `mapFolding.oeis._beDRY.formatOEISid` and accesses
	`dictionaryOEIS` without fetching new data.

	Parameters
	----------
	oeisID : OEISid
		Sequence identifier. Lookup ignores letter case and surrounding whitespace.

	Returns
	-------
	valuesKnown : dict[int, int]
		Shared index-to-value dictionary, or `{-errorL33T: -errorL33T}` when the metadata entry or
		its `valuesKnown` field is absent. The sentinel uses `hunterMakesPy.errorL33T`. A stored
		empty dictionary remains empty.

	See Also
	--------
	`getMetadata`
		Retrieve the description, offset, and row settings as well as known values.

	Caching
	-------
	`functools.cache` retains lookup results for each argument. Returned dictionaries are not
	copied; mutations remain visible to later lookups using the same stored result.
	"""
	return get_in((str(formatOEISid(oeisID)),), dictionaryOEIS, dict[str, dict[int, int]]()).get(
		'valuesKnown', dict[int, int]([(-errorL33T, -errorL33T)]))

@cache
def getMetadataTriangle(oeisID: OEISid) -> MetadataOEISidTriangle:
	"""Retrieve metadata, including the row layout, for the triangle `oeisID`.

	(AI generated docstring)

	The result is the same shared dictionary that `getMetadata` returns for `oeisID`.

	Parameters
	----------
	oeisID : OEISid
		Identifier of a triangle in the package metadata. Lookup ignores letter case and surrounding
		whitespace.

	Returns
	-------
	metadata : MetadataOEISidTriangle
		Shared metadata dictionary described by `mapFolding.oeis._dataBaskets.MetadataOEISidTriangle`.
	"""
	return dictionaryTriangle[formatOEISid(oeisID)]

def getTriangle(oeisID: OEISid) -> dict[int, list[int]]:
	"""Group the known values of the triangle `oeisID` into rows.

	(AI generated docstring)

	The metadata of `oeisID` supplies the row layout: `rowStart` is the first row, `offset` is the
	index of its first cell, and `rowLength` is the length of each complete row.
	`mapFolding.dataStructures.makeTriangle` groups the known values with consecutive indices
	starting at `offset`. Grouping ends at the first missing index, so the final row can be partial.

	Parameters
	----------
	oeisID : OEISid
		Identifier of a triangle in the package metadata. Lookup ignores letter case and
		leading or trailing whitespace.

	Returns
	-------
	triangle : dict[int, list[int]]
		Consecutive row numbers mapped to newly allocated lists of known values.

	Examples
	--------
	Obtain the stored semi-meander rows.

		```python
		from mapFolding.oeis import getTriangle

		triangle = getTriangle('A400429')
		```
	"""
	metadata: MetadataOEISidTriangle = getMetadataTriangle(oeisID)
	#=SIN= Type-checker suppression: Pyrefly solves `takewhile` as `takewhile[object]` because `__contains__` takes `object`, https://github.com/facebook/pyrefly/issues/5813.
	# pyrefly: ignore[bad-argument-type]
	return makeTriangle(map(metadata['valuesKnown'].__getitem__, takewhile(metadata['valuesKnown'].__contains__, count(metadata['offset'])))
		, metadata['rowLength'], metadata['rowStart'])

def getTriangleDiagonal(oeisID: OEISid, 次diagonal: int) -> dict[int, int]:
	"""Select a diagonal of the triangle `oeisID`.

	(AI generated docstring)

	Diagonal `次diagonal` contains the cell at distance `次diagonal` from the end of each complete row,
	so diagonal 1 is the last cell of each row. `mapFolding.dataStructures.makeLookupDiagonal` selects
	the cells of `getTriangle` using the metadata `rowLength`, so a partial final row contributes a
	cell only when the cell is known.

	Parameters
	----------
	oeisID : OEISid
		Identifier of a triangle in the package metadata, ignoring case and surrounding whitespace.
	次diagonal : int
		Distance from the end of each complete row, starting at one.

	Returns
	-------
	diagonal : dict[int, int]
		Known cells of the diagonal keyed by row number.
	"""
	return makeLookupDiagonal(getTriangle(oeisID), 次diagonal, getMetadataTriangle(oeisID)['rowLength'])

def getTriangleCells(oeisID: OEISid) -> dict[tuple[int, int], int]:
	"""Retrieve the known cells of the triangle `oeisID`, keyed by row and column.

	(AI generated docstring)

	You can use this function to read a cell T(n, k) with the row number and column number of the
	OEIS entry, which are also the arguments of a symbolic triangle cell, such as `A400429(n, k)`.
	A cell is absent when its value is unknown or when the cell lies outside the triangle.

	Parameters
	----------
	oeisID : OEISid
		Identifier of a triangle in the package metadata. Lookup ignores letter case and surrounding
		whitespace.

	Returns
	-------
	cells : dict[tuple[int, int], int]
		Each known value keyed by `(row, column)`. The dictionary is newly allocated, so later updates
		to the known values do not change it.

	See Also
	--------
	`getTriangle`
		Obtain the consecutive known values grouped into rows that start at the first column.
	"""
	metadata: MetadataOEISidTriangle = getMetadataTriangle(oeisID)
	lookupCoordinates: dict[int, tuple[int, int]] = dict(zip(count(metadata['offset'])
		, islice(chain.from_iterable(map(partial(_makeCoordinatesRow, metadata), count(metadata['rowStart'])))
			, max(metadata['valuesKnown']) + 1 - metadata['offset'])))
	return dict(zip(map(lookupCoordinates.__getitem__, metadata['valuesKnown']), metadata['valuesKnown'].values(), strict=True))

def configureStorage(pathTerms: Path, *, boxOfPathsTerms: tuple[Path, ...] | None = None) -> None:
	"""Set the directory of the computed terms for this process, and read the known values again.

	(AI generated docstring)

	You can use this function when a package that builds on mapFolding starts, so that its computed terms go to its own directory.
	A new process starts with the default directory, so call the function in each process.

	Parameters
	----------
	pathTerms : Path
		Destination of `updateValuesKnown` and `updateTriangle`, in the oeisdata layout. The terms already in it become known values.
	boxOfPathsTerms : tuple[Path, ...] = `settingsOEIS.boxOfPathsTerms`
		More directories of computed terms to read. The first value is the terms that mapFolding includes. An empty tuple reads only
		the OEIS snapshot and `pathTerms`.

	Precedence of the Sources
	-------------------------
	If sources have different values for one term, the OEIS snapshot is first, then each directory of `boxOfPathsTerms` in its
	order, then `pathTerms`.

	Changes to Existing Objects
	---------------------------
	The function updates each `valuesKnown` dictionary and `valueUnknown` in place, so an object that you received from
	`getValuesKnown` or `getMetadata` has the new terms. Terms from a directory that is no longer a source disappear.

	Examples
	--------
		```python
		configureStorage(settingsPackage.pathTermsComputed)
		```
	"""
	settingsPackage.pathTermsComputed = pathTerms
	if boxOfPathsTerms is not None:
		settingsOEIS.boxOfPathsTerms = boxOfPathsTerms
	consume(map(_reloadValuesKnown, dictionaryOEIS))

def _reloadValuesKnown(oeisID: OEISid) -> None:
	metadata: MetadataOEISid = getMetadata(oeisID)
	valuesKnown: dict[int, int] = _getMetadataOEISid(oeisID)['valuesKnown']
	metadata['valuesKnown'].clear()
	metadata['valuesKnown'].update(valuesKnown)
	metadata['valueUnknown'] = max(valuesKnown, default=metadata['offset'] - 1) + 1

def updateValuesKnown(oeisID: OEISid, sequence: Mapping[int, int], pathTerms: Path | None = None) -> Path:
	"""Add terms absent from the known values of `oeisID` to the terms b-file and update shared known values.

	(AI generated docstring)

	You can use this function to retain computed terms between research runs. The terms b-file under
	`pathTerms` holds only computed terms, never the terms of the OEIS snapshot. This function does
	not submit data to OEIS.

	Parameters
	----------
	oeisID : OEISid
		Registered sequence identifier, ignoring case and surrounding whitespace.
	sequence : Mapping[int, int]
		Computed values keyed by flat sequence index. Known values and existing terms-file values take
		precedence over supplied values.
	pathTerms : Path = `mapFolding.theSSOT.settingsPackage.pathTermsComputed`
		Directory in the oeisdata directory layout. Omitted values use the setting at call time.
		An override applies only to this write; `configureStorage` configures subsequent reads.

	Returns
	-------
	pathFilename : Path
		The b-file path under `pathTerms`. The path may remain absent when there are no terms to add.

	Merge and Persistence
	---------------------
	Known values and existing terms-file values take precedence over `sequence`. When new indices are
	added, comment lines are retained before all terms and `mapFolding.oeis.format_bFile` writes the
	terms in ascending index order. No rewrite occurs when there are no new indices.

	The shared `valuesKnown` dictionary is updated in place with terms-file values at indices it lacks,
	so a private terms directory also adds its existing terms. Existing references returned by
	`getValuesKnown` observe this update. `valueUnknown` becomes one greater than the largest known
	index, or `offset` when there are no terms. Gaps below that index remain possible.

	Examples
	--------
	The cell writer in `easyRun/triangleSemiMake.py` saves each computed triangle term.

		```python
			updateValuesKnown('A400429', {nT: aOFn下k})
		```
	"""
	pathTerms = pathTerms or settingsPackage.pathTermsComputed
	oeisID = formatOEISid(oeisID)
	metadata: MetadataOEISid = getMetadata(oeisID)
	pathFilename: Path = updateTerms(oeisID, dissociatePile(sequence, *metadata['valuesKnown']), pathTerms)
	metadata['valuesKnown'].update(dissociatePile(readTerms(oeisID, pathTerms), *metadata['valuesKnown']))
	metadata['valueUnknown'] = max(metadata['valuesKnown'], default=metadata['offset'] - 1) + 1
	return pathFilename

def updateTriangle(oeisID: OEISid, triangle: 形Triangle, pathTerms: Path | None = None) -> Path:
	"""Add the cells of `triangle` to the local b-file for the triangle `oeisID`.

	(AI generated docstring)

	You can use this function to save row computations without converting cells to flat indices
	yourself. `mapFolding.dataStructures.flattenTriangle` keys each cell by its flat index using the
	metadata row layout, then `updateValuesKnown` persists the cells and updates the shared values.

	Parameters
	----------
	oeisID : OEISid
		Identifier of a triangle in the package metadata, ignoring case and surrounding whitespace.
	triangle : 形Triangle
		Row numbers mapped to the cells of each row, starting with the first cell. A row can be a
		prefix of the complete row.
	pathTerms : Path = `mapFolding.theSSOT.settingsPackage.pathTermsComputed`
		Directory in the oeisdata directory layout, passed to `updateValuesKnown`. Omitted values
		use the setting at call time.

	Returns
	-------
	pathFilename : Path
		Terms b-file path. Known values and existing terms-file values take precedence over supplied cells.
	"""
	metadata: MetadataOEISidTriangle = getMetadataTriangle(oeisID)
	return updateValuesKnown(oeisID, flattenTriangle(triangle, metadata['rowLength'], metadata['rowStart'], metadata['offset']), pathTerms)

def oeisName(name: str) -> OEISid:
	"""Find the OEIS ID of a sequence from its common name, such as `'stamps'` or `'Catalan numbers'`.

	(AI generated docstring)

	The function ignores case, spaces, and punctuation. A name that `lookupCommonNames` does not have causes a `KeyError`.
	"""
	return lookupOEISid[formatOEISname(name)]

#================== Meat grinders =================================================================

lookupCommonNames: dict[OEISid, tuple[LiteralString, ...]] = {
	'A000105': ('free polyominoes',),
	'A000108': ('Catalan numbers', 'Catalan'),
	'A000136': ('stamps',),
	'A000560': ('semi-meanders symmetric', 'symmetric semi-meanders'),
	'A000682': ('semi', 'semi-meanders'),
	'A001011': ('stamps blank', 'blank stamps'),
	'A001168': ('fixed polyominoes',),
	'A001263': ('Narayana numbers', 'Narayana triangle'),
	'A001411': ('self-avoiding walks',),
	'A002415': ('4-dimensional pyramidal numbers',),
	'A002931': ('self-avoiding polygons',),
	'A004148': ('generalized Catalan numbers',),
	'A005315': ('closed meanders', 'closed meandric numbers', 'closed'),
	'A005316': ('meanders', 'meandric numbers', 'open meanders'),
	'A006663': ('projective meanders',),
	'A077055': ('meander shapes', 'meander shape', 'open meander shapes', 'open meander shape'),
	'A223096': ('symmetric', 'symmetric meander shapes'),
	'A227167': ('meandering curves',),
}

def _makeCoordinatesRow(metadata: MetadataOEISidTriangle, row: int) -> Iterator[tuple[int, int]]:
	return zip(repeat(row), range(metadata['columnStart'], metadata['columnStart'] + metadata['rowLength'](row)))

def _getMetadataOEISid(oeisID: OEISid) -> MetadataOEISid:
	entry: str = readText(makePathFilenameEntry(oeisID, settingsOEIS.path_oeisdata))
	valuesKnown: dict[int, int] = readValuesPublished(oeisID, settingsOEIS.path_oeisdata)
	valuesKnown.update(dissociatePile(readValuesComputed(oeisID, dict.fromkeys((*settingsOEIS.boxOfPathsTerms, settingsPackage.pathTermsComputed))), *valuesKnown))
	return MetadataOEISid(boxOfCommonNames=lookupCommonNames.get(oeisID, ()), description=' '.join(parseEntry(entry, 'N')), offset=parseOffset(entry), valuesKnown=valuesKnown, valueUnknown=max(valuesKnown) + 1)

def _makeMetadataOEISidTriangle(oeisID: OEISid, rowLength: Callable[[int], int], rowStart: int, columnStart: int) -> MetadataOEISidTriangle:
	metadata: MetadataOEISid = dictionaryOEIS[oeisID]
	return MetadataOEISidTriangle(boxOfCommonNames=metadata['boxOfCommonNames'], description=metadata['description'], offset=metadata['offset']
		, valuesKnown=metadata['valuesKnown'], valueUnknown=metadata['valueUnknown'], rowLength=rowLength, rowStart=rowStart, columnStart=columnStart)

boxOfOEISidAbsent: tuple[OEISid, ...] = filterEntryAbsent(settingsOEIS.boxOfIDs, settingsOEIS.path_oeisdata)
"""Implemented OEIS IDs without an entry in `settingsOEIS.path_oeisdata`."""
if boxOfOEISidAbsent:
	from mapFolding.oeis._oeisdata import copy_oeisdata
	try:
		copy_oeisdata(boxOfOEISidAbsent)
	#ruff: ignore[catch-exception-or-base-exception] #=SIN= An import of `mapFolding.oeis` continues without the clone, `dulwich`, or a connection.
	except Exception as ERRORmessage:
		sys.stdout.write(f"I could not copy OEIS entries from `{settingsOEIS.pathRepository_oeisdata = }`: {ERRORmessage!r}\n")
	boxOfOEISidAbsent = filterEntryAbsent(settingsOEIS.boxOfIDs, settingsOEIS.path_oeisdata)
	if boxOfOEISidAbsent:
		message: str = (f"I could not find OEIS snapshot entries for `{boxOfOEISidAbsent = }`. "
			"I will continue with the available metadata.\n")
		sys.stdout.write(message)

boxOfOEISid: tuple[OEISid, ...] = (*filterfalse(boxOfOEISidAbsent.__contains__, settingsOEIS.boxOfIDs),)
dictionaryOEIS: dict[OEISid, MetadataOEISid] = dict(zip(boxOfOEISid, map(_getMetadataOEISid, boxOfOEISid), strict=True))
"""Metadata loaded for implemented OEIS sequences with snapshot entries."""
dictionaryTriangle: dict[OEISid, MetadataOEISidTriangle] = {
	'A001263': _makeMetadataOEISidTriangle('A001263', rowLength=int, rowStart=1, columnStart=1),
	'A008828': _makeMetadataOEISidTriangle('A008828', rowLength=int, rowStart=1, columnStart=1),
	'A053121': _makeMetadataOEISidTriangle('A053121', rowLength=partial(add, 1), rowStart=0, columnStart=0),
	'A060972': _makeMetadataOEISidTriangle('A060972', rowLength=int, rowStart=1, columnStart=1),
	# Antidiagonal cell (n, k) represents the source array entry T(n - k + 1, k).
	'A078099': _makeMetadataOEISidTriangle('A078099', rowLength=int, rowStart=1, columnStart=1),
	'A259689': _makeMetadataOEISidTriangle('A259689', rowLength=lambda nRow: nRow // 2, rowStart=2, columnStart=2),
	'A259698': _makeMetadataOEISidTriangle('A259698', rowLength=partial(add, -1), rowStart=2, columnStart=1),
	'A259701': _makeMetadataOEISidTriangle('A259701', rowLength=partial(add, -1), rowStart=2, columnStart=1),
	'A259703': _makeMetadataOEISidTriangle('A259703', rowLength=partial(add, -1), rowStart=2, columnStart=1),
	'A259974': _makeMetadataOEISidTriangle('A259974'
		, rowLength=compose_left(partial(add, 1), methodcaller('__floordiv__', 2)), rowStart=1, columnStart=1),
	'A287548': _makeMetadataOEISidTriangle('A287548', rowLength=int, rowStart=1, columnStart=1),
	'A331499': _makeMetadataOEISidTriangle('A331499', rowLength=int, rowStart=1, columnStart=1),
	'A339179': _makeMetadataOEISidTriangle('A339179', rowLength=lambda nRow: nRow // 2, rowStart=2, columnStart=2),
	# Antidiagonal cell (n, k) represents the source array entry T(k, n - k + 1).
	'A380367': _makeMetadataOEISidTriangle('A380367', rowLength=partial(add, 1), rowStart=0, columnStart=0),
	'A380369': _makeMetadataOEISidTriangle('A380369', rowLength=partial(add, 1), rowStart=0, columnStart=0),
	# Row 1 has one cell, and row n has n - 1 cells if n is larger.
	'A395719': _makeMetadataOEISidTriangle('A395719', rowLength=lambda nRow: max(1, nRow - 1), rowStart=1, columnStart=1),
	'A400429': _makeMetadataOEISidTriangle('A400429', rowLength=lambda nRow: nRow // 2, rowStart=2, columnStart=1),
}
"""Metadata, including the row layout, for every implemented triangle."""
dictionaryOEIS.update(dictionaryTriangle)
boxOfOEISidTriangle: tuple[OEISid, ...] = (*dictionaryTriangle,)
"""Every implemented triangle: each OEIS ID whose values `getTriangleCells` keys by row and column."""

def _makeLookupOEISid(oeisID: OEISid) -> dict[str, OEISid]:
	return dict.fromkeys(map(formatOEISname, cons(oeisID, dictionaryOEIS[oeisID]['boxOfCommonNames'])), oeisID)

lookupOEISid: dict[str, OEISid] = merge(map(_makeLookupOEISid, dictionaryOEIS))
"""Every OEIS ID and common name, formatted by `formatOEISname`, mapped to its OEIS ID."""
