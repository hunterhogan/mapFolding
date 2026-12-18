
"""Manage folding computation data and temporary binary files.

(AI generated docstring)

You can use this module to persist counts, albums, integer triangles, and diagonals, and to open
temporary binary files.

Contents
--------
Functions
	Create paths and filenames
		getPathRootJobDEFAULT
			Create the default job directory.
		makePathFilename
			Name a file in a directory from positional and named components.
		makePathFilenameArrayFoldings
			Name sampled array-folding data in a sample-data directory.
		makePathFilenameFolds
			Name a file in a directory from map dimensions.
		resolvePathLikeWrite
			Resolve a requested write destination against the default job directory.
	Confirm write capability
		saveTotalFAILearly
			Leave a test value at a new output path before counting.
	Temporary files
		makeDirectoryTemporary
			Create a directory with automatic cleanup.
		openFileTemporary
			Open a binary file with automatic cleanup.
	Write
		copyTexts
			Copy existing text files to the same relative paths in another directory.
		iterableToCSV
			Write groups to CSV with optional appending.
		removeDirectoriesEmpty
			Remove each empty directory two levels below a root directory.
		saveTotal
			Save an integer with fallback output on failure.
		writeAlbum
			Write each folding as one CSV record.
		writeDiagonal
			Write sorted group, diagonal, and value records.
		writeText
			Write text and create missing parent directories.
		writeTriangle
			Write sorted row numbers followed by row cells.
	Read
		directoryEmpty吗
			Test whether a path is a directory that holds nothing.
		filterPathAbsent
			Select the items whose file is absent.
		getDataFrameFoldings
			Load bundled folding data for an elimination state.
		readAlbum
			Load all folding records into a tuple.
		readDataFrame
			Load serialized data as a dataframe.
		readDiagonal
			Read one diagonal from group, diagonal, and value records.
		readText
			Read UTF-8 text.
		readTriangle
			Read numbered integer groups.
	Stream
		streamAlbum
			Yield folding records as the file is read.
		streamCSV
			Yield nonempty CSV records as strings.
		streamCSVintegers
			Yield nonempty CSV records as integer tuples.
"""
from __future__ import annotations

from csv import reader as csv_reader, writer as csv_writer
from humpy_cytoolz import compose
from hunterMakesPy import errorL33T, oneIndexed
from hunterMakesPy.kitFilesystem import writeStringToHere
from itertools import chain, filterfalse, repeat, tee
from mapFolding.theSSOT import settingsPackage
from more_itertools import consume
from operator import itemgetter
from pathlib import Path, PurePath, PurePosixPath
from platformdirs import user_data_dir
from sys import modules as sysModules, stdout
from tempfile import TemporaryDirectory, TemporaryFile
from typing import TYPE_CHECKING
import os

if TYPE_CHECKING:
	from _csv import Writer
	from collections.abc import Callable, Iterable, Mapping
	from io import TextIOWrapper
	from mapFolding.dataBaskets import StateElimination
	from mapFolding.theTypes import Folding, 形Triangle
	from os import PathLike
	from pandas import DataFrame
	from typing import Any, IO

#======== Paths and filenames ======================================================================

def getPathRootJobDEFAULT() -> Path:
	"""Create and return the default directory for computation results.

	(AI generated docstring)

	You can use this function to obtain a writable job-directory location using the package name from
	`mapFolding.theSSOT.settingsPackage`. This function creates the selected directory and missing
	parent directories.

	Directory Selection
	-------------------
	When `'google.colab'` is present in the imported-module registry, the directory is
	`'/content/drive/MyDrive'` followed by the package name. Otherwise, `platformdirs.user_data_dir`
	supplies the user-data directory with the author directory disabled. This function does not
	mount a drive or verify that a Colab drive is mounted.

	Returns
	-------
	pathJobDEFAULT : Path
		Default job directory.
	"""
	if 'google.colab' in sysModules:
		pathJobDEFAULT: Path = Path("/content/drive/MyDrive") / settingsPackage.identifierPackage
	else:
		pathJobDEFAULT = Path(user_data_dir(appname=settingsPackage.identifierPackage, appauthor=False, ensure_exists=True))
	pathJobDEFAULT.mkdir(parents=True, exist_ok=True)
	return pathJobDEFAULT

# IMPROVEMENT "Filenames built from kind break your naming rules. 'semi-meanders symmetric' becomes
# semi-meanders symmetric_9.album. That name contains a space, and its - also reads as your
# key-dash-value separator."
def makePathFilename[形PurePath: PurePath](path: 形PurePath, /, *underscore: str, suffix: str = '', **dash: str) -> 形PurePath:
	"""Name a file in `path` from positional and named components.

	(AI generated docstring)

	You can use this function to construct the location of any file that the package names. Each kind
	of object supplies its own components, such as the dimensions of a map or an OEIS ID, and its own
	`suffix`. The result has the type of `path`, so a relative `PurePosixPath` remains a relative
	`PurePosixPath`. This function does not read or change the filesystem.

	Parameters
	----------
	path : 形PurePath
		Directory that holds the file. `PurePath()` produces a relative path that is only the filename.
	*underscore : str
		Positional components of the filename, joined with underscores.
	suffix : str = ''
		Text appended after all components, such as `'.csv'`.
	**dash : str
		Named components added after the positional components. Each key and value is joined with a
		dash, and successive components are joined with underscores.

	Returns
	-------
	pathFilename : 形PurePath
		`path` joined with the filename. With no components and no `suffix`, the result is `path`.

	Name Preservation
	-----------------
	Each component and `suffix` appears in the filename exactly as supplied. This function never
	changes the case of a letter and never removes or replaces a character, so the same components
	always produce the same filename.

	See Also
	--------
	`resolvePathLikeWrite`
		Place a filename at the write destination that a caller requested.

	Examples
	--------
	The module `mapFolding.oeis._kitFilesystem` names the sequence entry of an OEIS ID in an oeisdata tree.

		```python
		makePathFilename(path_oeisdata / 'seq' / oeisID[0:4], oeisID, suffix='.seq')
		```
	"""
	return path / ('_'.join([*underscore, *map('-'.join, dash.items())]) + suffix)

def makePathFilenameArrayFoldings(
	totalDimensions: int, pathRoot: PathLike[str] = settingsPackage.pathDataSamples, *, suffix: str = '.pkl'
) -> Path:
	"""Locate sampled-folding data for `totalDimensions` under `pathRoot`.

	(AI generated docstring)

	You can use this function to locate sampled folding data for a map with length two in every
	dimension. The filename is `f'arrayFoldings2上{totalDimensions}Dimensional{suffix}'`. This function
	returns a path without creating directories.

	Parameters
	----------
	totalDimensions : int
		Dimension count encoded in the filename.
	pathRoot : PathLike[str] = settingsPackage.pathDataSamples
		Root directory for sampled-folding data. The default is captured from the shared package
		settings when this module is imported.
	suffix : str = '.pkl'
		Suffix appended to the filename.

	Returns
	-------
	pathFilenameArrayFoldings : Path
		Sample-data path under `pathRoot`, preserving a relative root when supplied.
	"""
	return makePathFilename(Path(pathRoot), f'arrayFoldings2上{totalDimensions}Dimensional', suffix=suffix)

def makePathFilenameFolds[形PurePath: PurePath](mapShape: tuple[int, ...], path: 形PurePath, *, suffix: str = '.totalFolds') -> 形PurePath:
	"""Name a file in `path` from the dimensions in `mapShape`.

	(AI generated docstring)

	You can use this function to locate the count or the album of a map. The filename is the letter
	`'p'` followed by the dimension lengths joined with `'x'`, followed by `suffix`, such as
	`'p2x3.totalFolds'`. This function preserves the supplied order of the dimensions; this function
	does not sort or validate dimensions, and this function does not read or change the filesystem.

	Parameters
	----------
	mapShape : tuple[int, ...]
		Dimensions to encode, in their supplied order. An empty `mapShape` produces `'p'` followed by
		`suffix`.
	path : 形PurePath
		Directory that holds the file. `PurePath()` produces a relative path that is only the filename.
	suffix : str = '.totalFolds'
		Suffix appended to the filename, such as `'.album'`.

	Returns
	-------
	pathFilenameFolds : 形PurePath
		`path` joined with the filename, with the type of `path`.

	See Also
	--------
	`resolvePathLikeWrite`
		Place the filename at the write destination that a caller requested.

	Examples
	--------
	The module `mapFolding.algorithms.insertion` names the album of a smaller map.

		```python
		relativePathAnte: PurePosixPath = makePathFilenameFolds(mapShapeAnte, PurePosixPath(), suffix='.album')
		```
	"""
	return makePathFilename(path, 'p' + 'x'.join(map(str, mapShape)), suffix=suffix)

def resolvePathLikeWrite(pathLikeWrite: PathLike[str], relativePath: PurePath) -> Path:
	"""Resolve the write destination `pathLikeWrite` against the default job directory.

	(AI generated docstring)

	You can use this function to convert the output location that a caller requested into a file
	path. An existing directory receives `relativePath`. Any other relative path is placed under the
	directory from `getPathRootJobDEFAULT`. An absolute path that is not an existing directory keeps
	its location.

	Parameters
	----------
	pathLikeWrite : PathLike[str]
		Existing directory, filename, or file path requested by the caller.
	relativePath : PurePath
		Name of the object to write, used only when `pathLikeWrite` is an existing directory. A
		filename from `makePathFilename` or `makePathFilenameFolds` with `PurePath()` is suitable.

	Returns
	-------
	pathFilename : Path
		Resolved output path. An existing relative directory produces a relative result.

	Directory Creation
	------------------
	This function creates missing parent directories of `pathFilename`. A `pathLikeWrite` that is not
	an existing directory also causes `getPathRootJobDEFAULT` to create the default job directory.
	This function does not test file-write permissions.

	Examples
	--------
	The function `mapFolding.basecamp.countFolds` names the count from the map dimensions.

		```python
		pathFilenameTotalFolds = saveTotalFAILearly(resolvePathLikeWrite(pathLikeWrite
			, makePathFilenameFolds(mapShape, PurePath(), suffix=suffix)))
		```
	"""
	pathLikeWrite = Path(pathLikeWrite)
	if pathLikeWrite.is_dir():
		pathFilename: Path = pathLikeWrite / relativePath
	else:
		pathFilename = getPathRootJobDEFAULT() / pathLikeWrite
	pathFilename.parent.mkdir(parents=True, exist_ok=True)
	return pathFilename

#======== Confirm persistence ======================================================================

def saveTotalFAILearly[形PathLike: PathLike[str]](pathFilename: 形PathLike) -> 形PathLike:
	"""Test a new output file before beginning a long computation.

	(AI generated docstring)

	You can use this function to verify that `pathFilename` can be written and read before counting.
	This function rejects an existing path, writes a test integer, reads the integer back, and returns
	the original path object. The test file remains in place.

	Test File Lifetime
	------------------
	This function writes through `hunterMakesPy.kitFilesystem.writeStringToHere`.
	A later call to `saveTotal` normally replaces the test integer with the computed count.
	This function does not reserve the path against concurrent writers or remove the test file
	when subsequent computation fails.

	Parameters
	----------
	pathFilename : 形PathLike
		New output file with an existing parent directory.

	Returns
	-------
	pathFilenameValidated : 形PathLike
		The original path object after a successful write and read.

	Raises
	------
	FileExistsError
		If `pathFilename` already exists.
	FileNotFoundError
		If the parent directory is absent, the test file is absent after writing, or the
		integer read back differs from the test integer.
	"""
	if Path(pathFilename).exists():
		message: str = f"`{pathFilename = }` exists: a battle of overwriting might cause tears."
		raise FileExistsError(message)
	if not Path(pathFilename).parent.exists():
		message = f"I received `{pathFilename = }` 0.000139 seconds ago from a function that promised it created the parent directory, but the parent directory does not exist. Fix that now, so your computation doesn't get deleted later. And be compassionate to others."
		raise FileNotFoundError(message)
	countTotal: int = errorL33T
	writeStringToHere(str(countTotal), pathFilename)
	if not Path(pathFilename).exists():
		message = f"I just wrote a test file to `{pathFilename = }`, but it does not exist. Fix that now, so your computation doesn't get deleted later. And continually improve your empathy skills."
		raise FileNotFoundError(message)
	countTotalRead = int(Path(pathFilename).read_text(encoding="utf-8"))
	if countTotalRead != countTotal:
		message = f"I wrote a test file to `{pathFilename = }` with contents of `{str(countTotal) = }`, but I read `{countTotalRead = }` from the file. Python says the values are not equal. Fix that now, so your computation doesn't get corrupted later. And be pro-social."
		raise FileNotFoundError(message)

	return pathFilename

#======== Temporary files ==========================================================================

def makeDirectoryTemporary(pathParent: PathLike[str] | None = None) -> TemporaryDirectory[str]:
	"""Create a directory with automatic cleanup.

	(AI generated docstring)

	You can use the directory for temporary files that a consumer opens by name, such as Parquet
	files that Polars writes and scans. Use the returned object as a context manager or call its
	`cleanup` method: either removes the directory and everything in it.

	Parameters
	----------
	pathParent : PathLike[str] | None = None
		Existing directory that holds the new directory. `None` selects the temporary directory of
		Python's `tempfile` module.

	Returns
	-------
	directoryTemporary : TemporaryDirectory[str]
		The new, empty directory; its `name` is the path.

	See Also
	--------
	`openFileTemporary`
		Open one binary file that a consumer uses through its file object.
	"""
	return TemporaryDirectory(dir=pathParent)

def openFileTemporary() -> IO[bytes]:
	"""Open a binary temporary file with automatic cleanup.

	(AI generated docstring)

	You can use the file for temporary binary storage, including a NumPy memory map. The file
	starts empty, supports reading and writing in mode `'w+b'`, and uses the temporary directory
	selected by Python's `tempfile` module.

	File Lifetime
	-------------
	Use the returned file as a context manager or close the file explicitly. Closing the file
	releases its handle and initiates automatic cleanup. A memory map can retain access to the
	storage until the memory map and its views are released. A visible filename depends on the
	platform; pass the file object to consumers rather than reopening its name.

	Returns
	-------
	fileTemporary : IO[bytes]
		Open binary file with read, write, seek, and file-descriptor access.

	See Also
	--------
	`mapFolding.dataStructures.make_memmap`
		Allocate zero-filled array storage backed by a temporary file.
	"""
	return TemporaryFile()

#======== Save =====================================================================================

def copyTexts(boxOfRelativePath: Iterable[PurePath], pathSource: Path, pathDestination: Path) -> Path:
	"""Copy each existing text file in `pathSource` to the same relative path in `pathDestination`.

	(AI generated docstring)

	You can use this function to copy a selection of files between two directory trees that share
	one layout. A relative path whose file is absent from `pathSource` is skipped. `readText` and
	`writeText` copy each file, so every file is UTF-8 text, missing parent directories are created
	in `pathDestination`, and an existing file in `pathDestination` is replaced.

	Parameters
	----------
	boxOfRelativePath : Iterable[PurePath]
		Paths relative to both `pathSource` and `pathDestination`.
	pathSource : Path
		Directory that holds the files to copy.
	pathDestination : Path
		Directory that receives the copies.

	Returns
	-------
	pathDestination : Path
		The supplied directory after copying completes.
	"""
	boxOfRelativePath = tuple(filter(compose(Path.exists, pathSource.joinpath), boxOfRelativePath))
	consume(map(writeText, map(compose(readText, pathSource.joinpath), boxOfRelativePath), map(pathDestination.joinpath, boxOfRelativePath), strict=True))
	return pathDestination

def iterableToCSV(boxOfBoxes: Iterable[Iterable[Any]], pathFilename: Path, *, append: bool = False) -> Path:
	"""Write the records in `boxOfBoxes` to `pathFilename`.

	(AI generated docstring)

	You can use this function to save groups as UTF-8 comma-separated records using the default
	Python `csv.writer` dialect. This function creates missing parent directories and returns
	the supplied path after closing the file.

	Parameters
	----------
	boxOfBoxes : Iterable[Iterable[Any]]
		Iterable of group-like records accepted by the CSV writer.
	pathFilename : Path
		Destination file.
	append : bool = False
		Append records when `True`; otherwise replace existing file contents.

	Returns
	-------
	pathFilenameWritten : Path
		The supplied `pathFilename`.

	Examples
	--------
	`writeAlbum` writes each folding as a CSV record.

		```python
		iterableToCSV(album, pathFilename.with_name(f'{pathFilename.name}.incomplete'))
		```
	"""
	pathFilename.parent.mkdir(parents=True, exist_ok=True)
	with pathFilename.open(encoding="utf-8", mode="a" if append else "w", newline="") as streamWrite:
		csvWriter: Writer = csv_writer(streamWrite)
		csvWriter.writerows(boxOfBoxes)
	return pathFilename

def removeDirectoriesEmpty(pathRoot: Path) -> Path:
	"""Remove each empty directory that is two levels below `pathRoot`, such as `files/A400` in a tree of b-files.

	(AI generated docstring)

	`Path.rmdir` removes only an empty directory, so a directory that holds any file stays. The
	directories directly inside `pathRoot` stay, even when they hold nothing after the removal.

	Parameters
	----------
	pathRoot : Path
		Existing directory whose subdirectories hold the directories to remove.

	Returns
	-------
	pathRoot : Path
		The supplied directory after removal completes.
	"""
	consume(map(Path.rmdir, filter(directoryEmpty吗, chain.from_iterable(map(Path.iterdir, filter(Path.is_dir, pathRoot.iterdir()))))))
	return pathRoot

def saveTotal(pathFilename: PathLike[str], countTotal: int) -> PurePosixPath:
	"""Save `countTotal` with fallback file output and printed recovery output.

	(AI generated docstring)

	You can use this function to persist a completed integer count. This function first writes to
	`pathFilename` using `hunterMakesPy.kitFilesystem.writeStringToHere`. If that attempt
	fails, this function prints the count and attempts a file in the working directory.

	Fallback Output
	---------------
	The primary attempt catches `BaseException`, including interruption exceptions. The fallback
	filename depends on the remainder of `countTotal` divided by three and is not unique. The
	fallback can overwrite an earlier fallback file. If the fallback fails, this function attempts
	to print the count again. A failure of that final output operation can still propagate.

	Parameters
	----------
	pathFilename : PathLike[str]
		Preferred output file.
	countTotal : int
		Completed count to write as decimal text.

	Returns
	-------
	pathFilenameWritten : PurePosixPath
		Path representation of the successful output location. If the fallback also fails,
		the result is `PurePosixPath('')`, which renders as `'.'`.
	"""
	try:
		pathFilenameWritten: Path | str = writeStringToHere(str(countTotal), pathFilename)

	#ruff: ignore[catch-exception-or-base-exception]  #=SIN= We want to recover from everything.
	except BaseException as ERRORmessage:

		#ruff: ignore[too-many-statements-in-try-clause]  #=SIN= No, it's not.
		try:
			stdout.write((banner := '\n' + ' '.join(['countTotal'] * 5) + '\n') + f"\n{countTotal = }\n" + banner)
			stdout.writelines(str(ERRORmessage))
			stdout.write(banner + f"\n{countTotal = }\n" + banner)

			#ruff: ignore[os-getcwd, os-path-join]  #=SIN= The point is to not use pathlib since it just failed.
			pathFilenameWritten = os.path.join(os.getcwd(), 'countTotal' + ''.join(((countTotal % 3) + 2) * ['YO_']) + '.txt')

			#ruff: ignore[open-file-without-context-manager]  #=SIN= The contextmanager failed.
			streamWriteFallback: TextIOWrapper = Path(pathFilenameWritten).open('w', encoding='utf-8')
			streamWriteFallback.write(str(countTotal))
			streamWriteFallback.close()
			stdout.write(pathFilenameWritten)

		#ruff: ignore[bare-except]  #=SIN= We want to recover from everything.
		except:
			stdout.write(str(countTotal))
			pathFilenameWritten = ''
	return PurePosixPath(pathFilenameWritten)

def writeAlbum(album: Iterable[Folding], pathFilename: Path) -> Path:
	"""Write each folding in `album` as one CSV record.

	(AI generated docstring)

	You can use this function to persist a collection of foldings for `readAlbum` or
	`streamAlbum`. This function delegates writing to `iterableToCSV`, which creates missing
	parent directories.

	Incomplete Albums
	-----------------
	This function writes the records to a file in the same directory, whose name is the name of
	`pathFilename` followed by `'.incomplete'`. After all records have been written, that file
	replaces `pathFilename`. If `album` fails or the computation stops, `pathFilename` is unchanged.

	Parameters
	----------
	album : Iterable[Folding]
		Foldings in their supplied order, with each tuple containing leaf labels by pile position.
	pathFilename : Path
		Destination CSV file.

	Returns
	-------
	pathFilenameWritten : Path
		The supplied path after all records have been written.

	See Also
	--------
	`readAlbum`
		Load the saved folding records into a tuple.
	`streamAlbum`
		Read saved folding records without loading the complete album.
	"""
	return iterableToCSV(album, pathFilename.with_name(f'{pathFilename.name}.incomplete')).replace(pathFilename)

def writeDiagonal(lookupDiagonal: Mapping[int, int], pathFilename: Path, 次diagonal: int, *, append: bool = False) -> Path:
	"""Write `lookupDiagonal` as sorted group, diagonal-offset, and value records.

	(AI generated docstring)

	You can use this function to save one diagonal in the three-column format accepted by
	`readDiagonal`. Writing uses `iterableToCSV`.

	CSV Layout
	----------
	Records contain the group key, `次diagonal`, and value, in ascending group-key order with
	no header. Appending duplicate group keys for the same diagonal produces a file that the
	diagonal parser rejects.

	Parameters
	----------
	lookupDiagonal : Mapping[int, int]
		Group numbers mapped to the stored diagonal values.
	pathFilename : Path
		Destination CSV file.
	次diagonal : int
		Diagonal offset repeated in every output record. This function does not validate the value.
	append : bool = False
		Append records when `True`; otherwise replace existing file contents.

	Returns
	-------
	pathFilenameWritten : Path
		The supplied path after writing completes.
	"""
	keysGroups, keysContents = tee(sorted(lookupDiagonal))
	return iterableToCSV(
		zip(keysGroups, repeat(次diagonal, len(lookupDiagonal)), map(lookupDiagonal.__getitem__, keysContents), strict=True)
		, pathFilename, append=append
	)

def writeText(contents: str, pathFilename: Path) -> Path:
	"""Write `contents` to `pathFilename` and create missing parent directories.

	(AI generated docstring)

	This function creates the parent directory tree and delegates writing to
	`hunterMakesPy.kitFilesystem.writeStringToHere`. Existing contents are replaced.

	Parameters
	----------
	contents : str
		Text to write.
	pathFilename : Path
		Destination file.

	Returns
	-------
	pathFilenameWritten : Path
		The supplied path after writing completes.
	"""
	writeStringToHere(contents, pathFilename)
	return pathFilename

def writeTriangle(triangle: 形Triangle, pathFilename: Path, *, append: bool = False) -> Path:
	"""Save numbered integer groups from `triangle` to a CSV file.

	(AI generated docstring)

	You can use this function to persist a triangle for later loading with `readTriangle`. This
	function writes the rows to `pathFilename` and returns `pathFilename` after closing the file.

	CSV Layout
	----------
	Each record contains the row number followed by that row's cells, without a header. Records
	appear in ascending row-number order. Rows retain their supplied cell order, and an empty row
	contains only the row number.

	The file uses UTF-8 and the default `csv.writer` dialect. `iterableToCSV` creates
	missing parent directories and replaces existing contents unless `append=True`. An empty
	`triangle` produces an empty file when replacing, or appends no records when appending.
	Row lengths are not validated.

	Parameters
	----------
	triangle : 形Triangle
		Row numbers mapped to the cells of each row.
	pathFilename : Path
		Destination file. Existing contents are overwritten unless `append=True`.
	append : bool = False
		Append numbered rows when `True`.

	Returns
	-------
	pathFilenameWritten : Path
		The supplied `pathFilename` after writing completes.

	Writing Failures
	----------------
	This function propagates `OSError` if creating parent directories or opening or writing the
	file fails.

	Examples
	--------
	The writer in `easyRun/reduceArches.py` saves accumulated groups using its existing `triangle`
	and destination directory `pathWrite`.

		```python
		from mapFolding.kitFilesystem import makePathFilename, writeTriangle

		writeTriangle(triangle, makePathFilename(pathWrite, 'A287548ADDENDUM', suffix='.csv'))
		```
	"""
	return iterableToCSV(map(lambda n: (n, *triangle[n]), sorted(triangle)), pathFilename, append=append)

#======== Read =====================================================================================

def directoryEmpty吗(pathDirectory: Path) -> bool:
	"""Test whether `pathDirectory` is a directory that holds nothing.

	(AI generated docstring)

	Parameters
	----------
	pathDirectory : Path
		Path to test. An absent path, or a path that is not a directory, is not an empty directory.

	Returns
	-------
	empty : bool
		`True` when `pathDirectory` is a directory with no entries.
	"""
	return pathDirectory.is_dir() and next(pathDirectory.iterdir(), None) is None

def filterPathAbsent[形Item](boxOfItem: Iterable[形Item], makePathFilenameOfItem: Callable[[形Item], Path]) -> tuple[形Item, ...]:
	"""Select the items in `boxOfItem` whose file is absent.

	(AI generated docstring)

	You can use this function to find the work that remains when each item has a file that records
	it. The caller owns the knowledge of where each file belongs; this function only tests existence.

	Parameters
	----------
	boxOfItem : Iterable[形Item]
		Items to test, in the order to preserve.
	makePathFilenameOfItem : Callable[[形Item], Path]
		Makes the path of the file that each item should have.

	Returns
	-------
	boxOfItemAbsent : tuple[形Item, ...]
		The items whose file does not exist, in the supplied order.
	"""
	return (*filterfalse(compose(Path.exists, makePathFilenameOfItem), boxOfItem),)

def getDataFrameFoldings(state: StateElimination) -> DataFrame:
	"""Load bundled array-folding data for the dimension count in `state`.

	(AI generated docstring)

	You can use this function to obtain sample data for an elimination state. This function resolves
	the standard sample-data path with `makePathFilenameArrayFoldings` and loads the file with
	`readDataFrame`. Loading errors propagate to the caller.

	Parameters
	----------
	state : StateElimination
		State providing `state.totalDimensions`.

	Returns
	-------
	dataframeFoldings : DataFrame
		Sample data as a pandas dataframe.

	See Also
	--------
	`readDataFrame`
		Load a dataframe from an explicitly chosen file.
	"""
	return readDataFrame(makePathFilenameArrayFoldings(state.totalDimensions))

def readAlbum(pathFilename: Path) -> tuple[Folding, ...]:
	"""Load all foldings from `pathFilename` into a tuple.

	(AI generated docstring)

	You can use this function to read an album saved by `writeAlbum`. This function converts each
	nonempty CSV record to a tuple of integers and loads every record into memory.

	Parameters
	----------
	pathFilename : Path
		UTF-8 album file without a header.

	Returns
	-------
	album : tuple[Folding, ...]
		Foldings in file order. An empty file returns an empty tuple.

	See Also
	--------
	`streamAlbum`
		Iterate over folding records as the file is read.
	"""
	return tuple(streamAlbum(pathFilename))

def readDataFrame(pathFilename: PathLike[str]) -> DataFrame:
	"""Load serialized data from `pathFilename` as a dataframe.

	(AI generated docstring)

	You can use this function to load stored folding data into a pandas dataframe.
	This function reads the file with `pandas.read_pickle` and passes the loaded object to the
	dataframe constructor. Loading and construction errors propagate to the caller.

	Parameters
	----------
	pathFilename : PathLike[str]
		File containing data serialized for the pickle reader.

	Returns
	-------
	dataframeFoldings : DataFrame
		Dataframe constructed from the loaded object.

	See Also
	--------
	`getDataFrameFoldings`
		Load sample data using the dimension count in an elimination state.
	"""
	#ruff: ignore[import-outside-top-level] #=Sin= `pandas` is optional.
	import pandas
	#ruff: ignore[suspicious-pickle-usage]
	return pandas.DataFrame(pandas.read_pickle(pathFilename))

def readDiagonal(pathFilename: Path, 次diagonal: int) -> dict[int, int]:
	"""Read diagonal `次diagonal` from three-field integer CSV records.

	(AI generated docstring)

	You can use this function to load counts saved by `writeDiagonal`. Each nonempty record
	contains a group key, a diagonal offset, and a value. This function selects records with the
	requested offset and returns the values in ascending group-key order.

	Parameters
	----------
	pathFilename : Path
		UTF-8 CSV file with three integer fields per nonempty record and no header.
	次diagonal : int
		Diagonal offset to select. This function does not validate the offset range.

	Returns
	-------
	lookupDiagonal : dict[int, int]
		Selected values keyed by group number, or an empty dictionary when no record matches.

	Raises
	------
	ValueError
		If any nonempty record has a field count other than three, a field cannot be parsed as
		an integer, or selected records repeat a group key. Malformed unselected records also fail.

	See Also
	--------
	`writeDiagonal`
		Save a diagonal in the three-field format accepted by this reader.
	"""
	#=SIN= Intermediate tuple: duplicate-row validation needs the selected record count after dictionary construction.
	boxOfBoxes: tuple[tuple[int, ...], ...] = tuple(streamCSVintegers(pathFilename))
	if not all(map(lambda boxOfIntegers: len(boxOfIntegers) == 3, boxOfBoxes)):
		message: str = 'I received a diagonal CSV entry without exactly three integers: a group key, a diagonal offset, and an integer.'
		raise ValueError(message)
	boxOfBoxes = tuple(filter(lambda boxOfIntegers: boxOfIntegers[1] == 次diagonal, boxOfBoxes))
	lookupDiagonal: dict[int, int] = dict(map(itemgetter(0, 2), boxOfBoxes))
	if len(lookupDiagonal) != len(boxOfBoxes):
		message = f"I received duplicate group keys for `{次diagonal = }`."
		raise ValueError(message)
	return dict(sorted(lookupDiagonal.items()))

def readText(pathFilename: Path, *, default: str | None = None) -> str:
	"""Read the contents of `pathFilename` as UTF-8 text.

	(AI generated docstring)

	You can use this function to load a text file into one string. `default` supplies a value
	when the file is absent. Other file-access and decoding errors propagate to the caller.

	Parameters
	----------
	pathFilename : Path
		Text file to read.
	default : str | None = None
		Return this text when the file is absent; `None` propagates `FileNotFoundError`.

	Returns
	-------
	contents : str
		Decoded file contents.

	Examples
	--------
	`mapFolding.oeis.updateValuesKnown` reads an existing b-file or starts with empty contents.

		```python
		contents = readText(pathFilename, default='')
		```
	"""
	try:
		return pathFilename.read_text(encoding='utf-8')
	except FileNotFoundError:
		if default is None:
			# raise from for context?
			raise
		return default

def readTriangle(pathFilename: Path) -> dict[int, tuple[int, ...]]:
	"""Load numbered integer groups from a triangle CSV file.

	(AI generated docstring)

	You can use this function to load groups previously saved by `writeTriangle`. This function
	streams the records from `pathFilename` and returns a dictionary mapping group keys to tuples
	of values.

	CSV Layout
	----------
	The file must contain UTF-8 text with no header. Each CSV record begins with an integer group
	number followed by integer values. `streamCSVintegers` ignores empty
	records and preserves the supplied group order. A record containing only a group key produces an
	empty tuple. Repeated group keys keep the last values at the first occurrence's dictionary
	position [1]. An empty file produces an empty dictionary. Group lengths and consecutive numbering
	are not validated.

	Parameters
	----------
	pathFilename : Path
		Triangle file to read.

	Returns
	-------
	triangle : dict[int, tuple[int, ...]]
		Group numbers mapped to all values after each group key.

	Reading Failures
	----------------
	This function propagates `OSError` if opening or reading `pathFilename` fails, and
	`UnicodeDecodeError` if the file does not contain valid UTF-8 text. A field that cannot be
	converted to an integer, including a header or empty field, propagates `ValueError` from
	the parser.

	References
	----------
	[1] Python dictionary insertion order.
		https://docs.python.org/3/library/stdtypes.html#mapping-types-dict
	"""
	return dict(map(itemgetter(0, slice(oneIndexed, None)), streamCSVintegers(pathFilename)))

#======== Stream ===================================================================================

def streamAlbum(pathFilename: Path) -> Iterable[Folding]:
	"""Yield foldings from `pathFilename` as the records are read.

	(AI generated docstring)

	You can use this function to process an album saved by `writeAlbum` without loading all
	records into memory. Each nonempty CSV record becomes a tuple of integers.

	Parameters
	----------
	pathFilename : Path
		UTF-8 album file without a header.

	Yields
	------
	folding : Folding
		One folding in file order.

	See Also
	--------
	`readAlbum`
		Load all folding records into a tuple.

	Open File Lifetime
	------------------
	The file is opened when iteration starts and remains open until the generator finishes or is
	closed. Retain and close the generator if iteration stops before exhausting the file.
	"""
	yield from streamCSVintegers(pathFilename)

def streamCSV(pathFilename: Path) -> Iterable[list[str]]:
	"""Yield nonempty CSV records from `pathFilename` as lists of strings.

	(AI generated docstring)

	This function reads UTF-8 records using the default Python `csv.reader` dialect. Empty
	records are skipped; records containing empty fields are retained. Headers and comments
	receive no special treatment.

	Parameters
	----------
	pathFilename : Path
		CSV file to read.

	Yields
	------
	boxOfStrings : list[str]
		One nonempty record in file order, preserving each field as parsed text.

	Open File Lifetime
	------------------
	The file opens when iteration begins and remains open until the generator finishes or is
	closed. Close the generator if iteration ends before the file is exhausted.
	"""
	with pathFilename.open(encoding='utf-8', mode='r', newline='') as streamRead:
		yield from filter(bool, csv_reader(streamRead))

def streamCSVintegers(pathFilename: Path) -> Iterable[tuple[int, ...]]:
	"""Yield nonempty CSV records from `pathFilename` as integer tuples.

	(AI generated docstring)

	This function converts every field read by `streamCSV` using `int`. Headers, comments,
	and empty fields are not skipped and must be absent for conversion to succeed.

	Parameters
	----------
	pathFilename : Path
		UTF-8 CSV file containing integer fields.

	Yields
	------
	boxOfIntegers : tuple[int, ...]
		One nonempty record in file order.

	See Also
	--------
	`streamCSV`
		Read parsed field strings without converting the fields to integers.
	"""
	yield from map(lambda boxOfStrings: tuple(map(int, boxOfStrings)), streamCSV(pathFilename))
