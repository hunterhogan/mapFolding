"""Read and write the text formats of OEIS: b-files, sequence entries, and names.

(AI generated docstring)

The functions here only change text to values and values to text. `mapFolding.oeis._kitFilesystem` knows where the files are.
"""
from __future__ import annotations

from humpyToolz import DOTitems
from itertools import starmap
from operator import itemgetter, methodcaller
from typing import cast as ILiterallyPromiseLiteralLiterallyMeansLiteral, LiteralString, TYPE_CHECKING
import re as regex

if TYPE_CHECKING:
	from collections.abc import Mapping
	from mapFolding.oeis import OEISid

def format_bFile(sequence: Mapping[int, int]) -> str:
	"""Format `sequence` as b-file records in ascending index order.

	(AI generated docstring)

	You can use this function to prepare integer sequence terms for OEIS b-file storage.
	Each record contains an index, a space, a value, and a newline. No header or comments are added.

	Parameters
	----------
	sequence : Mapping[int, int]
		Sequence indices mapped to integer values.

	Returns
	-------
	contents : str
		Sorted b-file records, or an empty string when no terms are supplied.
	"""
	#=SIN= sorted: b-file records must be written in ascending index order.
	return ''.join(starmap('{} {}\n'.format, sorted(DOTitems(sequence))))

def makeValuesKnown(entry: str) -> dict[int, int]:
	"""I use this function to read the terms in the entry of a sequence that has no b-file.

	(AI generated docstring)

	The `%S`, `%T`, and `%U` lines of `entry` hold the terms in order. The first number of the `%O` line is the index of the first term.
	"""
	return dict(enumerate(map(int, ''.join(parseEntry(entry, 'STU')).split(',')), parseOffset(entry)))

def parse_bFile(contents: str) -> dict[int, int]:
	"""I use this function to read the records of a b-file.

	(AI generated docstring)

	Each record has an index and a value. The function ignores empty lines, and the text of a line after `#`.
	"""
	boxOfRecords: tuple[list[str], ...] = tuple(filter(None, map(str.split, map(itemgetter(0), map(methodcaller('partition', '#'), contents.splitlines())))))
	return dict(zip(map(int, map(itemgetter(0), boxOfRecords)), map(int, map(' '.join, map(itemgetter(slice(1, None)), boxOfRecords))), strict=True))

def parseEntry(entry: str, tags: str) -> list[str]:
	"""I use this function to select lines of a sequence entry by their tags.

	(AI generated docstring)

	Parameters
	----------
	entry : str
		Contents of a `.seq` file. A line looks like `%S A000682 1,1,2,4,10,24`.
	tags : str
		One or more tag letters, such as `'N'` for the name, or `'STU'` for the lines of terms.

	Returns
	-------
	boxOfLines : list[str]
		The text of each selected line after the OEIS ID, in the order of the entry.
	"""
	return regex.findall(rf'^%[{tags}] A\d+ (.*)$', entry, regex.MULTILINE)

def parseOffset(entry: str) -> int:
	"""I use this function to find the index of the first term: the first number of the `%O` line.

	(AI generated docstring)
	"""
	return int(parseEntry(entry, 'O')[0].partition(',')[0])

def formatOEISid(oeisID: str) -> OEISid:
	"""Uppercase an OEIS sequence identifier and strip surrounding whitespace.

	(AI generated docstring)

	You can use this function to standardize an identifier before a sequence lookup. This function
	converts `oeisID` to text, uppercases the text, and removes leading and trailing whitespace.
	This function does not remove internal whitespace or validate the identifier's syntax.

	Parameters
	----------
	oeisID : str
		The OEIS sequence identifier to standardize.

	Returns
	-------
	oeisIDstandardized : OEISid
		Uppercase text with no surrounding whitespace.

	"""
	return ILiterallyPromiseLiteralLiterallyMeansLiteral("LiteralString", str(oeisID).upper().strip())

def formatOEISname(name: str) -> str:
	"""I use this function to find a sequence by its common name, without regard to case, spaces, or punctuation.

	(AI generated docstring)
	"""
	return ''.join(filter(str.isalnum, formatOEISid(name)))
