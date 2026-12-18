from __future__ import annotations

from configparser import ConfigParser, SectionProxy, UNNAMED_SECTION
from functools import partial
from humpy_cytoolz import compose, groupby as toolz_groupby, valmap
from itertools import chain, repeat, starmap
from operator import itemgetter, methodcaller
from typing import cast as ILiterallyPromiseLiteralLiterallyMeansLiteral, LiteralString, TYPE_CHECKING
from Z0Z_tools import DOTitems

if TYPE_CHECKING:
	from collections.abc import Mapping, Sequence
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

def parse_bFile(oeisData: str) -> dict[int, int]:
	parser: ConfigParser = ConfigParser(allow_unnamed_section=True, delimiters=(' ', '\t'), comment_prefixes=('#',)
		, inline_comment_prefixes=('#',), interpolation=None)
	parser.add_section(UNNAMED_SECTION)
	parser.read_file(map(str.strip, oeisData.splitlines()))
	section: SectionProxy = parser[UNNAMED_SECTION]
	return dict(zip(map(int, section), map(int, section.values()), strict=True))

def parseEntry(entry: str) -> dict[str, list[str]]:
	return valmap(compose(list, partial(map, itemgetter(2))), toolz_groupby(itemgetter(0), map(methodcaller('split', None, 2), entry.splitlines())))

def parseOffset(lookupField: Mapping[str, Sequence[str]]) -> int:
	return int(lookupField['%O'][0].partition(',')[0])

def makeValuesKnown(lookupField: Mapping[str, Sequence[str]]) -> dict[int, int]:
	return dict(enumerate(map(int, ''.join(chain.from_iterable(map(lookupField.get, ('%S', '%T', '%U'), repeat(())))).split(',')), parseOffset(lookupField)))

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
	return ''.join(filter(str.isalnum, formatOEISid(name)))
