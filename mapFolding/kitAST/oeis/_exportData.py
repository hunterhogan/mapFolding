"""Supply the settings and documentation of the modules that mapFolding exports to `oeis_tools`.

(AI generated docstring)

`mapFolding.kitAST.oeis._exportFunctions` transforms functions and tests of mapFolding into modules of the receiving package. Every
name, path, type, and description that the transformations use is here. An `ExportModule` describes one module and its tests.

The receiving package documents each function for its own users, so the documentation belongs to the export, not to the source
functions. Its descriptions have one line for each paragraph, and `_exportFunctions` wraps them. If several parameters mean the same
thing, they share one `aDocument`. A name that ends in `HARDCODED` has text copied from the receiving package.

Contents
--------
Classes
	aDocument
		Text of one part of a docstring.
	Docstring
		Data to make a docstring.
	ExportModule
		Sources, documentation, and location of one exported module and its tests.
Variables
	defaultExport
		Access identifier and output defaults for the exports.
	exportOeisdata
		Read published terms from a copy of the oeisdata repository.
	exportTerms
		Keep a local store of terms.
	exportTriangles
		Add functions, and terms that the caller supplies, to the triangles.
	lookupIdentifiersExport
		Identifier in the receiving package of each source identifier that snake case does not translate.
	lookupTypesExport
		Type in the receiving package of each source type that the receiving package lacks.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from mapFolding.kitAST.theSSOT import default
from pathlib import PurePosixPath
from typing import Final, TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Mapping
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.theTypes import Default

@dataclass(slots=True)
class aDocument:
	"""Text of one part of a docstring."""

	description: str
	"""The text. Each line is a paragraph, which `_exportFunctions` wraps."""
	subtitle: str = ''
	"""In an entry of `Parameters` or `Returns`, the type that follows the identifier and the colon."""

@dataclass(slots=True)
class Docstring:
	"""Data to make a docstring, one field for each part, in the order of the docstring."""

	summary: aDocument
	introduction: aDocument | None = None
	Parameters: Mapping[str, aDocument] = field(default_factory=dict[str, aDocument])
	Returns: Mapping[str, aDocument] = field(default_factory=dict[str, aDocument])
	Raises: Mapping[str, aDocument] = field(default_factory=dict[str, aDocument])

@dataclass(slots=True)
class ExportModule:
	"""Sources, documentation, and location of one exported module and its tests.

	If the receiving package already has the module, or its tests, the export adds to the file. Otherwise, the export makes the file.
	"""

	名Module: str
	"""Module in the receiving package. The module of its tests has the prefix `test_`."""
	lookupCallables: Mapping[identifierDotAttribute, tuple[str, ...]]
	"""Source module mapped to the functions to export, in the order of the export."""
	lookupTests: Mapping[identifierDotAttribute, tuple[str, ...]]
	"""Source module mapped to the fixtures and tests to export, in the order of the export."""
	documentModule: Docstring
	"""Documentation of a new module."""
	documentTests: Docstring
	"""Documentation of a new module of tests."""
	名CallableAbove: str = ''
	"""Function in an existing module that the exported functions follow."""
	名TestAbove: str = ''
	"""Test in an existing module that the exported tests follow."""

#======== HARDCODED: text copied from `oeis_tools` ==============================================

headerHARDCODED: Final[str] = """\
# SPDX-License-Identifier: MIT
# Organization: MathOpenTools
# Copyright (c) 2026 Hunter Hogan

"""
IDinvalidHARDCODED = aDocument('If the ID is invalid.')
oeis_idHARDCODED = aDocument("A valid OEIS ID, e.g., 'A000001'.", 'str')
offsetHARDCODED = aDocument('Index of the first term in the b-file.', 'int')
row_lengthHARDCODED = aDocument('Number of cells in a complete row given its number.', 'Callable[[int], int]')
row_startHARDCODED = aDocument('First row number.', 'int')
triangleHARDCODED = aDocument('Complete rows or prefixes keyed by row number.', 'Mapping[int, Sequence[int]]')

#======== Descriptions that several functions share =============================================

contents_bfile = aDocument("Text of a b-file, with one 'n a(n)' per line.", 'str')
entry = aDocument('Entry in the internal format of the OEIS.', 'str')
path_bfile = aDocument('Location of the b-file.', 'Path')
path_oeisdata = aDocument('Root of a copy of the oeisdata repository.', 'Path')
path_terms = aDocument('Root of the store.', 'Path')
sequence = aDocument('Terms keyed by their index.', 'Mapping[int, int]')
terms = aDocument(sequence.description, 'dict[int, int]')

lookupLayout: dict[str, aDocument] = {'row_length': row_lengthHARDCODED, 'row_start': row_startHARDCODED, 'offset': offsetHARDCODED}

documentTermsSupplied = aDocument('Terms keyed by b-file index. By default, the downloaded ones.', 'Mapping[int, int] or None')
"""Entry of the parameter that `_exportFunctions.addParameterTerms` adds to existing functions."""

lookupDocstrings: Final[dict[str, Docstring]] = {
	'flatten_triangle': Docstring(
		aDocument('Key each cell of a triangle by its b-file index.')
		, aDocument('It is the inverse of `make_triangle`. A missing row or cell leaves a gap in the indices.')
		, {'triangle': triangleHARDCODED, **lookupLayout}
		, {'sequence': aDocument(sequence.description, 'dict[int, int]')})
	, 'format_bfile': Docstring(
		aDocument('Format terms as the text of a b-file, in index order.')
		, Parameters={'sequence': sequence}
		, Returns={'contents': contents_bfile})
	, 'locate_index': Docstring(
		aDocument('Locate the row and column of a b-file index.')
		, Parameters={'index': aDocument('Index of a term, at least `offset`.', 'int'), **lookupLayout}
		, Returns={'row_and_column': aDocument('Row number, and column counted from 0.', 'tuple[int, int]')})
	, 'locate_row': Docstring(
		aDocument('Locate the b-file indices of a complete row.')
		, Parameters={'n': aDocument('Row number, at least `row_start`.', 'int'), **lookupLayout}
		, Returns={'indices': aDocument('One index for each cell of the row.', 'range')})
	, 'make_path_bfile': Docstring(
		aDocument('Locate a b-file in a store or a copy of oeisdata.')
		, Parameters={'oeis_id': oeis_idHARDCODED, 'path_oeisdata': aDocument('Root of the store, or of the copy.', 'Path')}
		, Returns={'path_filename': aDocument("Location, e.g., 'files/A000/b000001.txt' below the root.", 'Path')}
		, Raises={'ValueError': IDinvalidHARDCODED})
	, '_make_path_entry': Docstring(aDocument("Locate an entry, e.g., 'seq/A000/A000001.seq'."))
	, 'parse_bfile': Docstring(
		aDocument('Read the terms in the text of a b-file.')
		, aDocument('Blank lines and comments, which start with "#", are ignored. If an index is repeated, its last value is used.')
		, {'contents': contents_bfile}
		, {'terms': terms}
		, {'ValueError': aDocument("If a line is not 'n a(n)'.")})
	, 'parse_entry': Docstring(
		aDocument('Read the lines of an entry that have one of the tags.')
		, Parameters={'entry': entry, 'tags': aDocument("Letters of the tags, e.g., 'STU' for %S, %T and %U.", 'str')}
		, Returns={'lines': aDocument('Content of each line, without the tag and the ID.', 'list[str]')})
	, 'parse_entry_terms': Docstring(
		aDocument('Read the terms in the %S, %T and %U lines of an entry.')
		, Parameters={'entry': entry}
		, Returns={'terms': terms})
	, 'parse_offset': Docstring(
		aDocument('Read the index of the first term in an entry.')
		, Parameters={'entry': entry}
		, Returns={'offset': aDocument('First number of the %O line.', 'int')})
	, 'path_terms': Docstring(aDocument('Keep a b-file with the text `request.param`, unless it is None.'))
	, 'read_terms': Docstring(
		aDocument('Read the terms of a sequence from the store.')
		, Parameters={'oeis_id': oeis_idHARDCODED, 'path_terms': path_terms}
		, Returns={'terms': aDocument('Terms keyed by their index, or empty without a b-file.', terms.subtitle)}
		, Raises={'ValueError': aDocument('If the ID or a line of the b-file is invalid.')})
	, 'read_terms_published': Docstring(
		aDocument('Read the terms of a sequence from a copy of oeisdata.')
		, aDocument('The terms come from the b-file. If the copy has no b-file, they come from the entry.')
		, {'oeis_id': oeis_idHARDCODED, 'path_oeisdata': path_oeisdata}
		, {'terms': terms}
		, {'ValueError': IDinvalidHARDCODED, 'FileNotFoundError': aDocument('If the copy has neither the b-file nor the entry.')})
	, '_read_text': Docstring(aDocument('Return the text of a file, or `default` if it is absent.'))
	, 'update_terms': Docstring(
		aDocument('Add terms to the b-file of a sequence in the store.')
		, aDocument('A stored term is never replaced. The file keeps its comments, at the top, and it changes only if a term is new.')
		, {'oeis_id': oeis_idHARDCODED, 'sequence': sequence, 'path_terms': path_terms}
		, {'path_filename': path_bfile}
		, {'ValueError': aDocument('If the ID or a line of the b-file is invalid.')})
}
"""Documentation of each exported function, by its identifier in the receiving package."""

lookupIdentifiersExport: Final[dict[str, str]] = {
	'valuesKnown': 'terms'
	, 'test_getTriangleDiagonal': 'test_get_triangle_diagonal_supplied'
	, 'test_getTriangleCells': 'test_get_triangle_cells_supplied'
	, 'test_getTriangle': 'test_get_triangle_supplied'
	, 'makePathFilename_bFile': 'make_path_bfile'
	, 'makePathFilenameEntry': '_make_path_entry'
	, 'readValuesPublished': 'read_terms_published'
	, 'makeValuesKnown': 'parse_entry_terms'
	, 'readText': '_read_text'
	, 'format_bFile': 'format_bfile'
	, 'parse_bFile': 'parse_bfile'
	, '次diagonal': 'diagonal_index'
	, 'oeisID': 'oeis_id'
	, 'regex': 're'
}
"""Identifier in the receiving package of each source identifier that snake case does not translate.

An identifier that contains one of these, such as `test_parse_bFile`, has the replacement in the same place.
"""

lookupTypesExport: Final[dict[str, str]] = {'OEISid': 'str', '形PurePath': 'Path'}
"""Type in the receiving package of each source type that the receiving package lacks."""

defaultExport: Default = deepcopy(default)
"""Access identifier and output defaults for the exports.

(AI generated docstring)

`filesystem['pathRoot']` is the root of the fork that receives the modules, and `logicalPath['synthetic']` and `logicalPath['tests']` are
the directories in the fork of the modules and their tests. The label `export` names the receiving package, and `exportUtils` its
module that supplies `oeis_bfile`. Each logical path whose label begins with `source` names a module of mapFolding that every export
parses. The function labels that name mapFolding functions are calls that become methods or operators of the standard library.
"""
defaultExport['filesystem']['pathRoot'] = PurePosixPath('/clones/oeis-tools')
defaultExport['function'].update({
	'assertEqualTo': 'assertEqualTo'
	, 'DOTitems': 'DOTitems'
	, 'formatOEISid': 'formatOEISid'
	, 'getTerms': 'get_triangle_terms'
	, 'getTriangle': 'get_triangle'
	, 'getTriangleCells': 'get_triangle_cells'
	, 'getTriangleDiagonal': 'get_triangle_diagonal'
	, 'makePathFilename': 'makePathFilename'
	, 'normalizeID': '_normalize_id'
	, 'readText': 'readText'
	, 'resolve': '_resolve'
	, 'writeText': 'writeText'
})
defaultExport['logicalPath'].update({
	'export': 'oeis_tools'
	, 'exportUtils': 'utils'
	, 'sourceSamplesTriangles': 'tests.dataSamples.triangles'
	, 'sourceTypes': 'theTypes'
	, 'synthetic': 'src.oeis_tools'
	, 'tests': 'tests'
})
defaultExport['variable'].update({
	'markerAI': '\n\n\t(AI generated docstring)'
	, 'oeisID': 'oeis_id'
	, 'terms': 'terms'
	, 'valuesKnown': 'valuesKnown'
})

exportTriangles = ExportModule('triangles'
	, {'mapFolding.dataStructures': ('locateRow', 'locateIndex', 'flattenTriangle')}
	, {'mapFolding.tests.test_dataStructures': ('test_locateRow', 'test_locateIndex', 'test_flattenTriangle')
		, 'mapFolding.tests.test_oeis': ('test_getTriangle', 'test_getTriangleDiagonal', 'test_getTriangleCells')}
	, Docstring(aDocument('Read OEIS b-files by row, diagonal, or cell.'))
	, Docstring(aDocument('Test triangle helpers and lookups with offline b-files.'))
	, 名CallableAbove='make_lookup_diagonal'
	, 名TestAbove='test_get_triangle_cells'
)
"""Add functions, and terms that the caller supplies, to the triangles."""

exportTerms = ExportModule('terms'
	, {'mapFolding.oeis._beDRY': ('format_bFile', 'parse_bFile')
		, 'mapFolding.kitFilesystem': ('readText',)
		, 'mapFolding.oeis._kitFilesystem': ('makePathFilename_bFile', 'readTerms', 'updateTerms')}
	, {'mapFolding.tests.conftest': ('pathTerms',)
		, 'mapFolding.tests.test_oeis': ('test_format_bFile', 'test_parse_bFile', 'test_parse_bFileError', 'test_makePathFilename_bFile'
			, 'test_makePathFilename_bFileError', 'test_readTerms', 'test_updateTerms', 'test_updateTermsEmpty')}
	, Docstring(
		aDocument('Keep a local store of the known terms of OEIS sequences.')
		, aDocument('The store is a directory of b-files with the layout of the oeisdata repository, so the same functions read a copy of that repository. Nothing here uses the network.'))
	, Docstring(aDocument('Test the local store of terms in temporary directories.'))
)
"""Keep a local store of terms."""

exportOeisdata = ExportModule('oeisdata'
	, {'mapFolding.oeis._beDRY': ('parseEntry', 'parseOffset', 'makeValuesKnown')
		, 'mapFolding.oeis._kitFilesystem': ('makePathFilenameEntry', 'readValuesPublished')}
	, {'mapFolding.tests.conftest': ('pathTerms',)
		, 'mapFolding.tests.test_oeis': ('test_parseEntry', 'test_makeValuesKnown', 'test_readValuesPublished')}
	, Docstring(
		aDocument('Read published terms from a copy of the oeisdata repository.')
		, aDocument('The OEIS publishes its entries and b-files at https://github.com/oeis/oeisdata. These functions read a local copy of that repository, or of a part of it. Nothing here uses the network.'))
	, Docstring(aDocument('Test reading a small copy of the oeisdata repository.'))
)
"""Read published terms from a copy of the oeisdata repository."""

boxOfExports: tuple[ExportModule, ...] = (exportTriangles, exportTerms, exportOeisdata)
"""Every export. An exported module can import the functions of the others."""
