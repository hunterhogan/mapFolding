"""Settings of the modules that mapFolding exports to `oeis_tools`.

(AI generated docstring)

`mapFolding.kitAST.oeis._exportFunctions` transforms functions and tests of mapFolding into modules of the receiving package. Every name,
path, type, format, and description that it uses is here. Each `RecipeExport` describes one module.

The receiving package documents each function for its own users, so the documentation belongs to the export, not to the source functions.
If several parameters mean the same thing, they share one `aDocument`. A name that ends in `HARDCODED` has text copied from the receiving
package.

Contents
--------
Classes
	RecipeExport
		Sources, documentation, and location of one exported module.
Variables
	boxOfRecipes
		Every recipe, in the order that the receiving package needs them.
	defaultExport
		Access identifier and output defaults for the exports.
	formatBlack
		Settings for Black, which only wraps long strings.
	formatPython
		Settings for `hunterMakesPy.writePython`.
	lookupIdentifiersExport
		Identifier in the receiving package of each source identifier that snake case does not translate.
	lookupTypesExport
		Type in the receiving package of each source type that the receiving package lacks.
	settingsExport
		Settings of the receiving package for the docstring system of `astToolFactory`.
"""
from __future__ import annotations

from astToolFactory import ManufacturedPackageSettings
from astToolFactory.documentation import aDocument, Docstring
from black.mode import Mode, Preview
from copy import deepcopy
from dataclasses import dataclass, field
from mapFolding.kitAST.theSSOT import default
from pathlib import Path, PurePosixPath
from typing import Final, TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Mapping
	from hunterMakesPy import identifierDotAttribute, Parameters_writePython
	from mapFolding.theTypes import Default

#======== The receiving package =================================================================

settingsExport = ManufacturedPackageSettings('oeis_tools', Path('/clones/oeis-tools/src/oeis_tools')
	, docstringAIgenerated='', docstringIndentation='    ', docstringWidth=72)
"""Settings of the receiving package for the docstring system of `astToolFactory`."""

formatPython: Final[Parameters_writePython] = {
	'settings_isort': {'known_first_party': ['oeis_tools'], 'line_length': 79, 'profile': 'black', 'split_on_trailing_comma': False},
	'settings_ruff': (),
	'settings_ruffCheck': (),
}
"""Settings for `hunterMakesPy.writePython`. Ruff reads the `pyproject.toml` of the receiving package, because its settings are empty."""

formatBlack: Final[Mode] = Mode(line_length=79, preview=True, enabled_features={Preview.string_processing})
"""Settings for Black, which only wraps long strings.

An AST has one string where the source had several parts in parentheses, and neither Ruff nor isort divides a string.
"""

headerHARDCODED: Final[str] = """\
# SPDX-License-Identifier: MIT
# Organization: MathOpenTools
# Copyright (c) 2026 Hunter Hogan

"""

defaultExport: Default = deepcopy(default)
"""Access identifier and output defaults for the exports.

(AI generated docstring)

`filesystem['pathRoot']` is the root of the repository that receives the modules. The function labels `get_triangle` and so forth name
functions of the receiving package that gain the parameter `variable['terms']`. The other function labels name mapFolding functions
whose calls become methods, operators, or statements of plain Python. Each logical path whose label begins with `source` names a module of
mapFolding that every export parses.
"""
defaultExport['filesystem']['pathRoot'] = PurePosixPath('/clones/oeis-tools')
defaultExport['function'].update({
	'assertEqualTo': 'assertEqualTo'
	, 'DOTitems': 'DOTitems'
	, 'formatOEISid': 'formatOEISid'
	, 'get_triangle': 'get_triangle'
	, 'get_triangle_cells': 'get_triangle_cells'
	, 'get_triangle_diagonal': 'get_triangle_diagonal'
	, 'get_triangle_terms': 'get_triangle_terms'
	, 'getTriangle': 'getTriangle'
	, 'getTriangleCells': 'getTriangleCells'
	, 'getTriangleDiagonal': 'getTriangleDiagonal'
	, 'makePathFilename': 'makePathFilename'
	, 'normalizeID': '_normalize_id'
	, 'readText': 'readText'
	, 'resolve': '_resolve'
	, 'writeText': 'writeText'
})
defaultExport['logicalPath'].update({
	'export': 'oeis_tools'
	, 'sourceSamples': 'tests.dataSamples.triangles'
	, 'sourceTypes': 'theTypes'
})
defaultExport['variable'].update({
	'oeis_id': 'oeis_id'
	, 'terms': 'terms'
	, 'valuesKnown': 'valuesKnown'
})

#======== Identifiers and types =================================================================

lookupIdentifiersExport: Final[dict[str, str]] = {
	'format_bFile': 'format_bfile',
	'makePathFilename_bFile': 'make_path_bfile',
	'makePathFilenameEntry': 'make_path_entry',
	'makeValuesKnown': 'parse_entry_terms',
	'oeisID': 'oeis_id',
	'parse_bFile': 'parse_bfile',
	'readText': '_read_text',
	'readValuesPublished': 'read_terms_published',
	'regex': 're',
	'test_format_bFile': 'test_format_bfile',
	'test_getTriangle': 'test_get_triangle_supplied',
	'test_getTriangleCells': 'test_get_triangle_cells_supplied',
	'test_getTriangleDiagonal': 'test_get_triangle_diagonal_supplied',
	'test_makePathFilename_bFile': 'test_make_path_bfile',
	'test_makePathFilename_bFileError': 'test_make_path_bfile_error',
	'test_makeValuesKnown': 'test_parse_entry_terms',
	'test_parse_bFile': 'test_parse_bfile',
	'test_parse_bFileError': 'test_parse_bfile_error',
	'test_readValuesPublished': 'test_read_terms_published',
	'valuesKnown': 'terms',
	'次diagonal': 'diagonal_index',
}
"""Identifier in the receiving package of each source identifier that snake case does not translate."""

lookupTypesExport: Final[dict[str, str]] = {'OEISid': 'str', '形PurePath': 'Path'}
"""Type in the receiving package of each source type that the receiving package lacks."""

lookupImportsTyping: Final[dict[identifierDotAttribute, tuple[str, ...]]] = {'collections.abc': ('Mapping', 'Sequence'), 'pathlib': ('Path',)}
"""Module mapped to the types that the replacements of source types use."""

#======== Descriptions copied from `oeis_tools` =================================================

diagonal_indexHARDCODED = aDocument('Distance from the end of a complete row, starting at 1.', 'int')
IDinvalidHARDCODED = aDocument('If the ID is invalid.')
layoutHARDCODED = aDocument('Layout of the triangle. By default, the registered one.', 'TriangleLayout or None')
oeis_idHARDCODED = aDocument("A valid OEIS ID, e.g., 'A000001'.", 'str')
oeis_idTriangleHARDCODED = aDocument('Triangle ID, ignoring case and outer spaces.', 'str')
offsetHARDCODED = aDocument('Index of the first term in the b-file.', 'int')
row_lengthHARDCODED = aDocument('Number of cells in a complete row given its number.', 'Callable[[int], int]')
row_startHARDCODED = aDocument('First row number.', 'int')
triangleHARDCODED = aDocument('Complete rows or prefixes keyed by row number.', 'Mapping[int, Sequence[int]]')

#======== Descriptions that several functions share =============================================

contents = aDocument("Text of a b-file, with one 'n a(n)' per line.", 'str')
entry = aDocument('Entry in the internal format of the OEIS.', 'str')
oeisdata = aDocument('Root of a copy of the oeisdata repository.', 'Path')
path_filename = aDocument('Location of the b-file.', 'Path')
path_terms = aDocument('Root of the store.', 'Path')
sequence = aDocument('Terms keyed by their index.', 'Mapping[int, int]')
terms = aDocument(sequence.description, 'dict[int, int]')
termsInvalid = aDocument('If the ID or a line of the b-file is invalid.')
termsSupplied = aDocument('Known terms keyed by their index, which can have gaps. By default, those of the downloaded b-file.', 'Mapping[int, int] or None')

lookupLayout: Final[dict[str, aDocument]] = {'row_length': row_lengthHARDCODED, 'row_start': row_startHARDCODED, 'offset': offsetHARDCODED}

#======== Recipes ===============================================================================

@dataclass(slots=True)
class RecipeExport:
	"""Sources, documentation, and location of one exported module."""

	名Module: str
	logicalPathInfix: identifierDotAttribute
	"""Directory of the module, relative to the root of the repository that receives the module."""
	lookupCallables: Mapping[identifierDotAttribute, tuple[str, ...]]
	"""Source module mapped to the functions to export, in the order of the export."""
	lookupImports: Mapping[identifierDotAttribute, tuple[str, ...]]
	"""Module of the receiving package mapped to the objects that the exported functions import from it."""
	boxOfDocstrings: tuple[Docstring, ...] = ()
	"""Documentation of functions in the module, by the identifiers of the receiving package."""
	document: Docstring | None = None
	"""Documentation of a new module. If the receiving package already has the module, `None`."""

boxOfRecipes: Final[tuple[RecipeExport, ...]] = (
	RecipeExport('triangles', 'src.oeis_tools'
		, {'mapFolding.dataStructures': ('locateRow', 'locateIndex', 'flattenTriangle')}
		, {}
		, (
			Docstring('_resolve', aDocument('Return the layout and the terms, checking a b-file offset.'))
			, Docstring('flatten_triangle'
				, aDocument('Key each cell of a triangle by its b-file index.')
				, aDocument('It is the inverse of `make_triangle`. A missing row or cell leaves a gap in the indices.')
				, {'triangle': triangleHARDCODED, **lookupLayout}
				, {'sequence': terms})
			, Docstring('get_triangle'
				, aDocument('Group consecutive b-file terms into triangle rows.')
				, Parameters={'oeis_id': oeis_idTriangleHARDCODED, 'layout': layoutHARDCODED, 'terms': termsSupplied}
				, Returns={'triangle': aDocument('Rows up to the first missing index, starting at the OEIS offset. The last row can be partial.', 'dict[int, list[int]]')}
				, Raises={'ValueError': aDocument('If the ID is invalid, the triangle is not registered and has no `layout`, or the b-file starts at another offset.')})
			, Docstring('get_triangle_cells'
				, aDocument('Index known b-file terms by row and column.')
				, Parameters={'oeis_id': oeis_idTriangleHARDCODED, 'layout': layoutHARDCODED, 'terms': termsSupplied}
				, Returns={'cells': aDocument('Known values keyed by the OEIS coordinates `(n, k)`. Gaps in the b-file leave the other keys unchanged.'
					, 'dict[tuple[int, int], int]')}
				, Raises={'ValueError': aDocument('As in `get_triangle`.')})
			, Docstring('get_triangle_diagonal'
				, aDocument("Select a diagonal from the triangle's known rows.")
				, Parameters={'oeis_id': oeis_idTriangleHARDCODED, 'diagonal_index': diagonal_indexHARDCODED, 'layout': layoutHARDCODED, 'terms': termsSupplied}
				, Returns={'diagonal': aDocument('Known cells by row, including the last partial row when it contains the selected cell.', 'dict[int, int]')}
				, Raises={'ValueError': aDocument('As in `get_triangle`.')})
			, Docstring('locate_index'
				, aDocument('Locate the row and column of a b-file index.')
				, Parameters={'index': aDocument('Index of a term, at least `offset`.', 'int'), **lookupLayout}
				, Returns={'row_and_column': aDocument('Row number, and column counted from 0.', 'tuple[int, int]')})
			, Docstring('locate_row'
				, aDocument('Locate the b-file indices of a complete row.')
				, Parameters={'n': aDocument('Row number, at least `row_start`.', 'int'), **lookupLayout}
				, Returns={'indices': aDocument('One index for each cell of the row.', 'range')})
		))
	, RecipeExport('test_triangles', 'tests'
		, {'mapFolding.tests.test_dataStructures': ('test_locateRow', 'test_locateIndex', 'test_flattenTriangle')
			, 'mapFolding.tests.test_oeis': ('test_getTriangle', 'test_getTriangleDiagonal', 'test_getTriangleCells')}
		, {'oeis_tools.triangles': ('flatten_triangle', 'locate_index', 'locate_row')}
		, (
			Docstring('test_get_triangle_supplied', aDocument('Fill rows from the offset through the first gap.'))
			, Docstring('test_get_triangle_cells_supplied', aDocument('Keep cell coordinates across missing indices.'))
			, Docstring('test_get_triangle_diagonal_supplied', aDocument("Select A400429's diagonal j from the supplied terms."))
		))
	, RecipeExport('terms', 'src.oeis_tools'
		, {'mapFolding.oeis._beDRY': ('format_bFile', 'parse_bFile')
			, 'mapFolding.kitFilesystem': ('readText',)
			, 'mapFolding.oeis._kitFilesystem': ('makePathFilename_bFile', 'readTerms', 'updateTerms')}
		, {'.utils': ('oeis_bfile',)}
		, (
			Docstring('_read_text', aDocument('Return the text of a file, or `default` if it is absent.'))
			, Docstring('format_bfile'
				, aDocument('Format terms as the text of a b-file, in index order.')
				, Parameters={'sequence': sequence}
				, Returns={'contents': contents})
			, Docstring('make_path_bfile'
				, aDocument('Locate a b-file in a store or a copy of oeisdata.')
				, Parameters={'oeis_id': oeis_idHARDCODED, 'path_oeisdata': aDocument('Root of the store, or of the copy.', 'Path')}
				, Returns={'path_filename': aDocument("Location, e.g., 'files/A000/b000001.txt' below the root.", 'Path')}
				, Raises={'ValueError': IDinvalidHARDCODED})
			, Docstring('parse_bfile'
				, aDocument('Read the terms in the text of a b-file.')
				, aDocument('Blank lines and comments, which start with "#", are ignored. If an index is repeated, its last value is used.')
				, {'contents': contents}
				, {'terms': terms}
				, Raises={'ValueError': aDocument("If a line is not 'n a(n)'.")})
			, Docstring('read_terms'
				, aDocument('Read the terms of a sequence from the store.')
				, Parameters={'oeis_id': oeis_idHARDCODED, 'path_terms': path_terms}
				, Returns={'terms': aDocument('Terms keyed by their index, or empty without a b-file.', terms.subtitle)}
				, Raises={'ValueError': termsInvalid})
			, Docstring('update_terms'
				, aDocument('Add terms to the b-file of a sequence in the store.')
				, aDocument('A stored term is never replaced. The file keeps its comments, at the top, and it changes only if a term is new.')
				, {'oeis_id': oeis_idHARDCODED, 'sequence': sequence, 'path_terms': path_terms}
				, {'path_filename': path_filename}
				, Raises={'ValueError': termsInvalid})
		)
		, Docstring('oeis_tools.terms'
			, aDocument('Keep a local store of the known terms of OEIS sequences.')
			, aDocument('The store is a directory of b-files with the layout of the oeisdata repository, so the same functions read a copy of that repository. Nothing here uses the network.')))
	, RecipeExport('test_terms', 'tests'
		, {'mapFolding.tests.conftest': ('pathTerms',)
			, 'mapFolding.tests.test_oeis': ('test_format_bFile', 'test_parse_bFile', 'test_parse_bFileError', 'test_makePathFilename_bFile'
				, 'test_makePathFilename_bFileError', 'test_readTerms', 'test_updateTerms', 'test_updateTermsEmpty')}
		, {'oeis_tools.terms': ('format_bfile', 'make_path_bfile', 'parse_bfile', 'read_terms', 'update_terms')}
		, (Docstring('path_terms', aDocument('Store `request.param` as a b-file, unless it is None.')),)
		, Docstring('tests.test_terms', aDocument('Test the local store of terms in temporary directories.')))
	, RecipeExport('oeisdata', 'src.oeis_tools'
		, {'mapFolding.oeis._beDRY': ('parseEntry', 'parseOffset', 'makeValuesKnown')
			, 'mapFolding.oeis._kitFilesystem': ('makePathFilenameEntry', 'readValuesPublished', 'removeTermsPublished')}
		, {'.terms': ('_read_text', 'format_bfile', 'make_path_bfile', 'read_terms')}
		, (
			Docstring('make_path_entry'
				, aDocument('Locate an entry in a copy of oeisdata.')
				, Parameters={'oeis_id': oeis_idHARDCODED, 'path_oeisdata': oeisdata}
				, Returns={'path_filename': aDocument("Location, e.g., 'seq/A000/A000001.seq' below the root.", 'Path')})
			, Docstring('parse_entry'
				, aDocument('Read the lines of an entry that have one of the tags.')
				, Parameters={'entry': entry, 'tags': aDocument("Letters of the tags, e.g., 'STU' for %S, %T and %U.", 'str')}
				, Returns={'lines': aDocument('Content of each line, without the tag and the ID.', 'list[str]')})
			, Docstring('parse_entry_terms'
				, aDocument('Read the terms in the %S, %T and %U lines of an entry.')
				, Parameters={'entry': entry}
				, Returns={'terms': terms})
			, Docstring('parse_offset'
				, aDocument('Read the index of the first term in an entry.')
				, Parameters={'entry': entry}
				, Returns={'offset': aDocument('First number of the %O line.', 'int')})
			, Docstring('read_terms_published'
				, aDocument('Read the terms of a sequence from a copy of oeisdata.')
				, aDocument('The terms come from the b-file. If the copy has no b-file, they come from the entry.')
				, {'oeis_id': oeis_idHARDCODED, 'path_oeisdata': oeisdata}
				, {'terms': terms}
				, Raises={'ValueError': IDinvalidHARDCODED, 'FileNotFoundError': aDocument('If the copy has neither the b-file nor the entry.')})
			, Docstring('remove_terms_published'
				, aDocument('Remove the terms that oeisdata has from the store.')
				, aDocument('A stored term with another value remains. If nothing remains, the b-file is deleted.')
				, {'oeis_id': oeis_idHARDCODED, 'path_oeisdata': oeisdata, 'path_terms': path_terms}
				, {'path_filename': path_filename}
				, Raises={'ValueError': IDinvalidHARDCODED, 'FileNotFoundError': aDocument('As in `read_terms_published`.')})
		)
		, Docstring('oeis_tools.oeisdata'
			, aDocument('Read published terms from a copy of the oeisdata repository.')
			, aDocument('The OEIS publishes its entries and b-files at https://github.com/oeis/oeisdata. These functions read a local copy of that repository, or of a part of it. Nothing here uses the network.')))
	, RecipeExport('test_oeisdata', 'tests'
		, {'mapFolding.tests.conftest': ('pathTerms',)
			, 'mapFolding.tests.test_oeis': ('test_parseEntry', 'test_makeValuesKnown', 'test_readValuesPublished', 'test_removeTermsPublished'
				, 'test_removeTermsPublishedAll')}
		, {'oeis_tools.oeisdata': ('make_path_entry', 'parse_entry', 'parse_entry_terms', 'parse_offset', 'read_terms_published', 'remove_terms_published')
			, 'oeis_tools.terms': ('make_path_bfile',)}
		, (Docstring('path_terms', aDocument('Store `request.param` as a b-file, unless it is None.')),)
		, Docstring('tests.test_oeisdata', aDocument('Test reading a small copy of the oeisdata repository.')))
)
"""Every recipe, in the order that the receiving package needs them: each module is followed by its tests."""
