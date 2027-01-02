from __future__ import annotations

from copy import deepcopy
from mapFolding.kitAST.theSSOT import default
from pathlib import PurePosixPath
from typing import Final, TYPE_CHECKING
from Z0Z_tools import DocstringSettings

if TYPE_CHECKING:
	from hunterMakesPy import Parameters_writePython
	from mapFolding.theTypes import Default

boxOfCallables: Final[tuple[str, ...]] = ('flattenTriangle', 'locateIndex', 'locateRow')

defaultExport: Default = deepcopy(default)
defaultExport['filesystem']['pathRoot'] = PurePosixPath('/clones/oeis-tools')
defaultExport['function']['assertEqualTo'] = 'assertEqualTo'
defaultExport['logicalPath'].update({
	'export': 'oeis_tools'
	, 'source': 'dataStructures'
	, 'sourceTests': 'tests.test_dataStructures'
	, 'synthetic': 'src.oeis_tools'
	, 'tests': 'tests'
})
defaultExport['module'].update({
	'tests': 'test_triangle_index'
	, 'triangleIndex': 'triangle_index'
})

docstringModule: Final[str] = """Convert between the cells of a triangle and b-file indices.

The b-file of a triangle has one flat sequence: the rows, one after another. These functions need only the layout of the rows. They do not download anything.
"""
"""Docstring of the exported module."""

docstringTests: Final[str] = 'Test the conversion between triangle cells and b-file indices.'

settingsExport: DocstringSettings = DocstringSettings(docstringIndentation='    ', docstringWidth=72)

formatExport: Final[Parameters_writePython] = {
	'settings_docstring': settingsExport,
	'settings_isort': {'known_first_party': ['oeis_tools'], 'line_length': 79, 'profile': 'black'},
	'settings_ruff': (),
	'settings_ruffCheck': (),
}

headerExport: Final[str] = """\
# SPDX-License-Identifier: MIT
# Organization: MathOpenTools
# Copyright (c) 2026 Hunter Hogan

"""
"""Comments that begin each file of the receiving package. An AST has no comments."""
