"""Settings of the modules that mapFolding exports to `oeis_tools`.

(AI generated docstring)

`mapFolding.kitAST.oeis._exportFunctions` reads every name, path, and format of the receiving package from this module.

Contents
--------
Variables
	boxOfCallables
		Functions to export. The export of the tests adds the prefix `test_` to each.
	defaultExport
		Access identifier and output defaults for the exports.
	docstringModule
		Docstring of the exported module.
	docstringTests
		Docstring of the module of exported tests.
	formatExport
		Settings for `hunterMakesPy.writePython`.
	headerExport
		Comments that begin each file of the receiving package.
	settingsExport
		Settings of the receiving package for `astToolFactory.documentation.wrapDocstring`.
"""
from __future__ import annotations

from astToolFactory import ManufacturedPackageSettings
from copy import deepcopy
from mapFolding.kitAST.theSSOT import default
from pathlib import Path, PurePosixPath
from typing import Final, TYPE_CHECKING

if TYPE_CHECKING:
	from hunterMakesPy import Parameters_writePython
	from mapFolding.theTypes import Default

boxOfCallables: Final[tuple[str, ...]] = ('flattenTriangle', 'locateIndex', 'locateRow')
"""Functions to export. The export of the tests adds the prefix `test_` to each."""

defaultExport: Default = deepcopy(default)
"""Access identifier and output defaults for the exports.

(AI generated docstring)

`filesystem['pathRoot']` is the root of the repository that receives the modules. `logicalPath['synthetic']` and
`logicalPath['tests']` are directories in that repository, and `logicalPath['export']` is the package that its tests import.
"""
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
"""Docstring of the module of exported tests."""

formatExport: Final[Parameters_writePython] = {
	'settings_isort': {'known_first_party': ['oeis_tools'], 'line_length': 79, 'profile': 'black'},
	'settings_ruff': (),
	'settings_ruffCheck': (),
}
"""Settings for `hunterMakesPy.writePython`. Without arguments, Ruff reads the `pyproject.toml` of the receiving package."""

headerExport: Final[str] = """\
# SPDX-License-Identifier: MIT
# Organization: MathOpenTools
# Copyright (c) 2026 Hunter Hogan

"""
"""Comments that begin each file of the receiving package. An AST has no comments."""

settingsExport = ManufacturedPackageSettings('oeis_tools', Path('/clones/oeis-tools/src/oeis_tools'), docstringIndentation='    ', docstringWidth=72)
"""Settings of the receiving package for `astToolFactory.documentation.wrapDocstring`."""
