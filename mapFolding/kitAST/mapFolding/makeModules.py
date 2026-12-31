"""Regenerate multidimensional map-folding modules from configured source.

(AI generated docstring)

You can use this module to coordinate dependent source transformations and overwrite the
configured sequential, parallel, initialization, and Theorem 2 output modules.

Contents
--------
Functions
	makeModulesMapFolding
		Regenerate the configured multidimensional counting modules.
"""
from __future__ import annotations

from astToolkit.changeDef import inlineFunctionDef
from astToolkit.filesystem import parsePathFilename2astModule
from mapFolding.kitAST.mapFolding._count import (
	makeInlineNumba, makeInlineParallelNumba, makeTheorem2, makeTheorem2Numba, nestOrbitSearch)
from mapFolding.kitAST.mapFolding._doTheNeedful import makeInitializeState
from mapFolding.kitAST.numba.kitNumba import make_jit_module
from mapFolding.kitAST.paths import getModule
from mapFolding.kitAST.theSSOT import defaultMapFolding, defaultMapFoldingNxN
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from pathlib import PurePath
	import ast

def makeModulesMapFolding() -> None:
	"""Regenerate the configured multidimensional counting modules.

	(AI generated docstring)

	You can use this function to write module-level compilation, sequential and parallel counting,
	state initialization, and the Theorem 2 variants. The function uses
	`mapFolding.kitAST.theSSOT.defaultMapFolding` for source and output identifiers.
	Each dependent Theorem 2 transformation loads the preceding generated file.
	The function writes the configured output modules.

	Examples
	--------
	The module `mapFolding.kitAST.mapFolding.makeModules` uses this call.

		```python
		makeModulesMapFolding()
		```
	"""
	make_jit_module(getModule(identifiers=defaultMapFolding), defaultMapFolding)
	makeInlineNumba(getModule(identifiers=defaultMapFolding), defaultMapFolding)
	makeInlineParallelNumba(getModule(identifiers=defaultMapFolding), defaultMapFolding)
	makeInitializeState(getModule(identifiers=defaultMapFolding), defaultMapFolding)
	pathFilename: PurePath = makeTheorem2(getModule(identifiers=defaultMapFolding), defaultMapFolding)
	makeTheorem2Numba(parsePathFilename2astModule(pathFilename), defaultMapFolding)
	pathFilename = nestOrbitSearch(getModule(identifiers=defaultMapFolding), defaultMapFoldingNxN)
	astModule: ast.Module = parsePathFilename2astModule(pathFilename)
	#=SIN= Separate step: `inlineFunctionDef` misses a function that both `count` and `countExtensions` call, unless `countExtensions` is inlined first.
	inlineFunctionDef(defaultMapFoldingNxN['function']['countExtensions'], astModule)
	makeInlineParallelNumba(astModule, defaultMapFoldingNxN)

if __name__ == '__main__':
	makeModulesMapFolding()
