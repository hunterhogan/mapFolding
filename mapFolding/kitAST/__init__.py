
# isort: split
from __future__ import annotations

# isort: split
from mapFolding.kitAST._toolIfThis import IfThis as IfThis

# isort: split
from mapFolding.kitAST._containers import (
	astModuleToIngredientsFunction as astModuleToIngredientsFunction, IngredientsFunction as IngredientsFunction,
	IngredientsModule as IngredientsModule, LedgerOfImports as LedgerOfImports, Settings形 as Settings形)

# isort: split
from mapFolding.kitAST._beDRY import (
	annexFunctions as annexFunctions, MakeCall as MakeCall, makeIngredientsModule as makeIngredientsModule,
	makeStateTransition as makeStateTransition, removeDocstringModule as removeDocstringModule, removeDocstrings as removeDocstrings,
	removeFunctionDef as removeFunctionDef, renameAlias as renameAlias, renameArg as renameArg, renameAttribute as renameAttribute,
	renameFunctionDef as renameFunctionDef, renameName as renameName, resolvePathFilenameModule as resolvePathFilenameModule,
	setDatatypeViaImport as setDatatypeViaImport, toDisk as toDisk)
