"""Generate specialized computation modules from source syntax.

(AI generated docstring, and it's old)

You can use this package to derive counting variants, specialize jobs for individual map
shapes, and generate sequence-formula source from symbolic relations. The transformations
use `astToolkit` to inspect and assemble Python syntax. The package exposes state-pattern
predicates through `IfThis` and datatype-import configuration through `Settings形`.

Modules
-------
dataclasses
	Decompose state dataclasses and adapt field-based calls.
linux
	Prepare source, compile Linux jobs, and strip binaries.
paths
	Resolve source module identifiers and output filenames.
prefab
	Apply common syntax edits and write generated modules.
RecipeJob
	Configure and specialize counting jobs.
theSSOT
	Supply shared identifiers, destinations, and count estimates.

Subpackages
-----------
codon
	Write jobs and compile source with Codon on Linux.
mapFolding
	Generate multidimensional counting variants.
mapFoldingSymmetric
	Generate synchronous, asynchronous, and pruning symmetric variants.
matrixMeanders
	Generate matrix-meander counting variants.
numba
	Assemble compiler settings, decorators, and counting jobs.
oeis
	Generate sequence-formula modules, their tests, and their reference samples.

Exports
-------
IfThis
	Build comparison and control-flow predicates.
Settings形
	Configure datatype import substitutions.
"""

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
	MakeCall as MakeCall, makeIngredientsModule as makeIngredientsModule, removeDocstringModule as removeDocstringModule,
	removeDocstrings as removeDocstrings, removeFunctionDef as removeFunctionDef, renameAlias as renameAlias, renameArg as renameArg,
	renameAttribute as renameAttribute, renameFunctionDef as renameFunctionDef, renameName as renameName,
	resolvePathFilenameModule as resolvePathFilenameModule, setDatatypeViaImport as setDatatypeViaImport, toDisk as toDisk)
