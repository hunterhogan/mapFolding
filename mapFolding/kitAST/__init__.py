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
permutations
	Generate the modules that enumerate semi-meanders and stamp foldings.

Exports
-------
annexFunctions
	Replace functions of a module with the functions of another module.
astModuleToIngredientsFunction
	Extract a function definition and the imports of its module.
IfThis
	Build comparison and control-flow predicates.
IngredientsFunction
	Hold a function definition and its imports.
IngredientsModule
	Assemble and write the sections of a generated module.
LedgerOfImports
	Collect and consolidate the imports of generated source.
MakeCall
	Build calls that pass one expression to the same callable.
makeIngredientsModule
	Assemble the statements of source modules into one `IngredientsModule`.
makeStateTransition
	Make the statement that passes a state to a function and keeps the returned state.
removeDocstringModule
	Remove the docstring of a module.
removeDocstrings
	Remove every bare string statement, including docstrings, from a syntax tree.
removeFunctionDef
	Remove a matching function definition.
renameAlias
	Rename an imported name in import statements.
renameArg
	Rename a parameter in function signatures.
renameAttribute
	Rename an attribute in attribute accesses.
renameFunctionDef
	Rename a matching function definition.
renameName
	Rename matching name nodes.
resolvePathFilenameModule
	Resolve the filename of a generated module.
setDatatypeViaImport
	Replace datatype import aliases in generated containers.
Settings形
	Configure datatype import substitutions.
toDisk
	Write a generated module to the resolved filename.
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
	annexFunctions as annexFunctions, MakeCall as MakeCall, makeIngredientsModule as makeIngredientsModule,
	makeStateTransition as makeStateTransition, removeDocstringModule as removeDocstringModule, removeDocstrings as removeDocstrings,
	removeFunctionDef as removeFunctionDef, renameAlias as renameAlias, renameArg as renameArg, renameAttribute as renameAttribute,
	renameFunctionDef as renameFunctionDef, renameName as renameName, resolvePathFilenameModule as resolvePathFilenameModule,
	setDatatypeViaImport as setDatatypeViaImport, toDisk as toDisk)
