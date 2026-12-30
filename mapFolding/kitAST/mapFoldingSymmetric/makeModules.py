"""Generate synchronous symmetric counting and Theorem 2 variants.

(AI generated docstring)

You can use this module to insert symmetry filtering into map-folding source and coordinate
generation of compilation, initialization, and Theorem 2 variants.

Contents
--------
Functions
	addSymmetryCheck
		Write a counting module that filters discovered fold groups for symmetry.
	makeModulesFoldsSymmetric
		Regenerate synchronous symmetric counting and Theorem 2 modules.
"""
from __future__ import annotations

from astToolkit import Be, Grab, Make, NodeChanger, Then
from astToolkit.filesystem import parsePathFilename2astModule
from mapFolding.kitAST import (
	astModuleToIngredientsFunction, IfThis, makeIngredientsModule, renameAlias, renameArg, renameAttribute, renameFunctionDef, renameName,
	toDisk)
from mapFolding.kitAST.mapFolding._count import makeTheorem2, makeTheorem2Numba
from mapFolding.kitAST.mapFolding._doTheNeedful import makeInitializeState
from mapFolding.kitAST.numba.kitNumba import make_jit_module
from mapFolding.kitAST.paths import getModule
from mapFolding.kitAST.theSSOT import defaultMapFolding, defaultMapFoldingSymmetric
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.kitAST import IngredientsModule
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from typing import Unpack
	import ast

def addSymmetryCheck(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write a counting module that filters discovered fold groups for symmetry.

	(AI generated docstring)

	You can use this function to adapt a map-folding source module to symmetric state and insert
	the filter from `mapFolding.algorithms.foldsSymmetric`. Count increments become assigned
	filter calls. Before each return, the generated count is adjusted by adding one and dividing
	by two with integer division. The supplied module syntax is modified and written.

	Parameters
	----------
	astModule : ast.Module
		Source module syntax expected by this transformation; generation may modify the supplied
		nodes.
	identifiers : Default | None = None
		Identifier and destination defaults; a falsy value selects symmetric-fold defaults.
	**override : Unpack[DefaultOverride]
		Source and target identifiers for state, counting, dispatching, filtering, indices, modules,
		package, and output path.

	Returns
	-------
	pathFilename : PurePath
		Path to the generated Python module written by the transformation.

	Examples
	--------
	The module `mapFolding.kitAST.mapFoldingSymmetric.makeModules` uses this call.

		```python
		addSymmetryCheck(astModule, defaultMapFoldingSymmetric)
		```
	"""
	identifiers = identifiers or defaultMapFoldingSymmetric
	名DataclassSource: str = override.get('名DataclassSource') or identifiers['variable'].get('stateDataclassSource') or defaultMapFolding['variable']['stateDataclass']
	名Dataclass: str = override.get('名Dataclass') or identifiers['variable']['stateDataclass']
	名DataclassInstanceSource: str = override.get('名DataclassInstanceSource') or identifiers['variable'].get('stateInstanceSource') or defaultMapFolding['variable']['stateInstance']
	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']
	名CallableSource: str = override.get('名CallableSource') or identifiers['function'].get('countingSource') or defaultMapFolding['function']['counting']
	名Callable: str = override.get('名Callable') or identifiers['function'].get('algorithm') or identifiers['function']['counting']
	名CallableDispatcherSource: str = override.get('名CallableDispatcherSource') or identifiers['function'].get('dispatcherSource') or defaultMapFolding['function']['dispatcher']
	名CallableDispatcher: str = override.get('名CallableDispatcher') or identifiers['function']['dispatcher']
	名CountingSource: str = override.get('名CountingSource') or identifiers['variable'].get('countingSource') or defaultMapFolding['variable']['counting']
	名Counting: str = override.get('名Counting') or identifiers['variable']['counting']
	名CallableFilterAsymmetricFoldsSource: str = override.get('名CallableFilterAsymmetricFoldsSource') or identifiers['function'].get('filterAsymmetricFoldsSource') or defaultMapFoldingSymmetric['function']['filterAsymmetricFolds']
	名CallableFilterAsymmetricFolds: str = override.get('名CallableFilterAsymmetricFolds') or identifiers['function']['filterAsymmetricFolds']
	名DataclassFilterSource: str = override.get('名DataclassFilterSource') or identifiers['variable'].get('stateDataclassFilterSource') or defaultMapFoldingSymmetric['variable']['stateDataclass']
	名DataclassInstanceFilterSource: str = override.get('名DataclassInstanceFilterSource') or identifiers['variable'].get('stateInstanceFilterSource') or defaultMapFoldingSymmetric['variable']['stateInstance']
	名CountingFilterSource: str = override.get('名CountingFilterSource') or identifiers['variable'].get('countingFilterSource') or defaultMapFoldingSymmetric['variable']['counting']
	名PackageSource: str = override.get('名PackageSource') or identifiers['module'].get('名PackageSource') or defaultMapFoldingSymmetric['module']['package']
	logicalPathSource: identifierDotAttribute = override.get('logicalPathSource') or identifiers['logicalPath']['algorithm']
	名ModuleSource: str = override.get('名ModuleSource') or identifiers['module']['algorithmSource']
	名Module: str = override.get('名Module') or identifiers['module']['algorithm']

	renameName(名DataclassSource, 名Dataclass, astModule)
	renameAlias(名DataclassSource, 名Dataclass, astModule)
	renameArg(名DataclassInstanceSource, 名DataclassInstance, astModule)
	renameName(名DataclassInstanceSource, 名DataclassInstance, astModule)
	renameFunctionDef(名CallableSource, 名Callable, astModule)
	renameName(名CallableSource, 名Callable, astModule)
	renameFunctionDef(名CallableDispatcherSource, 名CallableDispatcher, astModule)
	renameName(名CallableDispatcherSource, 名CallableDispatcher, astModule)

	adjustTotalFolds: ast.Assign = Make.Assign(
		[Make.Attribute(Make.Name(名DataclassInstance), 名Counting, context=Make.Store())]
		, value=Make.FloorDiv.join([
			Make.Add.join([Make.Attribute(Make.Name(名DataclassInstance), 名Counting), Make.Constant(1)])
			, Make.Constant(2)]))
	foldsSymmetricIncrementCount: ast.Assign = Make.Assign(
		[Make.Name(名DataclassInstance, Make.Store())]
		, value=Make.Call(Make.Name(名CallableFilterAsymmetricFolds), [Make.Name(名DataclassInstance)]))
	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(名Callable)), Grab.andDoAllOf([
		NodeChanger(Be.Return, Then.insertThisAbove([adjustTotalFolds])).visit
		, NodeChanger(Be.AugAssign.targetIs(IfThis.isAttributeNamespaceIdentifier(名DataclassInstance, 名CountingSource))
			, Then.replaceWith(foldsSymmetricIncrementCount)).visit
	])).visit(astModule)

	astModuleFilterSource: ast.Module = getModule(名ModuleSource, logicalPathSource, 名PackageSource)
	renameName(名DataclassFilterSource, 名Dataclass, astModuleFilterSource)
	renameAlias(名DataclassFilterSource, 名Dataclass, astModuleFilterSource)
	renameArg(名DataclassInstanceFilterSource, 名DataclassInstance, astModuleFilterSource)
	renameName(名DataclassInstanceFilterSource, 名DataclassInstance, astModuleFilterSource)
	renameAttribute(名CountingFilterSource, 名Counting, astModuleFilterSource)
	renameFunctionDef(名CallableFilterAsymmetricFoldsSource, 名CallableFilterAsymmetricFolds, astModuleFilterSource)

	ingredientsModule: IngredientsModule = makeIngredientsModule(astModule)
	ingredientsModule.appendIngredientsFunction(astModuleToIngredientsFunction(astModuleFilterSource, 名CallableFilterAsymmetricFolds))
	ingredientsModule.imports.addImport_asStr('numpy')

	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeModulesFoldsSymmetric() -> None:
	"""Regenerate synchronous symmetric counting and Theorem 2 modules.

	(AI generated docstring)

	You can use this function to generate symmetry filtering, module-level compilation,
	state initialization, and the Theorem 2 variants using
	`mapFolding.kitAST.theSSOT.defaultMapFoldingSymmetric`. The function reads generated
	files between dependent transformations and overwrites configured output modules.

	Examples
	--------
	The module `mapFolding.kitAST.mapFoldingSymmetric.makeModules` uses this call.

		```python
		makeModulesFoldsSymmetric()
		```
	"""
	astModule: ast.Module = getModule(logicalPathInfix=defaultMapFolding['logicalPath']['algorithm'], identifierModule=defaultMapFolding['module']['algorithm'])
	pathFilename: PurePath = addSymmetryCheck(astModule, defaultMapFoldingSymmetric)

	astModule = parsePathFilename2astModule(pathFilename)
	make_jit_module(astModule, defaultMapFoldingSymmetric)

	makeInitializeState(getModule(identifiers=defaultMapFoldingSymmetric), defaultMapFoldingSymmetric)

	pathFilename = makeTheorem2(getModule(identifiers=defaultMapFoldingSymmetric), defaultMapFoldingSymmetric)

	makeTheorem2Numba(parsePathFilename2astModule(pathFilename), defaultMapFoldingSymmetric)

if __name__ == '__main__':
	makeModulesFoldsSymmetric()
