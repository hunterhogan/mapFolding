"""Generate symmetric counting variants that prune asymmetric foldings.

(AI generated docstring)

You can use this module to derive counters that test each inserted leaf for symmetry instead of
testing each complete folding. A leaf that makes the folding asymmetric ends that part of the
search, so the counters visit far fewer foldings.

Contents
--------
Functions
	addSymmetryPrune
		Write a counting module that prunes asymmetric foldings during the search.
	makeModulesFoldsSymmetricPrune
		Regenerate the pruning module and its Theorem 2 variants.
"""
from __future__ import annotations

from astToolkit import Be, Grab, Make, NodeChanger, NodeTourist, Then
from astToolkit.changeDef import extractFunctionDef
from astToolkit.filesystem import parsePathFilename2astModule
from hunterMakesPy import raiseIfNone
from mapFolding.kitAST import IfThis, IngredientsModule, removeDocstringModule, renameFunctionDef, renameName, toDisk
from mapFolding.kitAST.mapFolding._count import makeTheorem2, makeTheorem2Numba, trimTheorem2
from mapFolding.kitAST.paths import getModule
from mapFolding.kitAST.theSSOT import defaultMapFoldingSymmetric
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from typing import Unpack
	import ast

def addSymmetryPrune(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write a counting module that prunes asymmetric foldings during the search.

	(AI generated docstring)

	You can derive a pruning counter from a module that `addSymmetryCheck` wrote. The statement that
	filters complete foldings moves inside a test of the newest leaf, together with the search for the
	gaps of the next leaf. Each complete folding that passes the test is symmetric, so the increment
	in the filter replaces the call to the filter. The functions that test the newest leaf replace
	the definition of the filter.

	Input Mutation
	--------------
	The transformation changes the nodes of `astModule`.

	Parameters
	----------
	astModule : ast.Module
		Symmetric counting module with a call to the filter.
	identifiers : Default = defaultMapFoldingSymmetric
		Identifier and destination defaults.
	**override : Unpack[DefaultOverride]
		Source and target identifiers for state, counting, filtering, testing, modules, package, and
		output path.

	Returns
	-------
	pathFilename : PurePath
		Path to the generated Python module.

	See Also
	--------
	`mapFolding.kitAST.mapFoldingSymmetric.makeModules.addSymmetryCheck`
		Write the module that this transformation changes.
	"""
	identifiers = identifiers or defaultMapFoldingSymmetric
	名CallableFilterAsymmetricFolds: str = override.get('名CallableFilterAsymmetricFolds') or identifiers['function']['filterAsymmetricFolds']
	名CallableFilterAsymmetricFoldsSource: str = override.get('名CallableFilterAsymmetricFoldsSource') or defaultMapFoldingSymmetric['function']['filterAsymmetricFolds']
	名CallableFindNeighbors: str = override.get('名CallableFindNeighbors') or identifiers['function']['findNeighbors']
	名CallableFindNeighborsSource: str = override.get('名CallableFindNeighborsSource') or defaultMapFoldingSymmetric['function']['findNeighbors']
	名CallableNeighborsAreSymmetric: str = override.get('名CallableNeighborsAreSymmetric') or identifiers['function']['neighborsAreSymmetric']
	名CallableNeighborsAreSymmetricSource: str = override.get('名CallableNeighborsAreSymmetricSource') or defaultMapFoldingSymmetric['function']['neighborsAreSymmetric']
	名CountingFilterSource: str = override.get('名CountingFilterSource') or defaultMapFoldingSymmetric['variable']['counting']
	名Counting: str = override.get('名Counting') or identifiers['variable']['counting']
	名DataclassFilterSource: str = override.get('名DataclassFilterSource') or defaultMapFoldingSymmetric['variable']['stateDataclass']
	名Dataclass: str = override.get('名Dataclass') or identifiers['variable']['stateDataclass']
	名DataclassInstanceFilterSource: str = override.get('名DataclassInstanceFilterSource') or defaultMapFoldingSymmetric['variable']['stateInstance']
	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']
	logicalPathSource: identifierDotAttribute = override.get('logicalPathSource') or identifiers['logicalPath']['algorithm']
	名ModuleSource: str = override.get('名ModuleSource') or identifiers['module']['algorithmSource']
	名PackageSource: str = override.get('名PackageSource') or defaultMapFoldingSymmetric['module']['package']
	名Module: str = override.get('名Module') or identifiers['module']['prune']

	astModuleSource: ast.Module = getModule(名ModuleSource, logicalPathSource, 名PackageSource)
	renameName(名DataclassFilterSource, 名Dataclass, astModuleSource)
	renameName(名DataclassInstanceFilterSource, 名DataclassInstance, astModuleSource)
	NodeChanger(Be.arg.argIs(IfThis.isIdentifier(名DataclassInstanceFilterSource))
			, Grab.argAttribute(Then.replaceWith(名DataclassInstance))
		).visit(astModuleSource)
	NodeChanger(Be.Attribute.attrIs(IfThis.isIdentifier(名CountingFilterSource))
			, Grab.attrAttribute(Then.replaceWith(名Counting))
		).visit(astModuleSource)

	astAugAssignCounting: ast.AugAssign = raiseIfNone(NodeTourist(
		findThis=Be.AugAssign.targetIs(IfThis.isAttributeNamespaceIdentifier(名DataclassInstance, 名Counting))
		, doThat=Then.extractIt
	).captureLastMatch(raiseIfNone(extractFunctionDef(astModuleSource, 名CallableFilterAsymmetricFoldsSource))))

	findThis = Be.If.bodyIs(Be.at(0, Be.Assign.valueIs(IfThis.isCallIdentifier(名CallableFilterAsymmetricFolds))))
	astIfLeavesComplete: ast.If = raiseIfNone(NodeTourist(findThis, Then.extractIt).captureLastMatch(astModule))
	NodeChanger(findThis, Then.replaceWith([
		Make.Assign([Make.Name(名DataclassInstance, Make.Store())]
			, value=Make.Call(Make.Name(名CallableFindNeighbors), [Make.Name(名DataclassInstance)]))
		, Make.If(Make.Call(Make.Name(名CallableNeighborsAreSymmetric), [Make.Name(名DataclassInstance)])
			, body=[astIfLeavesComplete])
	])).visit(astModule)
	NodeChanger(
		findThis=Be.Assign.valueIs(IfThis.isCallIdentifier(名CallableFilterAsymmetricFolds))
		, doThat=Then.replaceWith(astAugAssignCounting)
	).visit(astModule)

	astFunctionDefFindNeighbors: ast.FunctionDef = raiseIfNone(extractFunctionDef(astModuleSource, 名CallableFindNeighborsSource))
	renameFunctionDef(名CallableFindNeighborsSource, 名CallableFindNeighbors, astFunctionDefFindNeighbors)
	astFunctionDefNeighborsAreSymmetric: ast.FunctionDef = raiseIfNone(extractFunctionDef(astModuleSource, 名CallableNeighborsAreSymmetricSource))
	renameFunctionDef(名CallableNeighborsAreSymmetricSource, 名CallableNeighborsAreSymmetric, astFunctionDefNeighborsAreSymmetric)
	NodeChanger(
		findThis=Be.FunctionDef.nameIs(IfThis.isIdentifier(名CallableFilterAsymmetricFolds))
		, doThat=Then.replaceWith([astFunctionDefFindNeighbors, astFunctionDefNeighborsAreSymmetric])
	).visit(astModule)

	removeDocstringModule(astModule)
	ingredientsModule = IngredientsModule(prologue=astModule)
	ingredientsModule.imports.extractImports(ingredientsModule.prologue)

	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeModulesFoldsSymmetricPrune() -> None:
	"""Regenerate the pruning module and its Theorem 2 variants.

	(AI generated docstring)

	You can regenerate these modules after a change to `mapFolding.algorithms.foldsSymmetric` or to
	the symmetric `algorithm` module. Each step reads the module that the previous step wrote and
	replaces its own output file. The Theorem 2 variants call the state initializer that
	`mapFolding.kitAST.mapFoldingSymmetric.makeModules.makeModulesFoldsSymmetric` generates.
	"""
	pathFilename: PurePath = addSymmetryPrune(getModule(identifiers=defaultMapFoldingSymmetric), defaultMapFoldingSymmetric)

	pathFilename = makeTheorem2(parsePathFilename2astModule(pathFilename), defaultMapFoldingSymmetric
		, 名Module=defaultMapFoldingSymmetric['module']['pruneTheorem2'])

	pathFilename = trimTheorem2(parsePathFilename2astModule(pathFilename), defaultMapFoldingSymmetric
		, 名Module=defaultMapFoldingSymmetric['module']['pruneTheorem2Trimmed'])

	makeTheorem2Numba(parsePathFilename2astModule(pathFilename), defaultMapFoldingSymmetric
		, 名Module=defaultMapFoldingSymmetric['module']['pruneTheorem2Numba'])

if __name__ == '__main__':
	makeModulesFoldsSymmetricPrune()
