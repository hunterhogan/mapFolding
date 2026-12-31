"""I use this module to derive counting variants from map-folding source.

(AI generated docstring)

This module generates sequential, parallel, and Theorem 2 counting variants. The transforms
expect the source structures and state metadata configured by
`mapFolding.kitAST.theSSOT.defaultMapFolding`.

Contents
--------
Functions
	makeInlineNumba
		Write a sequential counting module with field parameters and Numba compilation.
	makeInlineParallelNumba
		Write a counting module with compiled workers and a process dispatcher.
	makeTheorem2
		Write a counting module restricted to the initial fold-group search.
	makeTheorem2Numba
		Write a Numba counting module from a Theorem 2 source variant.
"""
from __future__ import annotations

from astToolkit import Be, DOT, Grab, Make, NodeChanger, NodeTourist, Then
from astToolkit.changeDef import extractFunctionDef, inlineFunctionDef
from copy import deepcopy
from hunterMakesPy import raiseIfNone
from mapFolding.kitAST import (
	astModuleToIngredientsFunction, IfThis, IngredientsFunction, IngredientsModule, LedgerOfImports, makeIngredientsModule, renameAlias,
	renameFunctionDef, renameName, toDisk)
from mapFolding.kitAST.dataclasses import removeDataclass, shatterDataclass, ShatteredDataclass, toFieldsToCallToDataclass
from mapFolding.kitAST.numba.kitNumba import decorateCallableWithNumba
from mapFolding.kitAST.paths import getLogicalPath, getModule
from mapFolding.kitAST.theSSOT import defaultMapFolding, defaultMapFoldingNxN
from operator import methodcaller
from typing import TYPE_CHECKING
from warnings import warn

if TYPE_CHECKING:
	from collections.abc import Sequence
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from typing import Unpack
	import ast

def nestOrbitSearch(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	identifiers = identifiers or defaultMapFoldingNxN

	名CallableActiveLeafGreaterThan0Source: str = override.get('名CallableActiveLeafGreaterThan0Source') or identifiers['function']['activeLeafGreaterThan0']
	名CallableActiveLeafGreaterThanTotalLeavesSource: str = (override.get('名CallableActiveLeafGreaterThanTotalLeavesSource')
		or identifiers['function']['activeLeafGreaterThanTotalLeaves'])
	名CallableActiveLeafIsTheFirstLeafSource: str = (override.get('名CallableActiveLeafIsTheFirstLeafSource')
		or identifiers['function']['activeLeafIsTheFirstLeaf'])
	名CallableActiveLeafIsUnconstrainedSource: str = (override.get('名CallableActiveLeafIsUnconstrainedSource')
		or identifiers['function']['activeLeafIsUnconstrained'])
	名CallableCoreIsFoldedSource: str = override.get('名CallableCoreIsFoldedSource') or defaultMapFoldingNxN['function']['coreIsFolded']
	名CallableCoreIsFolded: str = override.get('名CallableCoreIsFolded') or identifiers['function']['coreIsFolded']
	名CallableCountExtensions: str = override.get('名CallableCountExtensions') or identifiers['function']['countExtensions']
	名CallableGapAvailableSource: str = override.get('名CallableGapAvailableSource') or identifiers['function']['gapAvailable']
	名CallableSource: str = override.get('名CallableSource') or identifiers['function']['counting']
	名CallableWeighOrbitSource: str = override.get('名CallableWeighOrbitSource') or defaultMapFoldingNxN['function']['weighOrbit']
	名CallableWeighOrbit: str = override.get('名CallableWeighOrbit') or identifiers['function']['weighOrbit']
	名Counting: str = override.get('名Counting') or identifiers['variable']['counting']
	名DataclassSource: str = override.get('名DataclassSource') or defaultMapFolding['variable']['stateDataclass']
	名Dataclass: str = override.get('名Dataclass') or identifiers['variable']['stateDataclass']
	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']
	名Multiplicity: str = override.get('名Multiplicity') or identifiers['variable']['multiplicity']
	logicalPathSource: identifierDotAttribute = override.get('logicalPathSource') or identifiers['logicalPath']['algorithm']
	名ModuleSource: str = override.get('名ModuleSource') or identifiers['module']['algorithmSource']
	名PackageSource: str = override.get('名PackageSource') or defaultMapFoldingNxN['module']['package']
	名Module: str = override.get('名Module') or identifiers['module']['algorithm']

	renameName(名DataclassSource, 名Dataclass, astModule)
	renameAlias(名DataclassSource, 名Dataclass, astModule)

	multiplicity: ast.expr = Make.Attribute(Make.Name(名DataclassInstance), 名Multiplicity)
	incrementCount吗 = Be.AugAssign.targetIs(IfThis.isAttributeNamespaceIdentifier(名DataclassInstance, 名Counting))

	astFunctionDef: ast.FunctionDef = raiseIfNone(extractFunctionDef(astModule, 名CallableSource))
	astFunctionDefExtensions: ast.FunctionDef = deepcopy(astFunctionDef)

	renameFunctionDef(名CallableSource, 名CallableCountExtensions, astFunctionDefExtensions)
	renameName(名CallableActiveLeafGreaterThan0Source, 名CallableCoreIsFolded, astFunctionDefExtensions)
	renameName(名CallableGapAvailableSource, 名CallableCoreIsFolded, astFunctionDefExtensions)
	NodeChanger(incrementCount吗, Grab.valueAttribute(Then.replaceWith(multiplicity))).visit(astFunctionDefExtensions)
	NodeChanger(Be.If.testIs(IfThis.isCallIdentifier(名CallableActiveLeafIsUnconstrainedSource)), Then.removeIt).visit(astFunctionDefExtensions)
	NodeChanger(Be.BoolOp, NodeChanger(IfThis.isCallIdentifier(名CallableActiveLeafIsTheFirstLeafSource), Then.removeIt).visit).visit(astFunctionDefExtensions)

	renameName(名CallableActiveLeafGreaterThanTotalLeavesSource, 名CallableCoreIsFolded, astFunctionDef)
	NodeChanger(incrementCount吗, Then.replaceWith([
		Make.Assign([Make.Name(名DataclassInstance, Make.Store())], Make.Call(Make.Name(名CallableWeighOrbit), [Make.Name(名DataclassInstance)]))
		, Make.If(multiplicity, [Make.Assign([Make.Name(名DataclassInstance, Make.Store())], Make.Call(Make.Name(名CallableCountExtensions), [Make.Name(名DataclassInstance)]))])
	])).visit(astFunctionDef)

	astModuleSource: ast.Module = getModule(名ModuleSource, logicalPathSource, 名PackageSource)
	renameFunctionDef(名CallableCoreIsFoldedSource, 名CallableCoreIsFolded, astModuleSource)
	renameFunctionDef(名CallableWeighOrbitSource, 名CallableWeighOrbit, astModuleSource)

	NodeChanger(IfThis.isFunctionDefIdentifier(名CallableSource), Then.insertThisAbove([
		raiseIfNone(extractFunctionDef(astModuleSource, 名CallableCoreIsFolded))
		, raiseIfNone(extractFunctionDef(astModuleSource, 名CallableWeighOrbit))
		, astFunctionDefExtensions
	])).visit(astModule)
	return toDisk(makeIngredientsModule(astModule), identifiers, override, 名Module)

def makeInlineNumba(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write a sequential counting module with field parameters and Numba compilation.

	(AI generated docstring)

	You can use this function to inline the source counting function, replace dataclass state
	with individual field parameters, and attach Numba compilation. A configured dispatcher
	is adapted to extract fields, call the generated function, and reconstruct the state.

	Parameters
	----------
	astModule : ast.Module
		Source module syntax expected by this transformation; generation may modify the supplied
		nodes.
	identifiers : Default | None = None
		Identifier and destination defaults; a falsy value selects the defaults used by this
		generator.
	**override : Unpack[DefaultOverride]
		Overrides for source and target callable identifiers, dispatcher source, dataclass module,
		class and instance identifiers, compiler options, module name, and writer settings.

	Returns
	-------
	pathFilename : PurePath
		Path to the generated Python module written by the transformation.

	Examples
	--------
	The module `mapFolding.kitAST.mapFolding.makeModules` uses this call.

		```python
		makeInlineNumba(getModule(identifiers=defaultMapFolding), defaultMapFolding)
		```
	"""
	identifiers = identifiers or defaultMapFolding
	名CallableSource: str = override.get('名CallableSource') or identifiers['function']['counting']
	名Callable: str = override.get('名Callable') or identifiers['function'].get('inlineNumba') or 名CallableSource
	名CallableDispatcherSource: str = override.get('名CallableDispatcherSource') or identifiers['function']['dispatcher']
	logicalPathDataclass: identifierDotAttribute = (
		override.get('logicalPathDataclass')
		or getLogicalPath(identifiers['module']['package'], None, identifiers['module']['dataBasket'])
	)
	名Dataclass: str = override.get('名Dataclass') or identifiers['variable']['stateDataclass']
	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']
	shatteredDataclass: ShatteredDataclass = shatterDataclass(logicalPathDataclass, 名Dataclass, 名DataclassInstance)

	renameFunctionDef(名CallableSource, 名Callable, astModule)
	renameName(名CallableSource, 名Callable, astModule)

	ingredientsFunction = IngredientsFunction(inlineFunctionDef(名Callable, astModule), LedgerOfImports(astModule))
	ingredientsFunction.imports.update(shatteredDataclass.imports)
	ingredientsFunction = removeDataclass(ingredientsFunction, shatteredDataclass)
	ingredientsFunction.removeUnusedParameters()
	ingredientsFunction = decorateCallableWithNumba(ingredientsFunction, identifiers, **override)

	ingredientsDispatcher: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableDispatcherSource)
	ingredientsDispatcher.imports.update(shatteredDataclass.imports)
	ingredientsDispatcher = toFieldsToCallToDataclass(ingredientsDispatcher, 名Callable, shatteredDataclass)
	boxOfFields: list[ast.expr] = list(map(Make.Name, map(DOT.arg, ingredientsFunction.astFunctionDef.args.args)))
	NodeChanger(
		findThis=Be.Assign.valueIs(IfThis.isCallIdentifier(名Callable))
		, doThat=Then.replaceWith(Make.Assign([Make.Tuple(boxOfFields, Make.Store())], Make.Call(Make.Name(名Callable), boxOfFields)))
	).visit(ingredientsDispatcher.astFunctionDef)

	ingredientsModule = IngredientsModule([ingredientsFunction, ingredientsDispatcher])
	ingredientsModule.removeImportFromModule('numpy')

	名Module: str = override.get('名Module') or identifiers['module']['inlineNumba']
	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeTheorem2(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write a counting module restricted to the initial fold-group search.

	(AI generated docstring)

	You can use this function to derive the Theorem 2 counting variant from `astModule`.
	The function inlines counting, changes the active-leaf loop threshold to four, doubles
	the count after that loop, and adjusts matching control flow. A configured dispatcher
	calls a generated state initializer before counting.

	The function also removes the statements for a leaf that no dimension constrains, which are
	the `if` statement that tests `not dimensionsUnconstrained`. Leaf 1 is the only such leaf, and
	the loop of the variant runs only while the active leaf is greater than four, so the variant
	never needs those statements.

	Source Pattern
	--------------
	The transformation rewrites the active-leaf comparisons and loop structure used by
	`mapFolding.algorithms.daoOfMapFolding`. The function finds the search loop by its test,
	`0 < leaf1ndex`, where `leaf1ndex` is an attribute of the state parameter. The equivalent test
	`leaf1ndex > 0` does not match.

	Parameters
	----------
	astModule : ast.Module
		Source module syntax expected by this transformation; generation may modify the supplied
		nodes.
	identifiers : Default | None = None
		Identifier and destination defaults; a falsy value selects the defaults used by this
		generator.
	**override : Unpack[DefaultOverride]
		Overrides for callable and counting identifiers, dispatcher, initializer names, module name,
		package, and writer settings.

	Returns
	-------
	pathFilename : PurePath
		Path to the generated Python module written by the transformation.

	Warns
	-----
	UserWarning
		If the function cannot find the search loop. The function still writes the module, but the
		module counts without Theorem 2, so the module gives the correct total more slowly.

	Examples
	--------
	The module `mapFolding.kitAST.mapFolding.makeModules` uses this call.

		```python
		makeTheorem2(getModule(identifiers=defaultMapFolding), defaultMapFolding)
		```
	"""
	identifiers = identifiers or defaultMapFolding
	名CallableSource: str = override.get('名CallableSource') or identifiers['function']['counting']
	名Callable: str = override.get('名Callable') or identifiers['function'].get('counting') or 名CallableSource
	名CallableDispatcherSource: str = override.get('名CallableDispatcherSource') or identifiers['function']['dispatcher']
	名CallableInitializeState: str = override.get('名CallableInitializeState') or identifiers['function']['initializeState']
	名Counting: str = override.get('名Counting') or identifiers['variable']['counting']
	logicalPathInitializeState: identifierDotAttribute = getLogicalPath(
		override.get('名Package') or identifiers['module']['package']
		, override.get('logicalPathInfix') or identifiers['logicalPath']['synthetic']
		, override.get('名ModuleInitializeState') or identifiers['module']['initializeState']
	)

	renameFunctionDef(名CallableSource, 名Callable, astModule)
	renameName(名CallableSource, 名Callable, astModule)

	ingredientsFunction = IngredientsFunction(inlineFunctionDef(名Callable, astModule), LedgerOfImports(astModule))
	名DataclassInstance: str = raiseIfNone(NodeTourist(Be.arg, DOT.arg).captureLastMatch(ingredientsFunction.astFunctionDef))

	doubleTheCount: ast.stmt = Make.AugAssign(Make.Attribute(Make.Name(名DataclassInstance), 名Counting, context=Make.Store()), Make.Mult(), Make.Constant(2))
	findThisSearch = IfThis.isWhile0LessThanAttributeNamespaceIdentifier(名DataclassInstance, 'leaf1ndex')
	if NodeTourist(findThisSearch, Then.extractIt).captureLastMatch(ingredientsFunction.astFunctionDef) is None:
		message: str = f"I could not find `while 0 < {名DataclassInstance}.leaf1ndex` in `{名CallableSource}`, so I am writing `{名Callable}` without Theorem 2."
		warn(message, stacklevel=2)

	NodeChanger(
		findThis=findThisSearch
		, doThat=Grab.andDoAllOf([
			Grab.testAttribute(Grab.leftAttribute(Then.replaceWith(Make.Constant(4))))
			, NodeChanger(IfThis.isIf0LessThanAttributeNamespaceIdentifier(名DataclassInstance, 'leaf1ndex'), DOT.body).visit
			, NodeChanger(IfThis.isIfUnaryNotAttributeNamespaceIdentifier(名DataclassInstance, 'dimensionsUnconstrained'), Then.removeIt).visit
			, NodeChanger(IfThis.is0LessThanAttributeNamespaceIdentifier(名DataclassInstance, 'leaf1ndex'), Then.removeIt).visit
			, NodeChanger(IfThis.isAttributeNamespaceIdentifierLessThanOrEqual0(名DataclassInstance, 'leaf1ndex'), Then.removeIt).visit
			, Grab.orelseAttribute(methodcaller('__add__', [doubleTheCount]))
		])
	).visit(ingredientsFunction.astFunctionDef)

	ingredientsDispatcher: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableDispatcherSource)
	ingredientsDispatcher.imports.addImportFrom_asStr(logicalPathInitializeState, 名CallableInitializeState)
	NodeChanger(
		findThis=Be.Assign.valueIs(IfThis.isCallIdentifier(名Callable))
		, doThat=Then.insertThisAbove([Make.Assign([Make.Name(名DataclassInstance, Make.Store())]
			, Make.Call(Make.Name(名CallableInitializeState), [Make.Name(名DataclassInstance)]))])
	).visit(ingredientsDispatcher.astFunctionDef)

	ingredientsModule = IngredientsModule([ingredientsFunction, ingredientsDispatcher])

	名Module: str = override.get('名Module') or identifiers['module']['theorem2']
	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeTheorem2Numba(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write a Numba counting module from a Theorem 2 source variant.

	(AI generated docstring)

	You can use this function to inline a Theorem 2 counting function, replace the state object
	with individual field parameters, remove unused parameters, and add Numba compilation.
	A configured dispatcher is adapted to the field argument and return contract.

	Parameters
	----------
	astModule : ast.Module
		Source module syntax expected by this transformation; generation may modify the supplied
		nodes.
	identifiers : Default | None = None
		Identifier and destination defaults; a falsy value selects the defaults used by this
		generator.
	**override : Unpack[DefaultOverride]
		Overrides for source and target callable identifiers, dispatcher source, dataclass module,
		class and instance identifiers, compiler options, module name, and writer settings.

	Returns
	-------
	pathFilename : PurePath
		Path to the generated Python module written by the transformation.

	Examples
	--------
	The module `mapFolding.kitAST.mapFolding.makeModules` uses this call.

		```python
		makeTheorem2Numba(parsePathFilename2astModule(pathFilename), defaultMapFolding)
		```
	"""
	identifiers = identifiers or defaultMapFolding
	override['名CallableSource'] = (
		override.get('名CallableSource')
		or identifiers['function'].get('theorem2')
		or identifiers['function']['counting']
	)
	override['名Callable'] = override.get('名Callable') or identifiers['function'].get('theorem2Numba') or override['名CallableSource']
	override['名Module'] = override.get('名Module') or identifiers['module']['theorem2Numba']
	return makeInlineNumba(astModule, identifiers, **override)

def makeInlineParallelNumba(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write a counting module with compiled workers and a process dispatcher.

	(AI generated docstring)

	You can use this function to derive counting workers that accept individual fields and
	compile through Numba. The generated dispatcher creates one state per task division,
	submits each state to a process executor, gathers results, and returns the total fold
	count with the completed states.

	Parallel State
	--------------
	The companion state class appends `Parallel` to the source dataclass identifier.
	The transformation adds fields declared only by that class, then partitions work using
	`taskDivisions` and `task次`. Generation expects the source gap-counting loop and
	a dispatcher whose assigned counting calls can be adapted.

	Parameters
	----------
	astModule : ast.Module
		Source module syntax expected by this transformation; generation may modify the supplied
		nodes.
	identifiers : Default | None = None
		Identifier and destination defaults; a falsy value selects the defaults used by this
		generator.
	**override : Unpack[DefaultOverride]
		Overrides for source and target counting and dispatcher identifiers, dataclass module and
		parallel class, state instance, counting field, compiler options, module name, and writer settings.

	Returns
	-------
	pathFilename : PurePath
		Path to the generated Python module written by the transformation.

	Examples
	--------
	The module `mapFolding.kitAST.mapFolding.makeModules` uses this call.

		```python
		makeInlineParallelNumba(getModule(identifiers=defaultMapFolding), defaultMapFolding)
		```
	"""
	identifiers = identifiers or defaultMapFolding
	名CallableSource: str = override.get('名CallableSource') or identifiers['function']['counting']
	名Callable: str = override.get('名Callable') or identifiers['function'].get('inlineParallelNumba') or 名CallableSource
	名CallableDispatcherSource: str = override.get('名CallableDispatcherSource') or identifiers['function']['dispatcher']
	名CallableDispatcher: str = override.get('名CallableDispatcher') or identifiers['function'].get('inlineParallelDispatcher') or 名CallableDispatcherSource
	名Counting: str = override.get('名Counting') or identifiers['variable']['counting']
	logicalPathDataclass: identifierDotAttribute = (
		override.get('logicalPathDataclass')
		or getLogicalPath(identifiers['module']['package'], None, identifiers['module']['dataBasket'])
	)
	名Dataclass: str = override.get('名Dataclass') or identifiers['variable']['stateDataclass']
	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']
	名DataclassParallel: str = override.get('名DataclassParallel') or identifiers['variable']['stateDataclassParallel']
	shatteredDataclass: ShatteredDataclass = shatterDataclass(logicalPathDataclass, 名DataclassParallel, 名DataclassInstance)

	renameName(名Dataclass, 名DataclassParallel, astModule)
	renameAlias(名Dataclass, 名DataclassParallel, astModule)
	renameFunctionDef(名CallableSource, 名Callable, astModule)
	renameName(名CallableSource, 名Callable, astModule)

	ingredientsFunction = IngredientsFunction(inlineFunctionDef(名Callable, astModule), LedgerOfImports(astModule))
	ingredientsFunction.imports.update(shatteredDataclass.imports)
	ingredientsFunction = removeDataclass(ingredientsFunction, shatteredDataclass)

	findThis = Be.While.testIs(Be.Compare.leftIs(IfThis.isNameIdentifier('leafConnectee')))
	boxOfStatements: Sequence[ast.stmt] = raiseIfNone(NodeTourist(findThis, DOT.body).captureLastMatch(ingredientsFunction.astFunctionDef))
	taskIsMine: ast.expr = Make.Or.join([
		Make.Compare(Make.Name('leaf1ndex'), [Make.NotEq()], [Make.Name('taskDivisions')])
		, Make.Compare(Make.Mod.join([Make.Name('leafConnectee'), Make.Name('taskDivisions')]), [Make.Eq()], [Make.Name('task次')])
	])
	NodeChanger(findThis, Grab.bodyAttribute(Then.replaceWith([Make.If(taskIsMine, boxOfStatements[:-1]), boxOfStatements[-1]]))
	).visit(ingredientsFunction.astFunctionDef)

	ingredientsFunction.removeUnusedParameters()
	ingredientsFunction = decorateCallableWithNumba(ingredientsFunction, identifiers, **override)

	unRepackDataclass: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableDispatcherSource)
	renameFunctionDef(名CallableDispatcherSource, 'unRepack' + 名DataclassParallel, unRepackDataclass.astFunctionDef)
	unRepackDataclass.imports.update(shatteredDataclass.imports)
	unRepackDataclass = toFieldsToCallToDataclass(unRepackDataclass, 名Callable, shatteredDataclass)
	boxOfFields: list[ast.expr] = list(map(Make.Name, map(DOT.arg, ingredientsFunction.astFunctionDef.args.args)))
	NodeChanger(
		findThis=Be.Assign.valueIs(IfThis.isCallIdentifier(名Callable))
		, doThat=Then.replaceWith(Make.Assign([Make.Tuple(boxOfFields, Make.Store())], Make.Call(Make.Name(名Callable), boxOfFields)))
	).visit(unRepackDataclass.astFunctionDef)

	ImaIndent: str = '\t'
	ingredientsDoTheNeedful: IngredientsFunction = IngredientsFunction(
		astFunctionDef=Make.FunctionDef(名CallableDispatcher
			, argumentSpecification=Make.arguments(list_arg=[Make.arg(名DataclassInstance, annotation=Make.Name(名DataclassParallel)), Make.arg('concurrencyLimit', annotation=Make.Name('int'))])
			, body=[Make.Expr(Make.Constant(f'Count the foldings of the map in `{名DataclassInstance}` in concurrent processes.\n\n'
					f'{ImaIndent}(AI generated docstring)\n\n'
					f'{ImaIndent}Each of the `{名DataclassInstance}.taskDivisions` tasks counts part of the groups of foldings in its own process.\n\n'
					f'{ImaIndent}Parameters\n{ImaIndent}----------\n'
					f'{ImaIndent}{名DataclassInstance} : {名DataclassParallel}\n{ImaIndent}{ImaIndent}An initialized insertion search.\n'
					f'{ImaIndent}concurrencyLimit : int\n{ImaIndent}{ImaIndent}Maximum number of worker processes.\n\n'
					f'{ImaIndent}Returns\n{ImaIndent}-------\n'
					f'{ImaIndent}totalFolds : int\n{ImaIndent}{ImaIndent}Number of foldings of the map.\n'
					f'{ImaIndent}boxOfStatesParallel : list[{名DataclassParallel}]\n{ImaIndent}{ImaIndent}Completed insertion search of each task.\n{ImaIndent}'))
				, Make.Assign([Make.Name('stateParallel', Make.Store())], value=Make.Call(Make.Name('deepcopy'), listParameters=[Make.Name(名DataclassInstance)]))
				, Make.AnnAssign(Make.Name('boxOfStatesParallel', Make.Store()), annotation=Make.Subscript(value=Make.Name('list'), slice=Make.Name(名DataclassParallel))
					, value=Make.Mult.join([Make.List([Make.Name('stateParallel')]), Make.Attribute(Make.Name('stateParallel'), 'taskDivisions')]))
				, Make.AnnAssign(Make.Name('groupsOfTotalFolds', Make.Store()), annotation=Make.Name('int'), value=Make.Constant(value=0))

				, Make.AnnAssign(Make.Name('dictionaryConcurrency', Make.Store()), annotation=Make.Subscript(value=Make.Name('dict'), slice=Make.Tuple([Make.Name('int'), Make.Subscript(value=Make.Name('ConcurrentFuture'), slice=Make.Name(名DataclassParallel))])), value=Make.Dict())
				, Make.With(items=[Make.withitem(context_expr=Make.Call(Make.Name('ProcessPoolExecutor'), listParameters=[Make.Name('concurrencyLimit')]), optional_vars=Make.Name('concurrencyManager', Make.Store()))]
					, body=[Make.For(Make.Name('indexSherpa', Make.Store()), iter=Make.Call(Make.Name('range'), listParameters=[Make.Attribute(Make.Name('stateParallel'), 'taskDivisions')])
							, body=[Make.Assign([Make.Name(名DataclassInstance, Make.Store())], value=Make.Call(Make.Name('deepcopy'), listParameters=[Make.Name('stateParallel')]))
								, Make.Assign([Make.Attribute(Make.Name(名DataclassInstance), 'task次', context=Make.Store())], value=Make.Name('indexSherpa'))
								, Make.Assign([Make.Subscript(Make.Name('dictionaryConcurrency'), slice=Make.Name('indexSherpa'), context=Make.Store())], value=Make.Call(Make.Attribute(Make.Name('concurrencyManager'), 'submit'), listParameters=[Make.Name(unRepackDataclass.astFunctionDef.name), Make.Name(名DataclassInstance)]))])
						, Make.For(Make.Name('indexSherpa', Make.Store()), iter=Make.Call(Make.Name('range'), listParameters=[Make.Attribute(Make.Name('stateParallel'), 'taskDivisions')])
							, body=[Make.Assign([Make.Subscript(Make.Name('boxOfStatesParallel'), slice=Make.Name('indexSherpa'), context=Make.Store())], value=Make.Call(Make.Attribute(Make.Subscript(Make.Name('dictionaryConcurrency'), slice=Make.Name('indexSherpa')), 'result')))
								, Make.AugAssign(Make.Name('groupsOfTotalFolds', Make.Store()), op=Make.Add(), value=Make.Attribute(Make.Subscript(Make.Name('boxOfStatesParallel'), slice=Make.Name('indexSherpa')), 名Counting))])])

				, Make.AnnAssign(Make.Name('totalFolds', Make.Store()), annotation=Make.Name('int'), value=Make.Mult.join([Make.Name('groupsOfTotalFolds'), Make.Attribute(Make.Name('stateParallel'), 'totalLeaves')]))
				, Make.Return(Make.Tuple([Make.Name('totalFolds'), Make.Name('boxOfStatesParallel')]))]
			, returns=Make.Subscript(Make.Name('tuple'), slice=Make.Tuple([Make.Name('int'), Make.Subscript(Make.Name('list'), slice=Make.Name(名DataclassParallel))])))
		, imports=LedgerOfImports(Make.Module([Make.ImportFrom('concurrent.futures', list_alias=[Make.alias('Future', asName='ConcurrentFuture'), Make.alias('ProcessPoolExecutor')]),
			Make.ImportFrom('copy', list_alias=[Make.alias('deepcopy')]),
			Make.ImportFrom('multiprocessing', list_alias=[Make.alias('set_start_method', asName='multiprocessing_set_start_method')])])
		)
	)

	ingredientsModule = IngredientsModule([ingredientsFunction, unRepackDataclass, ingredientsDoTheNeedful]
		, prologue=Make.Module([Make.If(Make.Compare(Make.Name('__name__'), [Make.Eq()], [Make.Constant('__main__')])
			, [Make.Expr(Make.Call(Make.Name('multiprocessing_set_start_method'), [Make.Constant('spawn')]))])])
	)
	ingredientsModule.removeImportFromModule('numpy')

	名Module: str = override.get('名Module') or identifiers['module']['countParallelNumba']
	return toDisk(ingredientsModule, identifiers, override, 名Module)
