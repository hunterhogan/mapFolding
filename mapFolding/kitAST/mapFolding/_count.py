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
	trimTheorem2
		Write a Theorem 2 variant with unconstrained-dimension branches removed.
"""
from __future__ import annotations

from astToolkit import Be, DOT, Grab, hasDOTbody, Make, NodeChanger, NodeTourist, Then
from astToolkit.changeDef import inlineFunctionDef
from hunterMakesPy import raiseIfNone
from mapFolding.kitAST import (
	astModuleToIngredientsFunction, IfThis, IngredientsFunction, IngredientsModule, LedgerOfImports, renameName, toDisk)
from mapFolding.kitAST.dataclasses import removeDataclass, shatterDataclass, ShatteredDataclass, toFieldsToCallToDataclass
from mapFolding.kitAST.numba.kitNumba import decorateCallableWithNumba, ParametersNumba, parametersNumbaDefault
from mapFolding.kitAST.paths import getLogicalPath
from mapFolding.kitAST.theSSOT import default, defaultMapFolding
from typing import TYPE_CHECKING
import ast
import operator

if TYPE_CHECKING:
	from collections.abc import Sequence
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from typing import Unpack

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
	名CallableDispatcherSource: str | None = override.get('名CallableDispatcherSource') or identifiers['function'].get('dispatcher')
	parametersNumba: ParametersNumba = override.get('parametersNumba', parametersNumbaDefault)

	ingredientsFunction = IngredientsFunction(inlineFunctionDef(名CallableSource, astModule), LedgerOfImports(astModule))
	ingredientsFunction.astFunctionDef.name = 名Callable

	logicalPathDataclass: identifierDotAttribute = (
		override.get('logicalPathDataclass')
		or getLogicalPath(identifiers['module']['package'], None, identifiers['module']['dataBasket'])
	)
	名Dataclass: str = override.get('名Dataclass') or identifiers['variable']['stateDataclass']
	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']
	shatteredDataclass: ShatteredDataclass = shatterDataclass(logicalPathDataclass, 名Dataclass, 名DataclassInstance)

	ingredientsFunction.imports.update(shatteredDataclass.imports)
	ingredientsFunction: IngredientsFunction = removeDataclass(ingredientsFunction, shatteredDataclass)
	ingredientsFunction.removeUnusedParameters()
	ingredientsFunction = decorateCallableWithNumba(ingredientsFunction, identifiers, parametersNumba=parametersNumba
		, logicalPathNumba=override.get('logicalPathNumba', identifiers['logicalPath']['numba'])
		, 名CallableDecorator=override.get('名CallableDecorator', identifiers['function']['numbaDecorator']))

	ingredientsModule = IngredientsModule(ingredientsFunction, docstring=(
		'Count with a Numba-compiled counting function whose parameters are the fields of the state.\n\n(AI generated docstring)\n\n'
		'`mapFolding.kitAST.mapFolding._count.makeInlineNumba` generates this module.\n'
		'Regenerate the module instead of editing it.\n'))

	if 名CallableDispatcherSource is not None:

		ingredientsFunctionDispatcher: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableDispatcherSource)
		ingredientsFunctionDispatcher.imports.update(shatteredDataclass.imports)
		名CallableTarget = ingredientsFunction.astFunctionDef.name
		NodeChanger(
			findThis=Be.Call.funcIs(Be.Name.idIs(IfThis.isIdentifier(名CallableSource)))
			, doThat=Grab.funcAttribute(Grab.idAttribute(Then.replaceWith(名CallableTarget)))
		).visit(ingredientsFunctionDispatcher.astFunctionDef)
		ingredientsFunctionDispatcher = toFieldsToCallToDataclass(ingredientsFunctionDispatcher, 名CallableTarget, shatteredDataclass)
		astTuple: ast.Tuple = raiseIfNone(NodeTourist[ast.Return, ast.Tuple](Be.Return.valueIs(Be.Tuple), doThat=Then.extractIt(DOT.value)).captureLastMatch(ingredientsFunction.astFunctionDef))
		astTuple.ctx = Make.Store()

		changeAssignCallToTarget = NodeChanger(
			findThis=Be.Assign.valueIs(IfThis.isCallIdentifier(名CallableTarget))
			, doThat=Then.replaceWith(Make.Assign([astTuple], value=Make.Call(Make.Name(名CallableTarget), astTuple.elts))))
		changeAssignCallToTarget.visit(ingredientsFunctionDispatcher.astFunctionDef)

		ingredientsModule.appendIngredientsFunction(ingredientsFunctionDispatcher)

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

	Source Pattern
	--------------
	The transformation rewrites the active-leaf comparisons and loop structure used by
	`mapFolding.algorithms.daoOfMapFolding`.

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

	Examples
	--------
	The module `mapFolding.kitAST.mapFolding.makeModules` uses this call.

		```python
		makeTheorem2(getModule(identifiers=defaultMapFolding), defaultMapFolding)
		```
	"""
	identifiers = identifiers or default
	名CallableSource: str = override.get('名CallableSource') or identifiers['function']['counting']
	名Callable: str = override.get('名Callable') or identifiers['function'].get('counting') or 名CallableSource
	名Counting: str = override.get('名Counting') or identifiers['variable']['counting']

	ingredientsFunction = IngredientsFunction(inlineFunctionDef(名CallableSource, astModule), LedgerOfImports(astModule))
	ingredientsFunction.astFunctionDef.name = 名Callable

	名dataclassInstance: str = raiseIfNone(NodeTourist[ast.arg, str](Be.arg, Then.extractIt(DOT.arg)).captureLastMatch(ingredientsFunction.astFunctionDef))

	doubleTheCount: ast.AugAssign = Make.AugAssign(Make.Attribute(Make.Name(名dataclassInstance), 名Counting), Make.Mult(), Make.Constant(2))

	findThisWhile0 = IfThis.isWhileAttributeNamespaceIdentifierGreaterThan0(名dataclassInstance, 'leaf1ndex')
	findThisIf0 = IfThis.isIfAttributeNamespaceIdentifierGreaterThan0(名dataclassInstance, 'leaf1ndex')

	findThis = Be.While.orelseIs(lambda ImaList: ImaList)
	doThat = Grab.orelseAttribute(Grab.index(0, Then.insertThisBelow([doubleTheCount])))
	changer = NodeChanger(findThis, doThat).visit
	findThis = findThisWhile0
	doThat = changer
	NodeChanger(findThis, doThat).visit(ingredientsFunction.astFunctionDef)

	findThis = Be.While.orelseIs(operator.not_)
	doThat = Grab.orelseAttribute(Then.replaceWith([doubleTheCount]))
	changer = NodeChanger(findThis, doThat).visit
	findThis = findThisWhile0
	doThat = changer
	NodeChanger(findThis, doThat).visit(ingredientsFunction.astFunctionDef)

	NodeChanger(
		findThis=findThisWhile0
		, doThat=Grab.testAttribute(Grab.comparatorsAttribute(Then.replaceWith([Make.Constant(4)])))
	).visit(ingredientsFunction.astFunctionDef)

	insertLeaf = NodeTourist[ast.If, list[ast.stmt]](
		findThis=findThisIf0
		, doThat=Then.extractIt(DOT.body)
	).captureLastMatch(ingredientsFunction.astFunctionDef)
	NodeChanger(
		findThis=findThisIf0
		, doThat=Then.replaceWith(insertLeaf)
	).visit(ingredientsFunction.astFunctionDef)

	findThis_leftIsDOTleaf1ndex = Be.Compare.leftIs(IfThis.isAttributeNamespaceIdentifier(名dataclassInstance, 'leaf1ndex'))
	findThis_comparatorsIs0 = Be.Compare.comparatorsIs(Be.at(0, IfThis.isConstant_value(0)))

#========== isAttributeNamespaceIdentifierGreaterThan0 ======
	findThis = findThis_leftIsDOTleaf1ndex
	doThat = NodeChanger(Be.Compare.opsIs(Be.at(0, Be.Gt)), NodeChanger(findThis_comparatorsIs0, Then.removeIt).visit).visit
	NodeChanger(findThis, doThat).visit(ingredientsFunction.astFunctionDef)

#========== isAttributeNamespaceIdentifierLessThanOrEqual0 ======
	findThis = findThis_leftIsDOTleaf1ndex
	doThat = NodeChanger(Be.Compare.opsIs(Be.at(0, Be.LtE)), Then.removeIt).visit
	NodeChanger(findThis, doThat).visit(ingredientsFunction.astFunctionDef)

	ingredientsModule = IngredientsModule(ingredientsFunction, docstring=(
		'Count with the counting function specialized by Theorem 2.\n\n(AI generated docstring)\n\n'
		'`mapFolding.kitAST.mapFolding._count.makeTheorem2` generates this module.\n'
		'Regenerate the module instead of editing it.\n'))
	del ingredientsFunction

	logicalPathInfix: identifierDotAttribute = override.get('logicalPathInfix') or identifiers['logicalPath']['synthetic']
	名Package: str = override.get('名Package') or identifiers['module']['package']

	名CallableDispatcherSource: str | None = override.get('名CallableDispatcherSource') or identifiers['function'].get('dispatcher')
	# DEVELOPMENT When `名CallableDispatcherSource` was a parameter, passing it signalled to modify the dispatcher.
	if 名CallableDispatcherSource is not None:
		ingredientsFunction: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableDispatcherSource)

		#Update calls to the original function name with the new function name
		NodeChanger(
			findThis=Be.Call.funcIs(Be.Name.idIs(IfThis.isIdentifier(名CallableSource)))
			, doThat=Grab.funcAttribute(Grab.idAttribute(Then.replaceWith(名Callable)))
		).visit(ingredientsFunction.astFunctionDef)

		名CallableInitializeState: str = override.get('名CallableInitializeState') or identifiers['function']['initializeState']
		AssignInitializedDataclass: ast.Assign = Make.Assign([Make.Name(名dataclassInstance)], value=Make.Call(Make.Name(名CallableInitializeState), [Make.Name(名dataclassInstance)]))

		#Insert the transitionOnGroupsOfFolds call before the counting call
		NodeChanger(Be.Assign.valueIs(IfThis.isCallIdentifier(名Callable)), Then.insertThisAbove([AssignInitializedDataclass])).visit(ingredientsFunction.astFunctionDef)

		名ModuleInitializeState: str = override.get('名ModuleInitializeState') or identifiers['module']['initializeState']
		dotModule: identifierDotAttribute = getLogicalPath(名Package, logicalPathInfix, 名ModuleInitializeState)
		ingredientsFunction.imports.addImportFrom_asStr(dotModule, 名CallableInitializeState)

		ingredientsModule.appendIngredientsFunction(ingredientsFunction)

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
	名CallableSource: str = override.get('名CallableSource') or identifiers['function'].get('theorem2Trimmed') or identifiers['function'].get('theorem2') or identifiers['function']['counting']
	名Callable: str = override.get('名Callable') or identifiers['function'].get('theorem2Numba') or 名CallableSource
	名CallableDispatcherSource: str | None = override.get('名CallableDispatcherSource') or identifiers['function'].get('dispatcher')
	parametersNumba: ParametersNumba = override.get('parametersNumba', parametersNumbaDefault)

	ingredientsFunction = IngredientsFunction(inlineFunctionDef(名CallableSource, astModule), LedgerOfImports(astModule))
	ingredientsFunction.astFunctionDef.name = 名Callable

	logicalPathDataclass: identifierDotAttribute = (
		override.get('logicalPathDataclass')
		or getLogicalPath(identifiers['module']['package'], None, identifiers['module']['dataBasket'])
	)
	名Dataclass: str = override.get('名Dataclass') or identifiers['variable']['stateDataclass']
	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']

	shatteredDataclass: ShatteredDataclass = shatterDataclass(logicalPathDataclass, 名Dataclass, 名DataclassInstance)

	ingredientsFunction.imports.update(shatteredDataclass.imports)
	ingredientsFunction: IngredientsFunction = removeDataclass(ingredientsFunction, shatteredDataclass)
	ingredientsFunction.removeUnusedParameters()
	ingredientsFunction = decorateCallableWithNumba(ingredientsFunction, identifiers, parametersNumba=parametersNumba
		, logicalPathNumba=override.get('logicalPathNumba', identifiers['logicalPath']['numba'])
		, 名CallableDecorator=override.get('名CallableDecorator', identifiers['function']['numbaDecorator']))

	ingredientsModule = IngredientsModule(ingredientsFunction, docstring=(
		'Count with a Numba-compiled Theorem 2 counting function that takes the state fields as parameters.\n\n(AI generated docstring)\n\n'
		'`mapFolding.kitAST.mapFolding._count.makeTheorem2Numba` generates this module.\n'
		'Regenerate the module instead of editing it.\n'))
	ingredientsModule.removeImportFromModule('numpy')

	if 名CallableDispatcherSource is not None:
		ingredientsFunctionDispatcher: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableDispatcherSource)
		ingredientsFunctionDispatcher.imports.update(shatteredDataclass.imports)
		名CallableTarget = ingredientsFunction.astFunctionDef.name
		NodeChanger(
			findThis=Be.Call.funcIs(Be.Name.idIs(IfThis.isIdentifier(名CallableSource)))
			, doThat=Grab.funcAttribute(Grab.idAttribute(Then.replaceWith(名CallableTarget)))
		).visit(ingredientsFunctionDispatcher.astFunctionDef)
		ingredientsFunctionDispatcher = toFieldsToCallToDataclass(ingredientsFunctionDispatcher, 名CallableTarget, shatteredDataclass)
		astTuple: ast.Tuple = raiseIfNone(NodeTourist[ast.Return, ast.Tuple](Be.Return.valueIs(Be.Tuple), doThat=Then.extractIt(DOT.value)).captureLastMatch(ingredientsFunction.astFunctionDef))
		astTuple.ctx = Make.Store()

		changeAssignCallToTarget = NodeChanger(
			findThis=Be.Assign.valueIs(IfThis.isCallIdentifier(名CallableTarget))
			, doThat=Then.replaceWith(Make.Assign([astTuple], value=Make.Call(Make.Name(名CallableTarget), astTuple.elts))))
		changeAssignCallToTarget.visit(ingredientsFunctionDispatcher.astFunctionDef)

		ingredientsModule.appendIngredientsFunction(ingredientsFunctionDispatcher)

	ingredientsModule.removeImportFromModule('numpy')

	名Module: str = override.get('名Module') or identifiers['module']['theorem2Numba']

	return toDisk(ingredientsModule, identifiers, override, 名Module)

def trimTheorem2(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write a Theorem 2 variant with unconstrained-dimension branches removed.

	(AI generated docstring)

	You can use this function to derive a counting variant that assumes dimension constraints
	already hold. The function removes conditionals testing the negation of the state
	`dimensionsUnconstrained` attribute and updates a configured dispatcher to the target name.

	Parameters
	----------
	astModule : ast.Module
		Source module syntax expected by this transformation; generation may modify the supplied
		nodes.
	identifiers : Default | None = None
		Identifier and destination defaults; a falsy value selects the defaults used by this
		generator.
	**override : Unpack[DefaultOverride]
		Overrides for source and target callable identifiers, dispatcher source, module name, and
		writer settings.

	Returns
	-------
	pathFilename : PurePath
		Path to the generated Python module written by the transformation.

	Examples
	--------
	The module `mapFolding.kitAST.mapFolding.makeModules` uses this call.

		```python
		trimTheorem2(parsePathFilename2astModule(pathFilename), defaultMapFolding)
		```
	"""
	identifiers = identifiers or default
	名CallableSource: str = override.get('名CallableSource') or identifiers['function'].get('theorem2') or identifiers['function']['counting']
	名Callable: str = override.get('名Callable') or identifiers['function'].get('theorem2Trimmed') or 名CallableSource
	名CallableDispatcherSource: str | None = override.get('名CallableDispatcherSource') or identifiers['function'].get('dispatcher')

	ingredientsFunction = IngredientsFunction(inlineFunctionDef(名CallableSource, astModule), LedgerOfImports(astModule))
	ingredientsFunction.astFunctionDef.name = 名Callable

	名DataclassInstance: str = raiseIfNone(NodeTourist[ast.arg, str](Be.arg, Then.extractIt(DOT.arg)).captureLastMatch(ingredientsFunction.astFunctionDef))

	NodeChanger(
		findThis=IfThis.isIfUnaryNotAttributeNamespaceIdentifier(名DataclassInstance, 'dimensionsUnconstrained')
		, doThat=Then.removeIt
	).visit(ingredientsFunction.astFunctionDef)

	ingredientsModule = IngredientsModule(ingredientsFunction, docstring=(
		'Count with the Theorem 2 counting function without the branches for unconstrained dimensions.\n\n(AI generated docstring)\n\n'
		'`mapFolding.kitAST.mapFolding._count.trimTheorem2` generates this module.\n'
		'Regenerate the module instead of editing it.\n'))
	ingredientsModule.removeImportFromModule('numpy')

	if 名CallableDispatcherSource is not None:
		ingredientsFunctionDispatcher: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableDispatcherSource)
		名CallableTarget = ingredientsFunction.astFunctionDef.name

		#Update any calls to the original function name with the new target function name
		NodeChanger(
			findThis=Be.Call.funcIs(Be.Name.idIs(IfThis.isIdentifier(名CallableSource)))
			, doThat=Grab.funcAttribute(Grab.idAttribute(Then.replaceWith(名CallableTarget)))
		).visit(ingredientsFunctionDispatcher.astFunctionDef)

		ingredientsModule.appendIngredientsFunction(ingredientsFunctionDispatcher)

	名Module: str = override.get('名Module') or identifiers['module']['theorem2Trimmed']

	return toDisk(ingredientsModule, identifiers, override, 名Module)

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
	parametersNumba: ParametersNumba = override.get('parametersNumba', parametersNumbaDefault)

	logicalPathDataclass: identifierDotAttribute = (
		override.get('logicalPathDataclass')
		or getLogicalPath(identifiers['module']['package'], None, identifiers['module']['dataBasket'])
	)
	名Dataclass: str = override.get('名Dataclass') or identifiers['variable']['stateDataclass']
	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']
	名DataclassParallel: identifierDotAttribute = override.get('名DataclassParallel') or identifiers['variable']['stateDataclassParallel']

	renameName(名Dataclass, 名DataclassParallel, astModule)
	NodeChanger(Be.alias.nameIs(IfThis.isIdentifier(名Dataclass))
		, Grab.nameAttribute(Then.replaceWith(名DataclassParallel))).visit(astModule)

	ingredientsFunction = IngredientsFunction(inlineFunctionDef(名CallableSource, astModule), LedgerOfImports(astModule))
	ingredientsFunction.astFunctionDef.name = 名Callable
	shatteredDataclassParallel: ShatteredDataclass = shatterDataclass(logicalPathDataclass, 名DataclassParallel, 名DataclassInstance)

	ingredientsFunction.imports.update(shatteredDataclassParallel.imports)
	ingredientsFunction: IngredientsFunction = removeDataclass(ingredientsFunction, shatteredDataclassParallel)

#-START add the parallel logic to the count function ------------------------------------------------

	findThis = Be.While.testIs(Be.Compare.leftIs(IfThis.isNameIdentifier('leafConnectee')))
	captureCountGapsCodeBlock: NodeTourist[ast.While, Sequence[ast.stmt]] = NodeTourist(findThis, doThat=Then.extractIt(DOT.body))
	countGapsCodeBlock: Sequence[ast.stmt] = raiseIfNone(captureCountGapsCodeBlock.captureLastMatch(ingredientsFunction.astFunctionDef))

	thisIsMyTaskIndexCodeBlock = Make.If(Make.Or.join([Make.Compare(Make.Name('leaf1ndex'), ops=[Make.NotEq()], comparators=[Make.Name('taskDivisions')])
				, Make.Compare(Make.Mod.join([Make.Name('leafConnectee'), Make.Name('taskDivisions')]), ops=[Make.Eq()], comparators=[Make.Name('task次')])
			]), body=list(countGapsCodeBlock[0:-1]))

	countGapsCodeBlockNew: list[ast.stmt] = [thisIsMyTaskIndexCodeBlock, countGapsCodeBlock[-1]]
	NodeChanger[ast.While, hasDOTbody](findThis, doThat=Grab.bodyAttribute(Then.replaceWith(countGapsCodeBlockNew))).visit(ingredientsFunction.astFunctionDef)

#-END add the parallel logic to the count function ------------------------------------------------

	ingredientsFunction.removeUnusedParameters()

	ingredientsFunction = decorateCallableWithNumba(ingredientsFunction, identifiers, parametersNumba=parametersNumba
		, logicalPathNumba=override.get('logicalPathNumba', identifiers['logicalPath']['numba'])
		, 名CallableDecorator=override.get('名CallableDecorator', identifiers['function']['numbaDecorator']))

#-START unpack/repack the dataclass function ------------------------------------------------
	unRepackDataclass: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableDispatcherSource)
	unRepackDataclass.astFunctionDef.name = 'unRepack' + 名DataclassParallel
	unRepackDataclass.imports.update(shatteredDataclassParallel.imports)
	名CallableTarget: identifierDotAttribute = ingredientsFunction.astFunctionDef.name
	NodeChanger(
		findThis=Be.Call.funcIs(Be.Name.idIs(IfThis.isIdentifier(名CallableSource)))
		, doThat=Grab.funcAttribute(Grab.idAttribute(Then.replaceWith(名CallableTarget)))
	).visit(unRepackDataclass.astFunctionDef)
	unRepackDataclass = toFieldsToCallToDataclass(unRepackDataclass, 名CallableTarget, shatteredDataclassParallel)

	astTuple: ast.Tuple = raiseIfNone(NodeTourist[ast.Return, ast.Tuple | None](Be.Return, Then.extractIt(DOT.value)).captureLastMatch(ingredientsFunction.astFunctionDef))
	astTuple.ctx = Make.Store()
	changeAssignCallToTarget: NodeChanger[ast.Assign, ast.Assign] = NodeChanger(
		findThis=Be.Assign.valueIs(IfThis.isCallIdentifier(名CallableTarget))
		, doThat=Then.replaceWith(Make.Assign([astTuple], value=Make.Call(Make.Name(名CallableTarget), astTuple.elts)))
	)
	changeAssignCallToTarget.visit(unRepackDataclass.astFunctionDef)
	ImaIndent: str = '    '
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
						, docstring=('Count map foldings in concurrent processes with a Numba-compiled counting function.\n\n'
							'(AI generated docstring)\n\n'
							'`mapFolding.kitAST.mapFolding._count.makeInlineParallelNumba` generates this module.\n'
							'Regenerate the module instead of editing it.\n')
						, prologue=Make.Module([Make.If(test=Make.Compare(left=Make.Name('__name__'), ops=[Make.Eq()], comparators=[Make.Constant('__main__')]), body=[Make.Expr(Make.Call(Make.Name('multiprocessing_set_start_method'), listParameters=[Make.Constant('spawn')]))])])
	)
	ingredientsModule.removeImportFromModule('numpy')
	名Module: str = override.get('名Module') or identifiers['module']['countParallelNumba']

	return toDisk(ingredientsModule, identifiers, override, 名Module)
