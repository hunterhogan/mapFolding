"""Generate the axis-meander counters from the axis source module and the meander algorithms.

(AI generated docstring)

You can regenerate the axis-meander counters in `mapFolding.synthesized.matrixMeanders`. An
axis-meander counter counts symmetric meanders by counting one half of each meander, as
`mapFolding.algorithms.matrixAxis` describes. The synthesizers start from the transfer step of
`mapFolding.algorithms.matrixMeanders` and add the functions of `mapFolding.algorithms.matrixAxis`,
which check whether a half joins its half-turn image. A pile counter cuts each meander along the
road, and a dead-end pile counter also follows the start of the strand of leaf 1 at a dead end. A
strip counter cuts each meander across the strip, and a strip-gap counter also follows the gap
through which the road leaves toward infinity. Each kind of counter has an orbit variant that
combines the counts of an arch code and its reflection. The pile counter also has a NumPy variant,
and the strip orbit counter has a Numba variant.
`makeModulesAxis` writes all of these modules.

The transformations change the supplied syntax trees, because the function definitions that they
transform belong to the supplied modules.

Contents
--------
Functions
	makeAxisPile
		Write the pile-axis counter.
	makeAxisPileDeadEnd
		Write the dead-end pile-axis counter.
	makeAxisPileNumPy
		Combine NumPy meander counting with pile-axis completion.
	makeAxisPileOrbit
		Combine reflection-orbit counting with pile-axis completion.
	makeAxisStrip
		Write the strip-axis counter.
	makeAxisStripGap
		Write the strip-gap counter from the strip-axis counter.
	makeAxisStripNumba
		Write the compiled strip counter from the strip orbit counter and its annex.
	makeCountAxis
		Make the meander counting function annotated with the axis-meander state.
	makeCountAxisPileDeadEnd
		Make the counting function of the dead-end pile-axis counter.
	makeCountAxisStrip
		Make the counting function of the strip-axis counter.
	makeDispatcherAxis
		Make the dispatcher that adds the joined halves of an axis-meander counter to the count.
	makeModulesAxis
		Write every axis-meander counter from the source modules of the package.
	makeOrbit
		Count each arch code and its reflection under one representative in a counting module.
	makeWalkDyckPathAlfa
		Make the Dyck-path walk that finds the partner of the first terminal of a strip arch code.
	makeWalkDyckPathZulu
		Make the Dyck-path walk that finds the partner of the last terminal of a strip arch code.
	markArcCode
		Carry a mark, packed beside each arch code, through the transitions of an analysis function.
"""

from __future__ import annotations

from astToolkit import Be, DOT, Grab, Make, NodeChanger, NodeTourist, Then
from astToolkit.changeDef import extractFunctionDef
from astToolkit.filesystem import parsePathFilename2astModule
from copy import deepcopy
from humpyToolz import compose, curry as syntacticCurry
from hunterMakesPy import raiseIfNone
from itertools import filterfalse
from mapFolding.kitAST import (
	annexFunctions, astModuleToIngredientsFunction, IfThis, IngredientsFunction, IngredientsModule, MakeCall, makeIngredientsModule,
	removeDocstringModule, removeDocstrings, removeFunctionDef, renameFunctionDef, renameName, toDisk)
from mapFolding.kitAST.numba.kitNumba import makeNumbaModule
from mapFolding.kitAST.paths import getLogicalPath, makePathFilenameModule
from mapFolding.kitAST.theSSOT import defaultMatrixAxis
from typing import TYPE_CHECKING
import ast
import operator

if TYPE_CHECKING:
	from mapFolding.kitAST.numba.kitNumba import ParametersNumba
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from typing import Unpack

parametersNumbaConcurrent: ParametersNumba = {'boundscheck': False, 'cache': True, 'error_model': 'numpy', 'nogil': True, 'nopython': True}
"""Access the compiler options of a function that runs in concurrent threads.

(AI generated docstring)

`nogil=True` lets the threads run at the same time. `inline='always'` is absent because Numba cannot
inline a function that calls itself.
"""

def makeWalkDyckPathAlfa(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> IngredientsFunction:
	"""Make the Dyck-path walk that finds the partner of the first terminal of a strip arch code.

	(AI generated docstring)

	You can adapt `walkDyckPath` of the meander algorithm to strip arch codes. `walkDyckPath` reads
	one side of a pile arch code, in which the terminals of the side occupy every other bit. A strip
	arch code, which `mapFolding.algorithms.matrixAxis` defines, holds a terminal in every bit, so the
	generated walk steps one bit at a time. For a strip arch code, the generated
	walk returns a mask with a single bit 1 at the terminal that closes the arch that terminal 0
	opens. The generated walk has neither the docstring nor the `cache` decorator of `walkDyckPath`.

	Parameters
	----------
	astModule : ast.Module
		Module that defines `walkDyckPath`, such as `mapFolding.algorithms.matrixMeanders`.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the source and generated functions. `None` and an empty mapping use
		`defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名CallableDyck` and `名CallableDyckAlfa` values replace the identifiers of the
		source walk and the generated walk.

	Returns
	-------
	ingredientsFunction : IngredientsFunction
		Generated walk and the imports of `astModule`.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名CallableDyck: str = override.get('名CallableDyck') or identifiers['function']['Dyck']
	名CallableDyckAlfa: str = override.get('名CallableDyckAlfa') or identifiers['function']['DyckAlfa']

	ingredientsFunction: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableDyck)
	removeDocstrings(ingredientsFunction.astFunctionDef)
	NodeChanger(Be.FunctionDef, Grab.andDoAllOf([Grab.nameAttribute(Then.replaceWith(名CallableDyckAlfa))
		, Grab.decorator_listAttribute(Then.replaceWith(list(filterfalse(IfThis.isNameIdentifier('cache'), ingredientsFunction.astFunctionDef.decorator_list))))])
	).visit(ingredientsFunction.astFunctionDef)
	NodeChanger(Be.AugAssign.opIs(Be.LShift), Grab.valueAttribute(Then.replaceWith(Make.Constant(1)))).visit(ingredientsFunction.astFunctionDef)
	return ingredientsFunction

def makeWalkDyckPathZulu(ingredientsFunctionDyckAlfa: IngredientsFunction, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> IngredientsFunction:
	"""Make the Dyck-path walk that finds the partner of the last terminal of a strip arch code.

	(AI generated docstring)

	You can mirror the walk that `makeWalkDyckPathAlfa` makes. The generated walk starts below the
	last terminal of a strip arch code and steps toward terminal 0, with the roles of the opening and
	closing terminals exchanged. For a strip arch code, the generated walk returns a mask with a
	single bit 1 at the terminal that opens the arch that the last terminal closes. The generated
	walk is a copy, so `ingredientsFunctionDyckAlfa` keeps its walk. The two `IngredientsFunction`
	objects share one ledger of imports, so an import that you add to one also appears in the other.

	Parameters
	----------
	ingredientsFunctionDyckAlfa : IngredientsFunction
		Walk that `makeWalkDyckPathAlfa` makes.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the generated function. `None` and an empty mapping use `defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		A nonempty `名CallableDyckZulu` value replaces the identifier of the generated walk.

	Returns
	-------
	ingredientsFunction : IngredientsFunction
		Generated walk and the ledger of imports of `ingredientsFunctionDyckAlfa`.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名CallableDyckZulu: str = override.get('名CallableDyckZulu') or identifiers['function']['DyckZulu']

	ingredientsFunction = IngredientsFunction(deepcopy(ingredientsFunctionDyckAlfa.astFunctionDef), ingredientsFunctionDyckAlfa.imports)
	名Parameter: str = raiseIfNone(NodeTourist(Be.arg, DOT.arg).captureLastMatch(ingredientsFunction.astFunctionDef.args))
	名Step: str = raiseIfNone(NodeTourist[ast.AugAssign, str | None](Be.AugAssign.opIs(Be.LShift)
		, NodeTourist(Be.Name, DOT.id).captureLastMatch).captureLastMatch(ingredientsFunction.astFunctionDef))
	astIf: ast.If = raiseIfNone(NodeTourist[ast.If, ast.If](Be.If, Then.extractIt).captureLastMatch(ingredientsFunction.astFunctionDef))

	NodeChanger(Be.FunctionDef, Grab.nameAttribute(Then.replaceWith(名CallableDyckZulu))).visit(ingredientsFunction.astFunctionDef)
	NodeChanger(Be.AnnAssign.targetIs(IfThis.isNameIdentifier(名Step)), Grab.valueAttribute(Then.replaceWith(Make.LShift.join([
		Make.Constant(1), Make.Sub.join([Make.Call(Make.Attribute(Make.Name(名Parameter), 'bit_length')), Make.Constant(2)])])))
	).visit(ingredientsFunction.astFunctionDef)
	NodeChanger(Be.AugAssign.opIs(Be.LShift), Grab.opAttribute(Then.replaceWith(Make.RShift()))).visit(ingredientsFunction.astFunctionDef)
	NodeChanger(Be.If, Grab.andDoAllOf([Grab.bodyAttribute(Then.replaceWith(astIf.orelse)), Grab.orelseAttribute(Then.replaceWith(astIf.body))])
	).visit(ingredientsFunction.astFunctionDef)
	return ingredientsFunction

def makeDispatcherAxis(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> IngredientsFunction:
	"""Make the dispatcher that adds the joined halves of an axis-meander counter to the count.

	(AI generated docstring)

	You can turn the dispatcher of the meander algorithm into the dispatcher of an axis-meander
	counter. The generated dispatcher first runs the counting function. After counting, each arch
	code in `state.lookupMeanders` describes a half of a symmetric meander at the cut. For each arch
	code, the dispatcher multiplies the count of the arch code by the number of orientations, the
	arch code and its reflection, that the `isHalfJoined…` function accepts. The dispatcher adds half
	of the sum of these products to `state.countAddend`, empties `state.lookupMeanders`, and returns
	the state. The generated dispatcher annotates the state as `StateMeandersAxis` and imports `add`
	and `mul`. The module that receives the dispatcher must define or import the counting function,
	the `isHalfJoined…` function, and the `reflectArcCode…` function.

	Parameters
	----------
	astModule : ast.Module
		Module that defines the meander dispatcher, such as `mapFolding.algorithms.matrixMeanders`.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the dispatcher, the state, and their modules. `None` and an empty mapping use
		`defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名CallableDispatcher`, `名CallableIsHalfJoined`, `名CallableReflect`, and
		`名DataclassInstance` values replace the identifiers of the dispatcher, the test of a half,
		the reflection, and the state. The test of a half and the reflection default to the functions
		for pile arch codes. A nonempty `名Package` value replaces the package of the
		`StateMeandersAxis` import.

	Returns
	-------
	ingredientsFunction : IngredientsFunction
		Generated dispatcher, the imports of `astModule`, and the added imports.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名CallableDispatcher: str = override.get('名CallableDispatcher') or identifiers['function']['dispatcher']
	名CallableIsHalfJoined: str = override.get('名CallableIsHalfJoined') or identifiers['function']['isHalfJoined']
	名CallableReflect: str = override.get('名CallableReflect') or identifiers['function']['reflect']
	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']
	名Package: str = override.get('名Package') or identifiers['module']['package']

	ingredientsFunction: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableDispatcher)
	removeDocstrings(ingredientsFunction.astFunctionDef)
	renameName(identifiers['variable']['stateDataclass'], identifiers['variable']['stateDataclassAxis'], ingredientsFunction.astFunctionDef)
	ingredientsFunction.imports.typeChecking.addImportFrom_asStr(getLogicalPath(名Package, identifiers['module']['dataBasket'])
		, identifiers['variable']['stateDataclassAxis'])
	ingredientsFunction.imports.addImportFrom_asStr('operator', 'add')
	ingredientsFunction.imports.addImportFrom_asStr('operator', 'mul')

	astAttributeLookup: ast.Attribute = Make.Attribute(Make.Name(名DataclassInstance), 'lookupMeanders')
	astCallKeys: ast.Call = Make.Call(Make.Attribute(astAttributeLookup, 'keys'))
	list_keywordStrict: list[ast.keyword] = [Make.keyword('strict', Make.Constant(value=True))]
	ast_exprJoined: ast.expr = Make.Call(Make.Name('map'), [Make.Name('add')
		, Make.Call(Make.Name('map'), [Make.Name(名CallableIsHalfJoined), astCallKeys])
		, Make.Call(Make.Name('map'), [Make.Name(名CallableIsHalfJoined), Make.Call(Make.Name('map'), [Make.Name(名CallableReflect), astCallKeys])])
	], list_keywordStrict)
	ast_exprCountAddend: ast.expr = Make.FloorDiv.join([Make.Call(Make.Name('sum'), [Make.Call(Make.Name('map'), [Make.Name('mul')
		, Make.Call(Make.Attribute(astAttributeLookup, 'values')), ast_exprJoined], list_keywordStrict)]), Make.Constant(2)])

	ast_exprReturned: ast.expr = raiseIfNone(NodeTourist[ast.Return, ast.expr | None](Be.Return, DOT.value).captureLastMatch(ingredientsFunction.astFunctionDef))
	NodeChanger(Be.Return, Then.replaceWith([
		Make.Assign([Make.Name(名DataclassInstance, Make.Store())], ast_exprReturned)
		, Make.AugAssign(Make.Attribute(Make.Name(名DataclassInstance), 'countAddend', context=Make.Store()), Make.Add(), ast_exprCountAddend)
		, Make.Assign([Make.Attribute(Make.Name(名DataclassInstance), 'lookupMeanders', context=Make.Store())], Make.Dict())
		, Make.Return(Make.Name(名DataclassInstance))
	])).visit(ingredientsFunction.astFunctionDef)
	return ingredientsFunction

def makeCountAxis(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> IngredientsFunction:
	"""Make the meander counting function annotated with the axis-meander state.

	(AI generated docstring)

	You can start an axis-meander counting function from the counting function of the meander
	algorithm. The generated function keeps the transfer step of the source function without its
	docstrings. The generated function annotates the state as `StateMeandersAxis`, which it imports
	for type checking. `makeCountAxisStrip` and `makeCountAxisPileDeadEnd` change the transfer step
	for their kinds of arch code.

	Parameters
	----------
	astModule : ast.Module
		Module that defines the meander counting function, such as
		`mapFolding.algorithms.matrixMeanders`.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the counting function, the state, and their modules. `None` and an empty
		mapping use `defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		A nonempty `名CallableCounting` value replaces the identifier of the counting function. A
		nonempty `名Package` value replaces the package of the `StateMeandersAxis` import.

	Returns
	-------
	ingredientsFunction : IngredientsFunction
		Generated counting function, the imports of `astModule`, and the added import.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名CallableCounting: str = override.get('名CallableCounting') or identifiers['function']['counting']
	名Package: str = override.get('名Package') or identifiers['module']['package']

	ingredientsFunction: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableCounting)
	removeDocstrings(ingredientsFunction.astFunctionDef)
	renameName(identifiers['variable']['stateDataclass'], identifiers['variable']['stateDataclassAxis'], ingredientsFunction.astFunctionDef)
	ingredientsFunction.imports.typeChecking.addImportFrom_asStr(getLogicalPath(名Package, identifiers['module']['dataBasket'])
		, identifiers['variable']['stateDataclassAxis'])
	return ingredientsFunction

def markArcCode(astFunctionDef: ast.FunctionDef, 名Mark: str, lookupMark: dict[str, str], lookupMarkFloor: dict[str, ast.expr], lookupMarkCeiling: dict[str, ast.expr]
	, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> list[ast.Assign]:
	"""Carry a mark, packed beside each arch code, through the transitions of an analysis function.

	(AI generated docstring)

	You can make an analysis function follow a mark, such as the start of a strand or a gap, together
	with the arch code. A marked arch code packs the mark below the arch code as
	`arcCode << arcCode.bit_length() | mark`, so the mark must fit in `arcCode.bit_length()` bits.
	The transformed function first separates the mark into the variable `名Mark`. Each variable that
	the function computes from `arcCode` and that `lookupMark` names gets a companion variable, which
	the same expression computes from `名Mark`. After each transition assigns `arcCodeAnalysis`, the
	transformed function computes the new mark from the same expression as the new arch code. In that
	expression, each variable of `lookupMark` becomes its companion, and each `|` or `^` term that
	contains no companion disappears. The transformed function then packs the new mark beside the new
	arch code and accumulates the count of the packed arch code. `lookupMarkFloor` and
	`lookupMarkCeiling` limit each transition that uses their variables to the marks between the
	bounds. The transformation changes `astFunctionDef` in place.

	Parameters
	----------
	astFunctionDef : ast.FunctionDef
		Function that analyzes one arch code and accumulates the count of each new arch code, such as
		the nested analysis function of `count`.
	名Mark : str
		Identifier of the variable that holds the mark.
	lookupMark : dict[str, str]
		Identifier of each variable that the function computes from `arcCode`, and the identifier of
		its companion variable. The key `arcCode` makes the whole mark the companion of the whole
		arch code.
	lookupMarkFloor : dict[str, ast.expr]
		Identifier of a variable, and the expression that the mark must exceed in each transition that
		uses the variable.
	lookupMarkCeiling : dict[str, ast.expr]
		Identifier of a variable, and the expression that the mark must stay below in each transition
		that uses the variable.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the arch-code variables. `None` and an empty mapping use `defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名ArcCode` and `名ArcCodeAnalysis` values replace the identifiers of the analyzed
		arch code and of the new arch code of each transition.

	Returns
	-------
	boxOfPack : list[ast.Assign]
		The statement of each transition that packs the new mark beside the new arch code, in the
		order of the transitions. The caller can change these statements in place.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名ArcCode: str = override.get('名ArcCode') or identifiers['variable']['arcCode']
	名ArcCodeAnalysis: str = override.get('名ArcCodeAnalysis') or identifiers['variable']['arcCodeAnalysis']

	findThisAccumulate = Be.If.testIs(Be.Compare.leftIs(IfThis.isNameIdentifier(名ArcCodeAnalysis)))
	boxOfIfAccumulate: list[ast.If] = []
	NodeChanger(findThisAccumulate, boxOfIfAccumulate.append).visit(astFunctionDef)

	findThisMarkAbsent = IfThis.matchesNeitherMeNorAnyDescendant(Be.Name.idIs(set(lookupMark.values()).__contains__))
	findThisTermLeftUnmarked = IfThis.isAllOf(Be.BinOp.opIs(IfThis.isAnyOf(Be.BitOr, Be.BitXor)), Be.BinOp.leftIs(findThisMarkAbsent))
	findThisTermRightUnmarked = IfThis.isAllOf(Be.BinOp.opIs(IfThis.isAnyOf(Be.BitOr, Be.BitXor)), Be.BinOp.rightIs(findThisMarkAbsent))
	removeTermLeftUnmarked = NodeChanger(findThisTermLeftUnmarked, DOT.right)
	removeTermRightUnmarked = NodeChanger(findThisTermRightUnmarked, DOT.left)
	substituteMark = NodeChanger(Be.Name.idIs(lookupMark.__contains__), Grab.idAttribute(lookupMark.__getitem__))
	substituteArcCode = NodeChanger(IfThis.isNameIdentifier(名ArcCode), Grab.idAttribute(Then.replaceWith(名Mark)))

	boxOfAnnAssign: list[ast.AnnAssign] = []
	NodeTourist(Be.AnnAssign.targetIs(Be.Name.idIs(lookupMark.__contains__)), Then.appendTo(boxOfAnnAssign)).visit(astFunctionDef)
	lookupReplacement: dict[ast.AST, list[ast.stmt]] = {}
	for astAnnAssign in boxOfAnnAssign:
		ast_exprValue: ast.expr = deepcopy(raiseIfNone(astAnnAssign.value))
		substituteArcCode.visit(ast_exprValue)
		lookupReplacement[astAnnAssign] = [astAnnAssign, Make.AnnAssign(Make.Name(lookupMark[raiseIfNone(NodeTourist(Be.Name, DOT.id).captureLastMatch(
			astAnnAssign.target))], Make.Store()), astAnnAssign.annotation, ast_exprValue)]

	boxOfMove: list[ast.Assign | ast.AnnAssign] = []
	NodeTourist(IfThis.isAnyOf(Be.Assign.targetsIs(Be.at(0, IfThis.isNameIdentifier(名ArcCodeAnalysis)))
		, Be.AnnAssign.targetIs(IfThis.isNameIdentifier(名ArcCodeAnalysis))), Then.appendTo(boxOfMove)).visit(astFunctionDef)
	boxOfPack: list[ast.Assign] = []
	boxOfIfGuard: list[ast.If] = []
	for astMove in boxOfMove:
		astExprMark: ast.Expr = Make.Expr(deepcopy(raiseIfNone(astMove.value)))
		substituteMark.visit(astExprMark)
		while NodeTourist(IfThis.isAnyOf(findThisTermLeftUnmarked, findThisTermRightUnmarked), Then.extractIt).captureLastMatch(astExprMark):
			removeTermRightUnmarked.visit(removeTermLeftUnmarked.visit(astExprMark))
		boxOfPack.append(Make.Assign([Make.Name(名ArcCodeAnalysis, Make.Store())], Make.BitOr.join([Make.LShift.join([Make.Name(名ArcCodeAnalysis)
			, Make.Call(Make.Attribute(Make.Name(名ArcCodeAnalysis), 'bit_length'))]), astExprMark.value])))
		list_ast_exprBound: list[ast.expr] = [*(ast_exprFloor for 名Floor, ast_exprFloor in lookupMarkFloor.items()
				if NodeTourist(IfThis.isNameIdentifier(名Floor), Then.extractIt).captureLastMatch(astMove))
			, Make.Name(名Mark)
			, *(ast_exprCeiling for 名Ceiling, ast_exprCeiling in lookupMarkCeiling.items()
				if NodeTourist(IfThis.isNameIdentifier(名Ceiling), Then.extractIt).captureLastMatch(astMove))]
		lookupReplacement[astMove] = [astMove, boxOfPack[-1], boxOfIfAccumulate[-1]]
		if 1 < len(list_ast_exprBound):
			boxOfIfGuard.append(Make.If(Make.Compare(list_ast_exprBound[0], [Make.Lt()] * (len(list_ast_exprBound) - 1), list_ast_exprBound[1:])
				, lookupReplacement[astMove]))
			lookupReplacement[astMove] = [boxOfIfGuard[-1]]
	NodeChanger(lookupReplacement.__contains__, lookupReplacement.__getitem__).visit(astFunctionDef)

	boxOfIf: list[ast.If] = []
	NodeTourist(Be.If.orelseIs(operator.not_), Then.appendTo(boxOfIf)).visit(astFunctionDef)
	lookupCollapse: dict[ast.AST, ast.stmt] = {astIf: Make.If(Make.And.join([astIf.test, astIfGuard.test]), astIfGuard.body)
		for astIf in boxOfIf for astIfGuard in boxOfIfGuard if astIf.body == [astIfGuard]}
	NodeChanger(lookupCollapse.__contains__, lookupCollapse.__getitem__).visit(astFunctionDef)

	NodeChanger(Be.FunctionDef, Grab.bodyAttribute([
		Make.AnnAssign(Make.Name(名Mark, Make.Store()), Make.Name('int'), Make.BitAnd.join([Make.Name(名ArcCode), Make.Sub.join([Make.LShift.join([Make.Constant(1)
			, Make.RShift.join([Make.Call(Make.Attribute(Make.Name(名ArcCode), 'bit_length')), Make.Constant(1)])]), Make.Constant(1)])]))
		, Make.AugAssign(Make.Name(名ArcCode, Make.Store()), Make.RShift(), Make.RShift.join([Make.Call(Make.Attribute(Make.Name(名ArcCode), 'bit_length')), Make.Constant(1)]))
	].__add__)).visit(astFunctionDef)
	return boxOfPack

def makeCountAxisStrip(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> IngredientsFunction:
	"""Make the counting function of the strip-axis counter.

	(AI generated docstring)

	You can count the halves that a cut across the strip makes. The generated counting function
	starts from `makeCountAxis`. The analysis function of the generated counting function has four
	transitions for strip arch codes, which `mapFolding.algorithms.matrixAxis` defines, in place of
	the transitions of the source. The transitions use the walks that
	`makeWalkDyckPathAlfa` and `makeWalkDyckPathZulu` make to find the partners of the first and the
	last terminals. Each transition accumulates the count of its new arch code in the same way as the
	transitions of the source. The module that receives the counting function must define both walks.

	Parameters
	----------
	astModule : ast.Module
		Module that defines the meander counting function, such as
		`mapFolding.algorithms.matrixMeanders`.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the functions, variables, and modules. `None` and an empty mapping use
		`defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名ArcCode`, `名ArcCodeAnalysis`, `名CallableDyckAlfa`, and `名CallableDyckZulu`
		values replace the identifiers of the analyzed arch code, the new arch code, and the two
		walks. The keys of `makeCountAxis` also apply.

	Returns
	-------
	ingredientsFunction : IngredientsFunction
		Generated counting function and its imports.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名ArcCode: str = override.get('名ArcCode') or identifiers['variable']['arcCode']
	名ArcCodeAnalysis: str = override.get('名ArcCodeAnalysis') or identifiers['variable']['arcCodeAnalysis']
	名CallableDyckAlfa: str = override.get('名CallableDyckAlfa') or identifiers['function']['DyckAlfa']
	名CallableDyckZulu: str = override.get('名CallableDyckZulu') or identifiers['function']['DyckZulu']
	名FlipAlfa: str = identifiers['variable']['flipAlfa']
	名FlipZulu: str = identifiers['variable']['flipZulu']
	名Terminals: str = identifiers['variable']['terminals']

	ingredientsFunction: IngredientsFunction = makeCountAxis(astModule, identifiers, **override)
	astIfAccumulate: ast.If = raiseIfNone(NodeTourist[ast.If, ast.If](Be.If.testIs(Be.Compare.leftIs(IfThis.isNameIdentifier(名ArcCodeAnalysis)))
		, Then.extractIt).captureLastMatch(ingredientsFunction.astFunctionDef))

	NodeChanger(Be.While, NodeChanger(Be.FunctionDef, Grab.bodyAttribute(Then.replaceWith([
		Make.AnnAssign(Make.Name(名Terminals, Make.Store()), Make.Name('int'), Make.Sub.join([Make.Call(Make.Attribute(Make.Name(名ArcCode), 'bit_length')), Make.Constant(1)]))
		, Make.AnnAssign(Make.Name(名ArcCodeAnalysis, Make.Store()), Make.Name('int'), Make.BitOr.join([Make.LShift.join([Make.Name(名ArcCode), Make.Constant(1)])
			, Make.LShift.join([Make.Constant(1), Make.Add.join([Make.Name(名Terminals), Make.Constant(2)])])]))
		, astIfAccumulate
		, Make.AnnAssign(Make.Name(名FlipAlfa, Make.Store()), Make.Name('int'), Make.Call(Make.Name(名CallableDyckAlfa), [Make.Name(名ArcCode)]))
		, Make.Assign([Make.Name(名ArcCodeAnalysis, Make.Store())], Make.RShift.join([Make.BitOr.join([Make.BitXor.join([Make.Name(名ArcCode), Make.Name(名FlipAlfa)])
			, Make.LShift.join([Make.Constant(1), Make.Add.join([Make.Name(名Terminals), Make.Constant(1)])])]), Make.Constant(1)]))
		, astIfAccumulate
		, Make.AnnAssign(Make.Name(名FlipZulu, Make.Store()), Make.Name('int'), Make.Call(Make.Name(名CallableDyckZulu), [Make.Name(名ArcCode)]))
		, Make.Assign([Make.Name(名ArcCodeAnalysis, Make.Store())], Make.LShift.join([Make.BitXor.join([Make.Name(名ArcCode), Make.Name(名FlipZulu)
			, Make.LShift.join([Make.Constant(1), Make.Name(名Terminals)])]), Make.Constant(1)]))
		, astIfAccumulate
		, Make.If(Make.Compare(Make.Constant(1), [Make.Lt()], [Make.Name(名FlipZulu)]), [
			Make.Assign([Make.Name(名ArcCodeAnalysis, Make.Store())], Make.BitXor.join([Make.RShift.join([Make.BitXor.join([Make.Name(名ArcCode), Make.Name(名FlipAlfa)
				, Make.Name(名FlipZulu)]), Make.Constant(1)]), Make.LShift.join([Make.Constant(1), Make.Sub.join([Make.Name(名Terminals), Make.Constant(1)])])]))
			, astIfAccumulate])
	]))).visit).visit(ingredientsFunction.astFunctionDef)
	return ingredientsFunction

def makeCountAxisPileDeadEnd(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> IngredientsFunction:
	"""Make the counting function of the dead-end pile-axis counter.

	(AI generated docstring)

	You can count the halves of a pile counter in which the strand of leaf 1 starts at a dead end.
	The generated counting function starts from `makeCountAxis`, and its analysis function handles
	dead-end arch codes, which `mapFolding.algorithms.matrixAxis` defines.

	A nonnegative dead-end arch code describes a half without the start of the strand. Besides the
	transitions of the source, the half can place the start at terminal 0 of a side. The half can
	also end the strand of terminal 0 of a side at the dead end with `endStrandAtDeadEnd`. Side alfa
	takes these transitions when side zulu has no arches, and side zulu takes them when side alfa has
	no arches. Both sides take them when `state.kind` equals
	`identifiers['variable']['kindPileDeadEnd']`.

	A negative dead-end arch code holds the start. Its transitions are the transitions of the source,
	and `markArcCode` carries the start through them. When the start is at terminal 0 of one side, the
	transition for the arches of that side instead moves the start to terminal 0 of the other side.
	In that case, the transition that joins arches with `walkDyckPath` instead ends the strand of
	terminal 0 of the other side at the dead end, if the other side has arches.

	The module that receives the counting function must define or import `endStrandAtDeadEnd`, the
	reflection of a dead-end arch code, and `walkDyckPath`.

	Parameters
	----------
	astModule : ast.Module
		Module that defines the meander counting function, such as
		`mapFolding.algorithms.matrixMeanders`.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the functions, variables, and modules. `None` and an empty mapping use
		`defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名ArcCode`, `名ArcCodeAnalysis`, `名CallableReflect`, and `名DataclassInstance`
		values replace the identifiers of the analyzed arch code, the new arch code, the reflection of
		a dead-end arch code, and the state. The keys of `makeCountAxis` also apply.

	Returns
	-------
	ingredientsFunction : IngredientsFunction
		Generated counting function and its imports.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名ArcCode: str = override.get('名ArcCode') or identifiers['variable']['arcCode']
	名ArcCodeAnalysis: str = override.get('名ArcCodeAnalysis') or identifiers['variable']['arcCodeAnalysis']
	名CallableEndStrand: str = identifiers['function']['endStrand']
	名CallableReflect: str = override.get('名CallableReflect') or identifiers['function']['reflectDeadEnd']
	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']
	名BitsAlfa: str = identifiers['variable']['bitsAlfa']
	名BitsAlfaHasArcs: str = identifiers['variable']['bitsAlfaHasArcs']
	名BitStart: str = identifiers['variable']['bitStart']
	名BitsZulu: str = identifiers['variable']['bitsZulu']
	名BitsZuluHasArcs: str = identifiers['variable']['bitsZuluHasArcs']

	ingredientsFunction: IngredientsFunction = makeCountAxis(astModule, identifiers, **override)
	astFunctionDefAnalyze: ast.FunctionDef = raiseIfNone(NodeTourist[ast.While, ast.FunctionDef | None](Be.While
		, NodeTourist[ast.FunctionDef, ast.FunctionDef](Be.FunctionDef, Then.extractIt).captureLastMatch).captureLastMatch(ingredientsFunction.astFunctionDef))
	astIfAccumulate: ast.If = raiseIfNone(NodeTourist[ast.If, ast.If](Be.If.testIs(Be.Compare.leftIs(IfThis.isNameIdentifier(名ArcCodeAnalysis)))
		, Then.extractIt).captureLastMatch(astFunctionDefAnalyze))
	astFunctionDefPlaced: ast.FunctionDef = deepcopy(astFunctionDefAnalyze)

	astAssignPlaceAlfa: ast.Assign = Make.Assign([Make.Name(名ArcCodeAnalysis, Make.Store())], Make.UnaryOp(Make.Invert(), Make.BitOr.join([Make.LShift.join([
		Make.Name(名ArcCode), Make.Call(Make.Attribute(Make.Name(名ArcCode), 'bit_length'))]), Make.Constant(1)])))
	astAssignPlaceZulu: ast.Assign = Make.Assign([Make.Name(名ArcCodeAnalysis, Make.Store())], Make.UnaryOp(Make.Invert(), Make.BitOr.join([Make.LShift.join([
		Make.Name(名ArcCode), Make.Call(Make.Attribute(Make.Name(名ArcCode), 'bit_length'))]), Make.Constant(2)])))
	astAssignEndAlfa: ast.Assign = Make.Assign([Make.Name(名ArcCodeAnalysis, Make.Store())], Make.Call(Make.Name(名CallableEndStrand)
		, [Make.Name(名BitsAlfa), Make.Name(名BitsZulu)]))
	astAssignEndZulu: ast.Assign = Make.Assign([Make.Name(名ArcCodeAnalysis, Make.Store())], Make.Call(Make.Name(名CallableReflect), [Make.Call(
		Make.Name(名CallableEndStrand), [Make.Name(名BitsZulu), Make.Name(名BitsAlfa)])]))
	ast_exprKindPlacesEitherSide: ast.expr = Make.Compare(Make.Attribute(Make.Name(名DataclassInstance), 'kind'), [Make.Eq()]
		, [Make.Constant(identifiers['variable']['kindPileDeadEnd'])])

	NodeChanger(Be.If.testIs(Be.BoolOp), Then.insertThisAbove([
		Make.If(Make.Or.join([Make.UnaryOp(Make.Not(), Make.Name(名BitsZuluHasArcs)), ast_exprKindPlacesEitherSide])
			, [astAssignPlaceAlfa, astIfAccumulate, Make.If(Make.Name(名BitsAlfaHasArcs), [astAssignEndAlfa, astIfAccumulate])])
		, Make.If(Make.Or.join([Make.UnaryOp(Make.Not(), Make.Name(名BitsAlfaHasArcs)), ast_exprKindPlacesEitherSide])
			, [astAssignPlaceZulu, astIfAccumulate, Make.If(Make.Name(名BitsZuluHasArcs), [astAssignEndZulu, astIfAccumulate])])
	])).visit(astFunctionDefAnalyze)

	boxOfPack: list[ast.Assign] = markArcCode(astFunctionDefPlaced, 名BitStart
		, {名BitsAlfa: identifiers['variable']['bitStartAlfa'], 名BitsZulu: identifiers['variable']['bitStartZulu']}, {}, {}, identifiers, **override)
	NodeChanger(boxOfPack.__contains__
		, NodeChanger(Be.Assign, Grab.valueAttribute(syntacticCurry(Make.UnaryOp, Make.Invert()))).visit).visit(astFunctionDefPlaced)
	NodeChanger(Be.FunctionDef, Grab.bodyAttribute([Make.Assign([Make.Name(名ArcCode, Make.Store())], Make.UnaryOp(Make.Invert(), Make.Name(名ArcCode)))].__add__)
		).visit(astFunctionDefPlaced)

	ast_exprStartIsAlfa: ast.expr = Make.Compare(Make.Name(名BitStart), [Make.Eq()], [Make.Constant(1)])
	ast_exprStartIsZulu: ast.expr = Make.Compare(Make.Name(名BitStart), [Make.Eq()], [Make.Constant(2)])
	NodeChanger(Be.If.testIs(IfThis.isNameIdentifier(名BitsAlfaHasArcs)), Grab.andDoAllOf([
		Then.insertThisAbove([]), syntacticCurry(Make.If, ast_exprStartIsAlfa, [astAssignPlaceZulu, astIfAccumulate])])).visit(astFunctionDefPlaced)
	NodeChanger(Be.If.testIs(IfThis.isNameIdentifier(名BitsZuluHasArcs)), Grab.andDoAllOf([
		Then.insertThisAbove([]), syntacticCurry(Make.If, ast_exprStartIsZulu, [astAssignPlaceAlfa, astIfAccumulate])])).visit(astFunctionDefPlaced)
	NodeChanger(Be.If.testIs(Be.BoolOp), Grab.andDoAllOf([
		Then.insertThisAbove([])
		, syntacticCurry(Make.If, Make.And.join([ast_exprStartIsZulu, Make.Name(名BitsAlfaHasArcs)]), [astAssignEndAlfa, astIfAccumulate])
		, Then.insertThisAbove([])
		, syntacticCurry(Make.If, Make.And.join([ast_exprStartIsAlfa, Make.Name(名BitsZuluHasArcs)]), [astAssignEndZulu, astIfAccumulate])
	])).visit(astFunctionDefPlaced)

	NodeChanger(Be.FunctionDef, Grab.bodyAttribute(Then.replaceWith([Make.If(Make.Compare(Make.Constant(0), [Make.LtE()], [Make.Name(名ArcCode)])
		, astFunctionDefAnalyze.body, astFunctionDefPlaced.body)]))).visit(astFunctionDefAnalyze)
	return ingredientsFunction

def makeAxisPile(astModuleSource: ast.Module, astModuleAlgorithm: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write the pile-axis counter.

	(AI generated docstring)

	You can write the module that counts symmetric meanders by cutting each meander along the road.
	The module imports the counting function of the meander algorithm, because a pile arch code is
	the arch code of that algorithm. The module copies the functions that test and reflect a pile
	arch code from `astModuleSource`. The dispatcher that `makeDispatcherAxis` makes completes the
	count with these functions. `toDisk` resolves the destination and writes the module.

	Parameters
	----------
	astModuleSource : ast.Module
		Axis source module, such as `mapFolding.algorithms.matrixAxis`, which defines the functions
		for pile arch codes.
	astModuleAlgorithm : ast.Module
		Meander algorithm module, such as `mapFolding.algorithms.matrixMeanders`, which defines the
		dispatcher.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the functions, variables, and modules. `None` and an empty mapping use
		`defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		A nonempty `名Module` value replaces the identifier of the written module. Nonempty
		`名CallableCounting`, `名ModuleAlgorithm`, `名Package`, and `logicalPathAlgorithm` values
		select the imported counting function. The keys of `makeDispatcherAxis` and of `toDisk` also
		apply.

	Returns
	-------
	pathFilename : PurePath
		Path of the written module.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名CallableCounting: str = override.get('名CallableCounting') or identifiers['function']['counting']
	名Module: str = override.get('名Module') or identifiers['module']['axisPile']
	名ModuleAlgorithm: str = override.get('名ModuleAlgorithm') or identifiers['module']['algorithm']
	名Package: str = override.get('名Package') or identifiers['module']['package']
	logicalPathAlgorithm: str = override.get('logicalPathAlgorithm') or identifiers['logicalPath']['algorithm']

	ingredientsFunctionDispatcher: IngredientsFunction = makeDispatcherAxis(astModuleAlgorithm, identifiers, **override)
	ingredientsFunctionDispatcher.imports.addImportFrom_asStr(getLogicalPath(名Package, logicalPathAlgorithm, 名ModuleAlgorithm), 名CallableCounting)
	ingredientsModule = IngredientsModule([
		astModuleToIngredientsFunction(astModuleSource, identifiers['function']['bitsLocator'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['reflect'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['pairTerminals'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['lookupPartner'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['isJoined'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['isHalfJoined'])
		, ingredientsFunctionDispatcher
	])
	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeAxisPileDeadEnd(astModuleSource: ast.Module, astModuleAlgorithm: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]
	) -> PurePath:
	"""Write the dead-end pile-axis counter.

	(AI generated docstring)

	You can write the module that counts symmetric meanders cut along the road, in which the strand
	of leaf 1 starts at a dead end. The module contains the counting function that
	`makeCountAxisPileDeadEnd` makes and the dispatcher that `makeDispatcherAxis` makes. The module
	copies the functions for pile and dead-end arch codes from `astModuleSource`, and the dispatcher
	completes the count with the test and the reflection of a dead-end arch code. The module has no
	other test of a half, so the dead-end test takes the default name of a test of a half. The
	dead-end reflection keeps its own name, because the module also needs the reflection of a pile
	arch code. `toDisk` resolves the destination and writes the module.

	Parameters
	----------
	astModuleSource : ast.Module
		Axis source module, such as `mapFolding.algorithms.matrixAxis`, which defines the functions
		for pile and dead-end arch codes.
	astModuleAlgorithm : ast.Module
		Meander algorithm module, such as `mapFolding.algorithms.matrixMeanders`, which defines the
		counting function and the dispatcher.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the functions, variables, and modules. `None` and an empty mapping use
		`defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		A nonempty `名Module` value replaces the identifier of the written module. A nonempty
		`名CallableReflect` value replaces the name of the dead-end reflection in the counting
		function and the dispatcher. The keys of `makeCountAxisPileDeadEnd`, `makeDispatcherAxis`,
		and `toDisk` also apply.

	Returns
	-------
	pathFilename : PurePath
		Path of the written module.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名Module: str = override.get('名Module') or identifiers['module']['axisPileDeadEnd']
	override['名CallableReflect'] = override.get('名CallableReflect') or identifiers['function']['reflectDeadEnd']

	ingredientsModule = IngredientsModule([
		astModuleToIngredientsFunction(astModuleSource, identifiers['function']['bitsLocator'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['reflect'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['reflectDeadEnd'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['endStrand'])
		, makeCountAxisPileDeadEnd(astModuleAlgorithm, identifiers, **override)
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['pairTerminals'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['lookupPartner'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['isJoined'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['isHalfJoinedDeadEnd'])
		, makeDispatcherAxis(astModuleAlgorithm, identifiers, **override)
	])
	renameFunctionDef(identifiers['function']['isHalfJoinedDeadEnd'], identifiers['function']['isHalfJoined'], Make.Module(ingredientsModule.body))
	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeAxisStrip(astModuleSource: ast.Module, astModuleAlgorithm: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write the strip-axis counter.

	(AI generated docstring)

	You can write the module that counts symmetric meanders by cutting each meander across the strip.
	The module contains the walks that `makeWalkDyckPathAlfa` and `makeWalkDyckPathZulu` make, the
	counting function that `makeCountAxisStrip` makes, and the dispatcher that `makeDispatcherAxis`
	makes. The module copies the functions for strip arch codes from `astModuleSource`, and the
	dispatcher completes the count with them. The module holds no function of another kind of arch
	code, so the strip functions that test a half, pair the terminals, and reflect an arch code take
	the default names of those functions. `toDisk` resolves the destination and writes the module.

	Parameters
	----------
	astModuleSource : ast.Module
		Axis source module, such as `mapFolding.algorithms.matrixAxis`, which defines the functions
		for strip arch codes.
	astModuleAlgorithm : ast.Module
		Meander algorithm module, such as `mapFolding.algorithms.matrixMeanders`, which defines
		`walkDyckPath`, the counting function, and the dispatcher.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the functions, variables, and modules. `None` and an empty mapping use
		`defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		A nonempty `名Module` value replaces the identifier of the written module. The keys of
		`makeWalkDyckPathAlfa`, `makeWalkDyckPathZulu`, `makeCountAxisStrip`, `makeDispatcherAxis`,
		and `toDisk` also apply.

	Returns
	-------
	pathFilename : PurePath
		Path of the written module.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名Module: str = override.get('名Module') or identifiers['module']['axisStrip']

	ingredientsFunctionDyckAlfa: IngredientsFunction = makeWalkDyckPathAlfa(astModuleAlgorithm, identifiers, **override)
	ingredientsModule = IngredientsModule([
		ingredientsFunctionDyckAlfa
		, makeWalkDyckPathZulu(ingredientsFunctionDyckAlfa, identifiers, **override)
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['reflectStrip'])
		, makeCountAxisStrip(astModuleAlgorithm, identifiers, **override)
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['lookupPartnerStrip'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['isJoined'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['isHalfJoinedStrip'])
		, makeDispatcherAxis(astModuleAlgorithm, identifiers, **override)
	])
	astModule: ast.Module = Make.Module(ingredientsModule.body)
	renameFunctionDef(identifiers['function']['isHalfJoinedStrip'], identifiers['function']['isHalfJoined'], astModule)
	renameFunctionDef(identifiers['function']['lookupPartnerStrip'], identifiers['function']['lookupPartner'], astModule)
	renameFunctionDef(identifiers['function']['reflectStrip'], identifiers['function']['reflect'], astModule)
	renameName(identifiers['function']['lookupPartnerStrip'], identifiers['function']['lookupPartner'], astModule)
	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeAxisStripGap(astModuleStrip: ast.Module, astModuleSource: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write the strip-gap counter from the strip-axis counter.

	(AI generated docstring)

	You can write the module that counts symmetric meanders cut across the strip and follows the gap
	through which the road leaves toward infinity. `mapFolding.algorithms.matrixAxis` defines the gap
	mark. The counting function of the strip-axis module carries the gap mark with `markArcCode`. A
	transition that uses the partner of the first terminal applies only when the gap mark is after
	gap 0. A transition that uses the partner of the last terminal applies only when the gap mark is
	before gap `N`, where `N` is the number of terminals. The function copies the strip-gap
	reflection and the strip-gap test of a half from `astModuleSource`, and the dispatcher completes
	the count with them. The copied functions call the strip functions by the default names that
	`makeAxisStrip` gives them. `toDisk` resolves the destination and writes the module.

	Parameters
	----------
	astModuleStrip : ast.Module
		Strip-axis module that `makeAxisStrip` writes. The function changes `astModuleStrip` in place,
		and `astModuleStrip` becomes the body of the written module.
	astModuleSource : ast.Module
		Axis source module, such as `mapFolding.algorithms.matrixAxis`, which defines the functions
		for strip-gap arch codes.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the functions, variables, and modules. `None` and an empty mapping use
		`defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名CallableCounting` and `名CallableDispatcher` values select the counting function
		and the dispatcher in `astModuleStrip`. A nonempty `名Module` value replaces the identifier of
		the written module. The keys of `markArcCode` and of `toDisk` also apply.

	Returns
	-------
	pathFilename : PurePath
		Path of the written module.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名BitGap: str = identifiers['variable']['bitGap']
	名CallableCounting: str = override.get('名CallableCounting') or identifiers['function']['counting']
	名CallableDispatcher: str = override.get('名CallableDispatcher') or identifiers['function']['dispatcher']
	名Module: str = override.get('名Module') or identifiers['module']['axisStripGap']
	名Terminals: str = identifiers['variable']['terminals']

	astFunctionDefAnalyze: ast.FunctionDef = raiseIfNone(NodeTourist[ast.FunctionDef, ast.FunctionDef | None](Be.FunctionDef.nameIs(IfThis.isIdentifier(名CallableCounting))
		, NodeTourist[ast.While, ast.FunctionDef | None](Be.While, NodeTourist[ast.FunctionDef, ast.FunctionDef](Be.FunctionDef, Then.extractIt).captureLastMatch
		).captureLastMatch).captureLastMatch(astModuleStrip))
	markArcCode(astFunctionDefAnalyze, 名BitGap, {identifiers['variable']['arcCode']: 名BitGap}, {identifiers['variable']['flipAlfa']: Make.Constant(1)}
		, {identifiers['variable']['flipZulu']: Make.LShift.join([Make.Constant(1), Make.Name(名Terminals)])}, identifiers, **override)

	lookupIdentifier: dict[str, str] = {
		identifiers['function']['isHalfJoined']: identifiers['function']['isHalfJoinedStripGap']
		, identifiers['function']['reflect']: identifiers['function']['reflectStripGap']
	}
	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(名CallableDispatcher))
		, NodeChanger(Be.Name.idIs(lookupIdentifier.__contains__), Grab.idAttribute(lookupIdentifier.__getitem__)).visit).visit(astModuleStrip)
	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(名CallableDispatcher)), Then.insertThisAbove([
		raiseIfNone(extractFunctionDef(astModuleSource, identifiers['function']['reflectStripGap']))
		, raiseIfNone(extractFunctionDef(astModuleSource, identifiers['function']['isHalfJoinedStripGap']))
	])).visit(astModuleStrip)
	renameName(identifiers['function']['isHalfJoinedStrip'], identifiers['function']['isHalfJoined'], astModuleStrip)
	renameName(identifiers['function']['reflectStrip'], identifiers['function']['reflect'], astModuleStrip)

	return toDisk(makeIngredientsModule(astModuleStrip), identifiers, override, 名Module)

def makeAxisStripNumba(astModule: ast.Module, astModuleAnnex: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]
	) -> PurePath:
	"""Write the compiled strip counter from the strip orbit counter and its annex.

	(AI generated docstring)

	You can make a counter that Numba compiles. The analysis function of the counting function becomes
	a function of the module, and it receives the lookup of the counts and the arch-code threshold in
	place of the state. Each call of `int.bit_length` becomes a call of the annex function that Numba
	compiles. Then `annexFunctions` puts the functions of the annex into the module. A Numba decorator
	compiles every function except the dispatcher. The function changes both supplied modules.

	Parameters
	----------
	astModule : ast.Module
		Strip orbit counter, in which the counting function defines its analysis function.
	astModuleAnnex : ast.Module
		Module such as `mapFolding.algorithms.matrixAxisNumba`, which defines the dispatcher and the
		replacement of `int.bit_length`.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the functions, variables, and modules. `None` and an empty mapping use
		`defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名CallableCounting`, `名CallableDispatcher`, and `名DataclassInstance` values replace
		the identifiers of the counting function, the dispatcher, and the state. The keys of
		`mapFolding.kitAST.numba.kitNumba.makeNumbaModule` also apply.

	Returns
	-------
	pathFilename : PurePath
		Path to the written module.

	See Also
	--------
	`makeOrbit`
		Count each arch code and its reflection under one representative in a counting module.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名CallableCounting: str = override.get('名CallableCounting') or identifiers['function']['counting']
	名CallableDispatcher: str = override.get('名CallableDispatcher') or identifiers['function']['dispatcher']
	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']

	astFunctionDefAnalyze: ast.FunctionDef = raiseIfNone(NodeTourist[ast.While, ast.FunctionDef | None](Be.While
		, NodeTourist[ast.FunctionDef, ast.FunctionDef](Be.FunctionDef, Then.extractIt).captureLastMatch
	).captureLastMatch(raiseIfNone(extractFunctionDef(astModule, 名CallableCounting))))
	NodeChanger(Be.arguments, Grab.andDoAllOf([
		Grab.argsAttribute(Grab.index(-1, Then.replaceWith([
			Make.arg('lookupMeanders', Make.Subscript(Make.Name('dict'), Make.Tuple([Make.Name('int'), Make.Name('int')])))
			, Make.arg('arcCodeMaximum', Make.Name('int'))
		])))
		, Grab.defaultsAttribute(Then.replaceWith([]))
	])).visit(astFunctionDefAnalyze)
	NodeChanger(Be.Attribute.valueIs(IfThis.isNameIdentifier(名DataclassInstance)), compose(Make.Name, DOT.attr)).visit(astFunctionDefAnalyze)

	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(名CallableCounting)), Then.replaceWith(astFunctionDefAnalyze)).visit(astModule)
	NodeChanger(Be.Call.funcIs(Be.Attribute.attrIs(IfThis.isIdentifier('bit_length')))
		, compose(MakeCall(Make.Name(identifiers['function']['bitLength'])), DOT.value, DOT.func)).visit(astModule)

	astModule = Make.Module(annexFunctions(astModule, astModuleAnnex).body)
	boxOfCallable: set[str] = set()
	NodeTourist(Be.FunctionDef, compose(boxOfCallable.add, DOT.name)).visit(astModule)
	boxOfCallable.remove(名CallableDispatcher)
	override.setdefault('parametersNumba', parametersNumbaConcurrent)
	override.setdefault('名Module', identifiers['module']['axisStripOrbitNumba'])
	return makeNumbaModule(astModule, boxOfCallable, identifiers, **override)

def makeOrbit(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> ast.Module:
	"""Count each arch code and its reflection under one representative in a counting module.

	(AI generated docstring)

	You can make a counting function count each pair of reflected arch codes once. When a condition
	that accumulates a count passes, the transformed function first replaces the new arch code with
	the smaller of the new arch code and its reflection. Each accumulation condition must compare the
	new arch code as its left operand. The reflection must suit the kind of arch code that the module
	counts, and the module must define or import the reflection. The transformation changes
	`astModule` in place, so a second transformation inserts a second replacement.

	Parameters
	----------
	astModule : ast.Module
		Module that defines the counting function, such as a module that `makeAxisStrip` writes.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the counting function, the reflection, and the new arch code. `None` and an
		empty mapping use `defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名CallableCounting`, `名CallableReflect`, and `名ArcCodeAnalysis` values replace the
		identifiers of the counting function, the reflection, and the new arch code.

	Returns
	-------
	astModule : ast.Module
		`astModule`, transformed.

	See Also
	--------
	`makeAxisPileOrbit`
		Combine reflection-orbit counting with pile-axis completion.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名CallableCounting: str = override.get('名CallableCounting') or identifiers['function']['counting']
	名CallableReflect: str = override.get('名CallableReflect') or identifiers['function']['reflect']
	名ArcCodeAnalysis: str = override.get('名ArcCodeAnalysis') or identifiers['variable']['arcCodeAnalysis']

	astAssignOrbit: ast.Assign = Make.Assign([Make.Name(名ArcCodeAnalysis, Make.Store())], Make.Call(Make.Name('min')
		, [Make.Name(名ArcCodeAnalysis), Make.Call(Make.Name(名CallableReflect), [Make.Name(名ArcCodeAnalysis)])]))
	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(名CallableCounting))
		, NodeChanger(Be.If.testIs(Be.Compare.leftIs(IfThis.isNameIdentifier(名ArcCodeAnalysis)))
			, Grab.bodyAttribute(Grab.index(0, Then.insertThisAbove([astAssignOrbit])))).visit).visit(astModule)
	return astModule

def makeAxisPileOrbit(astModuleAxisPile: ast.Module, astModuleCounting: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]
	) -> ast.Module:
	"""Combine reflection-orbit counting with pile-axis completion.

	(AI generated docstring)

	You can make the pile orbit counter. The module starts with the definitions of the meander
	algorithm, whose counting function `makeOrbit` changes to count each pair of reflected arch codes
	once. The module continues with the definitions of the pile-axis module, whose dispatcher
	completes the count. The function removes the dispatcher of the meander algorithm, the import of
	the counting function from the pile-axis module, and the docstrings of both modules. The function
	changes both supplied modules, and the returned module shares their nodes.

	Parameters
	----------
	astModuleAxisPile : ast.Module
		Pile-axis module that `makeAxisPile` writes.
	astModuleCounting : ast.Module
		Meander algorithm module, such as `mapFolding.algorithms.matrixMeanders`, which defines the
		counting function and the dispatcher.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the functions and modules. `None` and an empty mapping use
		`defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名CallableDispatcher`, `名ModuleAlgorithm`, `名Package`, and `logicalPathAlgorithm`
		values select the dispatcher and the import of the counting function that the function
		removes. The keys of `makeOrbit` also apply.

	Returns
	-------
	astModule : ast.Module
		Module with the definitions of the meander algorithm and then those of the pile-axis module.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名CallableDispatcher: str = override.get('名CallableDispatcher') or identifiers['function']['dispatcher']
	名Package: str = override.get('名Package') or identifiers['module']['package']
	logicalPathAlgorithm: str = override.get('logicalPathAlgorithm') or identifiers['logicalPath']['algorithm']
	名ModuleAlgorithm: str = override.get('名ModuleAlgorithm') or identifiers['module']['algorithm']

	NodeChanger(Be.ImportFrom.moduleIs(IfThis.isIdentifier(getLogicalPath(名Package, logicalPathAlgorithm, 名ModuleAlgorithm)))
		, Then.removeIt).visit(astModuleAxisPile)
	removeFunctionDef(名CallableDispatcher, astModuleCounting)
	removeDocstringModule(astModuleCounting)
	removeDocstringModule(astModuleAxisPile)
	return Make.Module([*makeOrbit(astModuleCounting, identifiers, **override).body, *astModuleAxisPile.body])

def makeAxisPileNumPy(astModuleAxisPile: ast.Module, astModuleNumPy: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]
	) -> ast.Module:
	"""Combine NumPy meander counting with pile-axis completion.

	(AI generated docstring)

	You can make the pile NumPy counter. The module starts with the definitions of the NumPy meander
	module and continues with the definitions of the pile-axis module except its dispatcher. The
	NumPy dispatcher takes the statements of the pile-axis dispatcher between its call of the counting
	function and its return, which complete the count. Before those statements, the NumPy dispatcher
	removes from `state.lookupMeanders` each arch code whose count is zero. The progress display of
	the NumPy module shows the boundary as text with `set_postfix_str`. The function removes the
	import of the counting function from the pile-axis module and the docstrings of both modules. The
	function changes both supplied modules, and the returned module shares their nodes.

	Parameters
	----------
	astModuleAxisPile : ast.Module
		Pile-axis module that `makeAxisPile` writes.
	astModuleNumPy : ast.Module
		NumPy meander module, such as `mapFolding.algorithms.matrixMeandersNumPy`, whose dispatcher
		returns the state.
	identifiers : Default = defaultMatrixAxis
		Identifiers of the functions, variables, and modules. `None` and an empty mapping use
		`defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名CallableDispatcher`, `名ModuleAlgorithm`, `名Package`, and `logicalPathAlgorithm`
		values select the dispatchers and the import of the counting function that the function
		removes. Nonempty `名DataclassInstance` and `名TqdmBoundary` values replace the identifiers of
		the state and the progress display.

	Returns
	-------
	astModule : ast.Module
		Module with the `itemgetter` import, the definitions of the NumPy meander module, and then
		those of the pile-axis module.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名CallableDispatcher: str = override.get('名CallableDispatcher') or identifiers['function']['dispatcher']
	名Package: str = override.get('名Package') or identifiers['module']['package']
	logicalPathAlgorithm: str = override.get('logicalPathAlgorithm') or identifiers['logicalPath']['algorithm']
	名ModuleAlgorithm: str = override.get('名ModuleAlgorithm') or identifiers['module']['algorithm']

	NodeChanger(Be.ImportFrom.moduleIs(IfThis.isIdentifier(getLogicalPath(名Package, logicalPathAlgorithm, 名ModuleAlgorithm)))
		, Then.removeIt).visit(astModuleAxisPile)
	astFunctionDefDispatcher: ast.FunctionDef = raiseIfNone(extractFunctionDef(astModuleAxisPile, 名CallableDispatcher))
	removeDocstrings(astFunctionDefDispatcher)
	removeFunctionDef(名CallableDispatcher, astModuleAxisPile)

	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']
	名TqdmBoundary: str = override.get('名TqdmBoundary') or identifiers['variable']['tqdmBoundary']
	NodeChanger(Be.Call.funcIs(IfThis.isAttributeNamespaceIdentifier(名TqdmBoundary, 'set_postfix'))
		, Then.replaceWith(Make.Call(Make.Attribute(Make.Name(名TqdmBoundary), 'set_postfix_str'), [
			Make.JoinedStr([Make.Constant('boundary='), Make.FormattedValue(Make.Attribute(Make.Name(名DataclassInstance), 'boundary'), conversion=-1)])]))
		).visit(astModuleNumPy)
	astAttributeLookup: ast.Attribute = Make.Attribute(Make.Name(名DataclassInstance), 'lookupMeanders')
	astAssignStates: ast.Assign = Make.Assign([Make.Attribute(Make.Name(名DataclassInstance), 'lookupMeanders', context=Make.Store())]
		, Make.Call(Make.Name('dict'), [Make.Call(Make.Name('filter'), [Make.Call(Make.Name('itemgetter'), [Make.Constant(1)])
			, Make.Call(Make.Attribute(astAttributeLookup, 'items'))])]))
	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(名CallableDispatcher))
		, NodeChanger(Be.Return, Then.insertThisAbove([astAssignStates, *astFunctionDefDispatcher.body[1:-1]])).visit).visit(astModuleNumPy)
	removeDocstringModule(astModuleNumPy)
	removeDocstringModule(astModuleAxisPile)
	return Make.Module([Make.ImportFrom('operator', [Make.alias('itemgetter')]), *astModuleNumPy.body, *astModuleAxisPile.body])


def makeModulesAxis() -> None:
	"""Write every axis-meander counter from the source modules of the package.

	(AI generated docstring)

	You can regenerate the ten axis-meander modules. The function parses the axis source module and
	the meander algorithm modules that `defaultMatrixAxis` names. It writes the pile, dead-end pile,
	strip, and strip-gap counters. It then parses the strip, strip-gap, and dead-end pile counters
	that it wrote, and it writes their orbit variants with `makeOrbit`. From the strip orbit counter,
	it writes the compiled counter with `makeAxisStripNumba`. Last, it parses the pile counter that it
	wrote, and it writes the pile orbit counter with `makeAxisPileOrbit` and the pile NumPy counter
	with `makeAxisPileNumPy`. Because later modules start from the files that
	earlier steps write, the function writes the modules in this order. `toDisk` resolves each
	destination from `defaultMatrixAxis`.
	"""
	identifiers: Default = defaultMatrixAxis
	pathRoot: PurePath = identifiers['filesystem']['sourcePackage']
	logicalPathAlgorithm: str = identifiers['logicalPath']['algorithm']
	pathFilenameAlgorithm: PurePath = makePathFilenameModule(pathRoot, logicalPathAlgorithm, identifiers['module']['algorithm'])
	pathFilenameSource: PurePath = makePathFilenameModule(pathRoot, logicalPathAlgorithm, identifiers['module']['axisSource'])

	pathFilenameAxisPile: PurePath = makeAxisPile(parsePathFilename2astModule(pathFilenameSource), parsePathFilename2astModule(pathFilenameAlgorithm), identifiers)
	pathFilenameAxisPileDeadEnd: PurePath = makeAxisPileDeadEnd(parsePathFilename2astModule(pathFilenameSource)
		, parsePathFilename2astModule(pathFilenameAlgorithm), identifiers)
	pathFilenameAxisStrip: PurePath = makeAxisStrip(parsePathFilename2astModule(pathFilenameSource), parsePathFilename2astModule(pathFilenameAlgorithm), identifiers)
	pathFilenameAxisStripGap: PurePath = makeAxisStripGap(parsePathFilename2astModule(pathFilenameAxisStrip), parsePathFilename2astModule(pathFilenameSource)
		, identifiers)

	pathFilenameAxisStripOrbit: PurePath = toDisk(makeIngredientsModule(makeOrbit(parsePathFilename2astModule(pathFilenameAxisStrip), identifiers))
		, identifiers, {}, identifiers['module']['axisStripOrbit'])
	makeAxisStripNumba(parsePathFilename2astModule(pathFilenameAxisStripOrbit)
		, parsePathFilename2astModule(makePathFilenameModule(pathRoot, logicalPathAlgorithm, identifiers['module']['axisStripOrbitNumbaAnnex'])), identifiers)
	toDisk(makeIngredientsModule(makeOrbit(parsePathFilename2astModule(pathFilenameAxisStripGap), identifiers
		, 名CallableReflect=identifiers['function']['reflectStripGap']))
		, identifiers, {}, identifiers['module']['axisStripGapOrbit'])
	toDisk(makeIngredientsModule(makeOrbit(parsePathFilename2astModule(pathFilenameAxisPileDeadEnd), identifiers
		, 名CallableReflect=identifiers['function']['reflectDeadEnd']))
		, identifiers, {}, identifiers['module']['axisPileDeadEndOrbit'])
	toDisk(makeIngredientsModule(makeAxisPileOrbit(parsePathFilename2astModule(pathFilenameAxisPile)
		, parsePathFilename2astModule(pathFilenameAlgorithm), identifiers))
		, identifiers, {}, identifiers['module']['axisPileOrbit'])
	toDisk(makeIngredientsModule(makeAxisPileNumPy(parsePathFilename2astModule(pathFilenameAxisPile)
		, parsePathFilename2astModule(makePathFilenameModule(pathRoot, logicalPathAlgorithm, identifiers['module']['numpy'])), identifiers))
		, identifiers, {}, identifiers['module']['axisPileNumPy'])

if __name__ == '__main__':
	makeModulesAxis()
