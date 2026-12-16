"""Generate axis-meander modules with reflection or NumPy counting.

(AI generated docstring)

You can transform algorithm syntax trees into variants that combine counts for reflected arch
codes or count axis-meanders with NumPy arrays. The transformations modify the supplied syntax
trees. `makeModulesAxis` reads the source modules and writes the three generated variants.

Contents
--------
Functions
	makeAxisPileNumPy
		Combine NumPy counting with pile-axis completion.
	makeAxisPileOrbit
		Combine reflection-orbit counting with pile-axis completion.
	makeModulesAxis
		Write the axis-meander orbit modules and the pile-axis NumPy module.
	makeOrbit
		Represent each generated arch code by the smaller code in its reflection orbit.
"""

from __future__ import annotations

from astToolkit import Be, DOT, Grab, Make, NodeChanger, NodeTourist, Then
from astToolkit.changeDef import extractFunctionDef
from astToolkit.filesystem import parsePathFilename2astModule
from copy import deepcopy
from hunterMakesPy import raiseIfNone
from itertools import filterfalse
from mapFolding.kitAST import (
	astModuleToIngredientsFunction, IfThis, IngredientsFunction, IngredientsModule, removeDocstringModule, removeFunctionDef, renameName,
	toDisk)
from mapFolding.kitAST.paths import getLogicalPath, makePathFilenameModule
from mapFolding.kitAST.theSSOT import defaultMatrixAxis
from typing import TYPE_CHECKING
import ast
import operator

if TYPE_CHECKING:
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from typing import Unpack

def makeWalkDyckPathAlfa(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> IngredientsFunction:
	identifiers = identifiers or defaultMatrixAxis
	名CallableDyck: str = override.get('名CallableDyck') or identifiers['function']['Dyck']
	名CallableDyckAlfa: str = override.get('名CallableDyckAlfa') or identifiers['function']['DyckAlfa']

	ingredientsFunction: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableDyck)
	NodeChanger(Be.Expr.valueIs(Be.Constant.valueIs(str.__instancecheck__)), Then.removeIt).visit(ingredientsFunction.astFunctionDef)
	NodeChanger(Be.FunctionDef, Grab.andDoAllOf([Grab.nameAttribute(Then.replaceWith(名CallableDyckAlfa))
		, Grab.decorator_listAttribute(Then.replaceWith(list(filterfalse(IfThis.isNameIdentifier('cache'), ingredientsFunction.astFunctionDef.decorator_list))))])
	).visit(ingredientsFunction.astFunctionDef)
	NodeChanger(Be.AugAssign.opIs(Be.LShift), Grab.valueAttribute(Then.replaceWith(Make.Constant(1)))).visit(ingredientsFunction.astFunctionDef)
	return ingredientsFunction

def makeWalkDyckPathZulu(ingredientsFunctionDyckAlfa: IngredientsFunction, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> IngredientsFunction:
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
	NodeChanger(Be.AugAssign.opIs(Be.LShift), NodeChanger(Be.LShift, Then.replaceWith(Make.RShift())).visit).visit(ingredientsFunction.astFunctionDef)
	NodeChanger(Be.If, Grab.andDoAllOf([Grab.bodyAttribute(Then.replaceWith(astIf.orelse)), Grab.orelseAttribute(Then.replaceWith(astIf.body))])
	).visit(ingredientsFunction.astFunctionDef)
	return ingredientsFunction

def makeDispatcherAxis(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> IngredientsFunction:
	identifiers = identifiers or defaultMatrixAxis
	名CallableDispatcher: str = override.get('名CallableDispatcher') or identifiers['function']['dispatcher']
	名CallableIsHalfJoined: str = override.get('名CallableIsHalfJoined') or identifiers['function']['isHalfJoinedPile']
	名CallableReflect: str = override.get('名CallableReflect') or identifiers['function']['reflectPile']
	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']
	名Package: str = override.get('名Package') or identifiers['module']['package']

	ingredientsFunction: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableDispatcher)
	NodeChanger(Be.Expr.valueIs(Be.Constant.valueIs(str.__instancecheck__)), Then.removeIt).visit(ingredientsFunction.astFunctionDef)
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
	identifiers = identifiers or defaultMatrixAxis
	名CallableCounting: str = override.get('名CallableCounting') or identifiers['function']['counting']
	名Package: str = override.get('名Package') or identifiers['module']['package']

	ingredientsFunction: IngredientsFunction = astModuleToIngredientsFunction(astModule, 名CallableCounting)
	NodeChanger(Be.Expr.valueIs(Be.Constant.valueIs(str.__instancecheck__)), Then.removeIt).visit(ingredientsFunction.astFunctionDef)
	renameName(identifiers['variable']['stateDataclass'], identifiers['variable']['stateDataclassAxis'], ingredientsFunction.astFunctionDef)
	ingredientsFunction.imports.typeChecking.addImportFrom_asStr(getLogicalPath(名Package, identifiers['module']['dataBasket'])
		, identifiers['variable']['stateDataclassAxis'])
	return ingredientsFunction

def markArcCode(astFunctionDef: ast.FunctionDef, 名Mark: str, lookupMark: dict[str, str], lookupMarkFloor: dict[str, ast.expr], lookupMarkCeiling: dict[str, ast.expr]
	, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> list[ast.Assign]:
	identifiers = identifiers or defaultMatrixAxis
	名ArcCode: str = override.get('名ArcCode') or identifiers['variable']['arcCode']
	名ArcCodeAnalysis: str = override.get('名ArcCodeAnalysis') or identifiers['variable']['arcCodeAnalysis']

	findThisAccumulate = Be.If.testIs(Be.Compare.leftIs(IfThis.isNameIdentifier(名ArcCodeAnalysis)))
	astIfAccumulate: ast.If = raiseIfNone(NodeTourist[ast.If, ast.If](findThisAccumulate, Then.extractIt).captureLastMatch(astFunctionDef))
	NodeChanger(findThisAccumulate, Then.removeIt).visit(astFunctionDef)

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
		lookupReplacement[astMove] = [astMove, boxOfPack[-1], astIfAccumulate]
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
	identifiers = identifiers or defaultMatrixAxis
	名ArcCode: str = override.get('名ArcCode') or identifiers['variable']['arcCode']
	名ArcCodeAnalysis: str = override.get('名ArcCodeAnalysis') or identifiers['variable']['arcCodeAnalysis']
	名CallableEndStrand: str = identifiers['function']['endStrand']
	名CallableReflect: str = override.get('名CallableReflect') or identifiers['function']['reflectPileDeadEnd']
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
	lookupComplement: dict[ast.AST, ast.stmt] = {astAssign: Make.Assign(astAssign.targets, Make.UnaryOp(Make.Invert(), astAssign.value)) for astAssign in boxOfPack}
	NodeChanger(lookupComplement.__contains__, lookupComplement.__getitem__).visit(astFunctionDefPlaced)
	NodeChanger(Be.FunctionDef, Grab.bodyAttribute([Make.Assign([Make.Name(名ArcCode, Make.Store())], Make.UnaryOp(Make.Invert(), Make.Name(名ArcCode)))].__add__)
		).visit(astFunctionDefPlaced)

	ast_exprStartIsAlfa: ast.expr = Make.Compare(Make.Name(名BitStart), [Make.Eq()], [Make.Constant(1)])
	ast_exprStartIsZulu: ast.expr = Make.Compare(Make.Name(名BitStart), [Make.Eq()], [Make.Constant(2)])
	boxOfIfAlfa: list[ast.If] = []
	NodeChanger(Be.If.testIs(IfThis.isNameIdentifier(名BitsAlfaHasArcs)), Then.appendTo(boxOfIfAlfa)).visit(astFunctionDefPlaced)
	boxOfIfZulu: list[ast.If] = []
	NodeChanger(Be.If.testIs(IfThis.isNameIdentifier(名BitsZuluHasArcs)), Then.appendTo(boxOfIfZulu)).visit(astFunctionDefPlaced)
	boxOfIfJoin: list[ast.If] = []
	NodeChanger(Be.If.testIs(Be.BoolOp), Then.appendTo(boxOfIfJoin)).visit(astFunctionDefPlaced)
	lookupAlternative: dict[ast.AST, ast.stmt] = {
		**{astIf: Make.If(ast_exprStartIsAlfa, [astAssignPlaceZulu, astIfAccumulate], [astIf]) for astIf in boxOfIfAlfa}
		, **{astIf: Make.If(ast_exprStartIsZulu, [astAssignPlaceAlfa, astIfAccumulate], [astIf]) for astIf in boxOfIfZulu}
		, **{astIf: Make.If(Make.And.join([ast_exprStartIsAlfa, Make.Name(名BitsZuluHasArcs)]), [astAssignEndZulu, astIfAccumulate], [
				Make.If(Make.And.join([ast_exprStartIsZulu, Make.Name(名BitsAlfaHasArcs)]), [astAssignEndAlfa, astIfAccumulate], [astIf])])
			for astIf in boxOfIfJoin}
	}
	NodeChanger(lookupAlternative.__contains__, lookupAlternative.__getitem__).visit(astFunctionDefPlaced)

	NodeChanger(Be.FunctionDef, Grab.bodyAttribute(Then.replaceWith([Make.If(Make.Compare(Make.Constant(0), [Make.LtE()], [Make.Name(名ArcCode)])
		, astFunctionDefAnalyze.body, astFunctionDefPlaced.body)]))).visit(astFunctionDefAnalyze)
	return ingredientsFunction

def makeAxisPile(astModuleSource: ast.Module, astModuleAlgorithm: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	identifiers = identifiers or defaultMatrixAxis
	名CallableCounting: str = override.get('名CallableCounting') or identifiers['function']['counting']
	名Module: str = override.get('名Module') or identifiers['module']['axisPile']
	名ModuleAlgorithm: str = override.get('名ModuleAlgorithm') or identifiers['module']['algorithm']
	名Package: str = override.get('名Package') or identifiers['module']['package']
	logicalPathAlgorithm: str = override.get('logicalPathAlgorithm') or identifiers['logicalPath']['algorithm']

	override['名CallableIsHalfJoined'] = override.get('名CallableIsHalfJoined') or identifiers['function']['isHalfJoinedPile']
	override['名CallableReflect'] = override.get('名CallableReflect') or identifiers['function']['reflectPile']

	ingredientsFunctionDispatcher: IngredientsFunction = makeDispatcherAxis(astModuleAlgorithm, identifiers, **override)
	ingredientsFunctionDispatcher.imports.addImportFrom_asStr(getLogicalPath(名Package, logicalPathAlgorithm, 名ModuleAlgorithm), 名CallableCounting)
	ingredientsModule = IngredientsModule([
		astModuleToIngredientsFunction(astModuleSource, identifiers['function']['bitsLocator'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['reflectPile'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['pairTerminals'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['lookupPartner'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['isJoined'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['isHalfJoinedPile'])
		, ingredientsFunctionDispatcher
	])
	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeAxisPileDeadEnd(astModuleSource: ast.Module, astModuleAlgorithm: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]
	) -> PurePath:
	identifiers = identifiers or defaultMatrixAxis
	名Module: str = override.get('名Module') or identifiers['module']['axisPileDeadEnd']
	override['名CallableIsHalfJoined'] = override.get('名CallableIsHalfJoined') or identifiers['function']['isHalfJoinedPileDeadEnd']
	override['名CallableReflect'] = override.get('名CallableReflect') or identifiers['function']['reflectPileDeadEnd']

	ingredientsModule = IngredientsModule([
		astModuleToIngredientsFunction(astModuleSource, identifiers['function']['bitsLocator'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['reflectPile'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['reflectPileDeadEnd'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['endStrand'])
		, makeCountAxisPileDeadEnd(astModuleAlgorithm, identifiers, **override)
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['pairTerminals'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['lookupPartner'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['isJoined'])
		, astModuleToIngredientsFunction(astModuleSource, identifiers['function']['isHalfJoinedPileDeadEnd'])
		, makeDispatcherAxis(astModuleAlgorithm, identifiers, **override)
	])
	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeAxisStrip(astModuleSource: ast.Module, astModuleAlgorithm: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	identifiers = identifiers or defaultMatrixAxis
	名Module: str = override.get('名Module') or identifiers['module']['axisStrip']
	override['名CallableIsHalfJoined'] = override.get('名CallableIsHalfJoined') or identifiers['function']['isHalfJoinedStrip']
	override['名CallableReflect'] = override.get('名CallableReflect') or identifiers['function']['reflectStrip']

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
	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeAxisStripGap(astModuleStrip: ast.Module, astModuleSource: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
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
		identifiers['function']['isHalfJoinedStrip']: identifiers['function']['isHalfJoinedStripGap']
		, identifiers['function']['reflectStrip']: identifiers['function']['reflectStripGap']
	}
	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(名CallableDispatcher))
		, NodeChanger(Be.Name.idIs(lookupIdentifier.__contains__), Grab.idAttribute(lookupIdentifier.__getitem__)).visit).visit(astModuleStrip)
	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(名CallableDispatcher)), Then.insertThisAbove([
		raiseIfNone(extractFunctionDef(astModuleSource, identifiers['function']['reflectStripGap']))
		, raiseIfNone(extractFunctionDef(astModuleSource, identifiers['function']['isHalfJoinedStripGap']))
	])).visit(astModuleStrip)

	ingredientsModule = IngredientsModule(epilogue=astModuleStrip)
	ingredientsModule.imports.extractImports(ingredientsModule.epilogue)
	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeOrbit(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> ast.Module:
	"""Combine reflected arch codes under one representative in a counting module.

	(AI generated docstring)

	You can make counting use the smaller of each analyzed arch code and its reflection before
	accumulating counts. The supplied counting function must compare the analyzed arch code as the
	left operand of its accumulation conditions. The transformed function requires the reflection
	function in its module namespace when executed.

	Parameters
	----------
	astModule : ast.Module
		Counting module to transform.
	identifiers : Default = defaultMatrixAxis
		Identifier mapping. `None` or an empty mapping uses `defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名Callable`, `名CallableReflect`, and `名ArcCodeAnalysis` values replace the
		mapping's counting-function, reflection-function, and analyzed-arch-code identifiers.
		Other entries have no effect.

	Returns
	-------
	astModule : ast.Module
		The supplied module with reflection representatives assigned before accumulation.

	See Also
	--------
	`makeAxisPileOrbit`
		Combine reflection-orbit counting with the pile-axis completion algorithm.

	Input Mutation
	--------------
	The supplied syntax tree is modified in place. Repeating the transformation inserts additional
	assignments. The reflection function remains a dependency of the transformed counting function.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名Callable: str = override.get('名Callable') or identifiers['function']['counting']
	名CallableReflect: str = override.get('名CallableReflect') or identifiers['function']['reflect']
	名ArcCodeAnalysis: str = override.get('名ArcCodeAnalysis') or identifiers['variable']['arcCodeAnalysis']

	astAssignOrbit: ast.Assign = Make.Assign([Make.Name(名ArcCodeAnalysis, Make.Store())], Make.Call(Make.Name('min')
		, [Make.Name(名ArcCodeAnalysis), Make.Call(Make.Name(名CallableReflect), [Make.Name(名ArcCodeAnalysis)])]))
	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(名Callable))
		, NodeChanger(Be.If.testIs(Be.Compare.leftIs(IfThis.isNameIdentifier(名ArcCodeAnalysis)))
			, Grab.bodyAttribute(Grab.index(0, Then.insertThisAbove([astAssignOrbit])))).visit).visit(astModule)
	return astModule

def makeAxisPileOrbit(astModuleAxisPile: ast.Module, astModuleCounting: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]
	) -> ast.Module:
	"""Combine reflection-orbit counting with pile-axis completion.

	(AI generated docstring)

	You can assemble the counting definitions and pile-axis definitions into one module. Counting
	uses the smaller arch code in each reflection orbit, and the pile-axis dispatcher completes
	the count.

	Parameters
	----------
	astModuleAxisPile : ast.Module
		Pile-axis module containing its dispatcher, reflection function, and counting import.
	astModuleCounting : ast.Module
		Counting module whose dispatcher will be removed.
	identifiers : Default = defaultMatrixAxis
		Identifier mapping. `None` or an empty mapping uses `defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名CallableDispatcher`, `package`, `logicalPathAlgorithm`, and `名ModuleAlgorithm`
		values select the dispatcher and counting import to remove. The identifier overrides
		accepted by `makeOrbit` also apply.

	Returns
	-------
	astModule : ast.Module
		New module containing transformed counting definitions followed by pile-axis definitions.

	Input Mutation
	--------------
	Both supplied syntax trees are modified. The counting dispatcher, the pile-axis counting
	import, and the pile-axis module docstring are removed, and `makeOrbit` modifies the counting function. The returned module shares
	the retained nodes with the supplied modules.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名CallableDispatcher: str = override.get('名CallableDispatcher') or identifiers['function']['dispatcher']
	名Package: str = override.get('名Package') or identifiers['module']['package']
	logicalPathAlgorithm: str = override.get('logicalPathAlgorithm') or identifiers['logicalPath']['algorithm']
	名ModuleAlgorithm: str = override.get('名ModuleAlgorithm') or identifiers['module']['algorithm']

	NodeChanger(Be.ImportFrom.moduleIs(IfThis.isIdentifier(getLogicalPath(名Package, logicalPathAlgorithm, 名ModuleAlgorithm)))
		, Then.removeIt).visit(astModuleAxisPile)
	removeFunctionDef(名CallableDispatcher, astModuleCounting)
	removeDocstringModule(astModuleAxisPile)
	return Make.Module([*makeOrbit(astModuleCounting, identifiers, **override).body, *astModuleAxisPile.body])

def makeAxisPileNumPy(astModuleAxisPile: ast.Module, astModuleNumPy: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]
	) -> ast.Module:
	"""Combine NumPy meander counting with pile-axis completion.

	(AI generated docstring)

	You can add pile-axis completion to a NumPy counting module. The NumPy dispatcher discards
	zero-count lookup entries before applying the pile-axis completion statements. Boundary progress
	uses a text postfix compatible with the NumPy counting state.

	Parameters
	----------
	astModuleAxisPile : ast.Module
		Pile-axis module whose dispatcher begins with counting, ends with a return, and contains
		the completion statements between them.
	astModuleNumPy : ast.Module
		NumPy counting module with a dispatcher that returns the completed state.
	identifiers : Default = defaultMatrixAxis
		Identifier mapping. `None` or an empty mapping uses `defaultMatrixAxis`.
	**override : Unpack[DefaultOverride]
		Nonempty `名CallableDispatcher`, `package`, `logicalPathAlgorithm`, and `名ModuleAlgorithm`
		values select the dispatcher and counting import. Nonempty `名DataclassInstance` and
		`名TqdmBoundary` values select the state and progress-display identifiers.

	Returns
	-------
	astModule : ast.Module
		New module containing the `itemgetter` import, transformed NumPy definitions, and remaining
		pile-axis definitions.

	Input Mutation
	--------------
	Both supplied syntax trees are modified. The pile-axis counting import and dispatcher, and both
	module docstrings, are removed. The NumPy progress calls and dispatcher are modified. The returned module shares the
	retained nodes with the supplied modules.
	"""
	identifiers = identifiers or defaultMatrixAxis
	名CallableDispatcher: str = override.get('名CallableDispatcher') or identifiers['function']['dispatcher']
	名Package: str = override.get('名Package') or identifiers['module']['package']
	logicalPathAlgorithm: str = override.get('logicalPathAlgorithm') or identifiers['logicalPath']['algorithm']
	名ModuleAlgorithm: str = override.get('名ModuleAlgorithm') or identifiers['module']['algorithm']

	NodeChanger(Be.ImportFrom.moduleIs(IfThis.isIdentifier(getLogicalPath(名Package, logicalPathAlgorithm, 名ModuleAlgorithm)))
		, Then.removeIt).visit(astModuleAxisPile)
	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(名CallableDispatcher))
		, NodeChanger(Be.FunctionDef.bodyIs(Be.at(0, Be.Expr.valueIs(Be.Constant.valueIs(str.__instancecheck__))))
			, Grab.bodyAttribute(Grab.index(0, Then.removeIt))).visit).visit(astModuleAxisPile)
	boxOfStatementsJoined: list[ast.stmt] = raiseIfNone(NodeTourist[ast.FunctionDef, list[ast.stmt]](
		Be.FunctionDef.nameIs(IfThis.isIdentifier(名CallableDispatcher)), Then.extractIt(DOT.body)).captureLastMatch(astModuleAxisPile))[1:-1]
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
		, NodeChanger(Be.Return, Then.insertThisAbove([astAssignStates, *boxOfStatementsJoined])).visit).visit(astModuleNumPy)
	removeDocstringModule(astModuleNumPy)
	removeDocstringModule(astModuleAxisPile)
	return Make.Module([Make.ImportFrom('operator', [Make.alias('itemgetter')]), *astModuleNumPy.body, *astModuleAxisPile.body])


def makeModulesAxis() -> None:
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

	ingredientsModule = IngredientsModule(epilogue=makeOrbit(parsePathFilename2astModule(pathFilenameAxisStrip), identifiers
		, 名CallableReflect=identifiers['function']['reflectStrip']))
	ingredientsModule.imports.extractImports(ingredientsModule.epilogue)
	toDisk(ingredientsModule, identifiers, {}, identifiers['module']['axisStripOrbit'])

	ingredientsModule = IngredientsModule(epilogue=makeOrbit(parsePathFilename2astModule(pathFilenameAxisStripGap), identifiers
		, 名CallableReflect=identifiers['function']['reflectStripGap']))
	ingredientsModule.imports.extractImports(ingredientsModule.epilogue)
	toDisk(ingredientsModule, identifiers, {}, identifiers['module']['axisStripGapOrbit'])

	ingredientsModule = IngredientsModule(epilogue=makeOrbit(parsePathFilename2astModule(pathFilenameAxisPileDeadEnd), identifiers
		, 名CallableReflect=identifiers['function']['reflectPileDeadEnd']))
	ingredientsModule.imports.extractImports(ingredientsModule.epilogue)
	toDisk(ingredientsModule, identifiers, {}, identifiers['module']['axisPileDeadEndOrbit'])

	ingredientsModule = IngredientsModule(epilogue=makeAxisPileOrbit(parsePathFilename2astModule(pathFilenameAxisPile)
		, parsePathFilename2astModule(pathFilenameAlgorithm), identifiers, 名CallableReflect=identifiers['function']['reflectPile']))
	ingredientsModule.imports.extractImports(ingredientsModule.epilogue)
	toDisk(ingredientsModule, identifiers, {}, identifiers['module']['axisPileOrbit'])

	ingredientsModule = IngredientsModule(epilogue=makeAxisPileNumPy(parsePathFilename2astModule(pathFilenameAxisPile)
		, parsePathFilename2astModule(makePathFilenameModule(pathRoot, logicalPathAlgorithm, identifiers['module']['numpy'])), identifiers))
	ingredientsModule.imports.extractImports(ingredientsModule.epilogue)
	toDisk(ingredientsModule, identifiers, {}, identifiers['module']['axisPileNumPy'])

if __name__ == '__main__':
	makeModulesAxis()
