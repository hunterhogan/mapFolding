from __future__ import annotations

from astToolkit import Be, DOT, Grab, Make, NodeChanger, NodeTourist, Then
from astToolkit.filesystem import parsePathFilename2astModule
from humpyToolz import compose
from hunterMakesPy import raiseIfNone
from mapFolding.kitAST import IfThis, makeIngredientsModule, renameArg, renameName, toDisk
from mapFolding.kitAST.paths import getModule
from mapFolding.kitAST.theSSOT import defaultPermutations
from operator import not_
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.kitAST import IngredientsModule
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from typing import Unpack
	import ast

def makeSemi(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	identifiers = identifiers or defaultPermutations
	名CallableCrossingToDo: str = override.get('名CallableCrossingToDo') or identifiers['function']['crossingToDo']
	名CallableFoldings: str = override.get('名CallableFoldings') or identifiers['function']['foldings']
	名EquivalenceClasses: str = override.get('名EquivalenceClasses') or identifiers['variable']['equivalenceClasses']
	名Module: str = override.get('名Module') or identifiers['module']['semi']
	名Symmetric: str = override.get('名Symmetric') or identifiers['variable']['symmetric']
	boxOfWind: set[str] = {
		override.get('名Wind') or identifiers['variable']['wind']
		, override.get('名WindShort') or identifiers['variable']['windShort']
		, override.get('名WindStop') or identifiers['variable']['windStop']
		, override.get('名WindStopMilepost') or identifiers['variable']['windStopMilepost']
		, override.get('名WindStopProximal') or identifiers['variable']['windStopProximal']}

	NodeChanger(IfThis.isFunctionDefIdentifier(名CallableCrossingToDo), NodeChanger(Be.If, Then.removeIt).visit).visit(astModule)
	NodeChanger(Be.Call.funcIs(Be.Attribute.attrIs(IfThis.isIdentifier('append')))
		, NodeChanger(Be.Call.funcIs(Be.Attribute.attrIs(IfThis.isIdentifier('compress'))), compose(DOT.value, DOT.func)).visit).visit(astModule)
	NodeChanger(IfThis.isAllOf(
			IfThis.matchesNeitherMeNorAnyDescendant(Be.Tuple)
			, compose(not_, IfThis.matchesNeitherMeNorAnyDescendant(Be.Name.idIs(boxOfWind.__contains__))))
		, Then.removeIt).visit(astModule)
	NodeChanger(IfThis.isAllOf(
			Be.Call.funcIs(Be.Attribute.attrIs(IfThis.isIdentifier('concatenate')))
			, Be.Call.argsIs(Be.at(0, Be.Tuple.eltsIs(not_))))
		, Then.removeIt).visit(astModule)

	名Foldings: str = getIdentifierReturned(名CallableFoldings, astModule)
	NodeChanger(IfThis.isFunctionDefIdentifier(名CallableFoldings), Grab.andDoAllOf([
		NodeChanger(Be.BinOp.opIs(Be.Mod), Then.replaceWith(Make.UnaryOp(Make.Not(), Make.Name(名Symmetric)))).visit
		, NodeChanger(Be.If.testIs(IfThis.isNameIdentifier(名EquivalenceClasses)), Then.replaceWith(
			Make.If(Make.UnaryOp(Make.Not(), Make.Name(名Symmetric)), [
				Make.Assign([Make.Name(名Foldings, Make.Store())], Make.Call(Make.Attribute(Make.Name('numpy'), 'insert'), [
					Make.Add.join([Make.Name(名Foldings), Make.Constant(1)])
					, Make.Constant(0)
					, Make.Name('leafOrigin')
				], [Make.keyword('axis', Make.Constant(1))]))]))).visit
	])).visit(astModule)
	renameParameter(名EquivalenceClasses, 名Symmetric, astModule)

	ingredientsModule: IngredientsModule = makeIngredientsModule(astModule)
	ingredientsModule.imports.addImportFrom_asStr(identifiers['module']['package'], 'leafOrigin')
	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeStamps(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Derive stamp-folding enumeration from the semi-meander module and write the result.

	(AI generated docstring)

	You can supply the syntax tree of the module written by `makeSemi`. Each stamp folding has
	one cyclic rotation with leaf zero first, and those rotations are the semi-meanders. The
	generated `makeFoldings` therefore includes every cyclic rotation of each semi-meander,
	then selects canonical representatives when equivalence classes are requested.

	The generated entry point enumerates one fewer crossing than its number of stamps.
	`identifiers` and `override` select the source identifiers and output location through
	`mapFolding.kitAST.theSSOT.defaultPermutations` and `mapFolding.kitAST.toDisk`. The input tree
	is modified in place. The returned path names the written module.
	"""
	identifiers = identifiers or defaultPermutations
	名CallableCanonical: str = override.get('名CallableCanonical') or identifiers['function']['canonical']
	名CallableCrossingToDo: str = override.get('名CallableCrossingToDo') or identifiers['function']['crossingToDo']
	名CallableFoldings: str = override.get('名CallableFoldings') or identifiers['function']['foldings']
	名EquivalenceClasses: str = override.get('名EquivalenceClasses') or identifiers['variable']['equivalenceClasses']
	名Module: str = override.get('名Module') or identifiers['module']['stamps']
	名Symmetric: str = override.get('名Symmetric') or identifiers['variable']['symmetric']

	名Foldings: str = getIdentifierReturned(名CallableFoldings, astModule)
	n: str = raiseIfNone(NodeTourist(IfThis.isFunctionDefIdentifier(名CallableCrossingToDo)
		, NodeTourist(Be.arg, DOT.arg).captureLastMatch).captureLastMatch(astModule))

	ast_exprTotalLeaves: ast.expr = Make.Add.join([Make.Name(n), Make.Constant(1)])
	ast_exprRange: ast.expr = Make.Call(Make.Attribute(Make.Name('numpy'), 'arange'), [ast_exprTotalLeaves])
	rotateFoldings: ast.Assign = Make.Assign([Make.Name(名Foldings, Make.Store())], Make.Call(
		Make.Attribute(Make.Subscript(Make.Name(名Foldings), Make.Tuple([
			Make.Slice()
			, Make.Mod.join([
				Make.Call(Make.Attribute(Make.Attribute(Make.Name('numpy'), 'add'), 'outer'), [ast_exprRange, ast_exprRange])
				, ast_exprTotalLeaves])
		])), 'reshape')
		, [Make.UnaryOp(Make.USub(), Make.Constant(1)), ast_exprTotalLeaves]))
	selectCanonical: ast.If = Make.If(Make.Name(名EquivalenceClasses), [
		Make.Assign([Make.Name(名Foldings, Make.Store())], Make.Subscript(
			Make.Name(名Foldings), Make.Call(Make.Name(名CallableCanonical), [Make.Name(名Foldings)])))])

	NodeChanger(IfThis.isCallIdentifier(名CallableCrossingToDo)
		, NodeChanger(IfThis.isNameIdentifier(n), Then.replaceWith(Make.Sub.join([Make.Name(n), Make.Constant(1)]))).visit).visit(astModule)
	NodeChanger(IfThis.isFunctionDefIdentifier(名CallableFoldings), Grab.andDoAllOf([
		NodeChanger(Be.BoolOp, NodeChanger(Be.UnaryOp.opIs(Be.Not), Then.removeIt).visit).visit
		, NodeChanger(Be.If.testIs(Be.UnaryOp.opIs(Be.Not)), Then.insertThisBelow([rotateFoldings, selectCanonical])).visit
		, NodeChanger(Be.If.testIs(Be.UnaryOp.opIs(Be.Not)), DOT.body).visit
	])).visit(astModule)
	renameParameter(名Symmetric, 名EquivalenceClasses, astModule)

	return toDisk(makeIngredientsModule(astModule), identifiers, override, 名Module)

def getIdentifierReturned(名Callable: str, astModule: ast.Module) -> str:
	return raiseIfNone(NodeTourist(IfThis.isFunctionDefIdentifier(名Callable)
		, NodeTourist(Be.Return.valueIs(Be.Name), compose(DOT.id, DOT.value)).captureLastMatch).captureLastMatch(astModule))

def renameParameter(identifier: str, identifierNew: str, node: ast.AST) -> None:
	renameArg(identifier, identifierNew, node)
	renameName(identifier, identifierNew, node)
	NodeChanger(IfThis.is_keywordIdentifier(identifier), Grab.argAttribute(Then.replaceWith(identifierNew))).visit(node)

def makeModulesPermutations() -> None:
	pathFilename: PurePath = makeSemi(getModule(identifiers=defaultPermutations), defaultPermutations)
	makeStamps(parsePathFilename2astModule(pathFilename), defaultPermutations)

if __name__ == '__main__':
	makeModulesPermutations()
