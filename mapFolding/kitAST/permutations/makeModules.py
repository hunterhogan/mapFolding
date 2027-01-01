from __future__ import annotations

from astToolkit import Be, DOT, Grab, Make, NodeChanger, NodeTourist, Then
from astToolkit.filesystem import parsePathFilename2astModule
from humpyToolz import compose
from hunterMakesPy import raiseIfNone
from mapFolding.kitAST import annexFunctions, IfThis, makeIngredientsModule, renameArg, renameName, toDisk
from mapFolding.kitAST.paths import getModule
from mapFolding.kitAST.theSSOT import defaultPermutations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.kitAST import IngredientsModule
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from typing import Unpack
	import ast

def makeSemi(astModule: ast.Module, astModuleTypes: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	identifiers = identifiers or defaultPermutations
	名CallableCrossings: str = override.get('名CallableCrossings') or identifiers['function']['crossings']
	名CallableFoldings: str = override.get('名CallableFoldings') or identifiers['function']['foldings']
	名CrossingToDo: str = override.get('名CrossingToDo') or identifiers['variable']['crossingToDo']
	名EquivalenceClasses: str = override.get('名EquivalenceClasses') or identifiers['variable']['equivalenceClasses']
	名Interval: str = override.get('名Interval') or identifiers['variable']['interval']
	名Milepost: str = override.get('名Milepost') or identifiers['variable']['milepost']
	名Module: str = override.get('名Module') or identifiers['module']['semi']
	名Symmetric: str = override.get('名Symmetric') or identifiers['variable']['symmetric']
	boxOfWind: set[str] = {
		override.get('名Wind') or identifiers['variable']['wind']
		, override.get('名WindStop') or identifiers['variable']['windStop']
		, override.get('名WindStopProximal') or identifiers['variable']['windStopProximal']}

	NodeChanger(IfThis.isFunctionDefIdentifier(名CallableCrossings), Grab.andDoAllOf([
		NodeChanger(Be.If.testIs(Be.Compare.leftIs(Be.BinOp.opIs(Be.Mod))), Then.removeIt).visit
		, NodeChanger(Be.If.testIs(Be.BoolOp), DOT.body).visit
		, NodeChanger(IfThis.isAnyOf(
				Be.AnnAssign.targetIs(Be.Name.idIs(boxOfWind.__contains__))
				, IfThis.isAssignAndTargets0Is(Be.Name.idIs(boxOfWind.__contains__)))
			, Then.removeIt).visit
		, NodeChanger(IfThis.isAnyOf(Be.BoolOp, Be.UnaryOp.opIs(Be.Not), Be.Name.idIs(boxOfWind.__contains__)), Then.removeIt).visit
	])).visit(astModule)

	名Foldings: str = getIdentifierReturned(名CallableFoldings, astModule)
	NodeChanger(IfThis.isFunctionDefIdentifier(名CallableFoldings), Grab.andDoAllOf([
		NodeChanger(Be.BinOp.opIs(Be.Mod), Then.replaceWith(Make.UnaryOp(Make.Not(), Make.Name(名Symmetric)))).visit
		, NodeChanger(Be.If.testIs(IfThis.isNameIdentifier(名EquivalenceClasses)), Then.replaceWith(
			Make.If(Make.UnaryOp(Make.Not(), Make.Name(名Symmetric)), [
				Make.Assign([Make.Name(名Foldings, Make.Store())], Make.Call(Make.Attribute(Make.Name('numpy'), 'insert'), [
					Make.Add.join([Make.Name(名Foldings), Make.Name('oneIndexed')])
					, Make.Constant(0)
					, Make.Add.join([Make.Name('leafOrigin'), Make.Name('oneIndexed')])
				], [Make.keyword('axis', Make.Constant(1))]))]))).visit
	])).visit(astModule)
	renameParameter(名EquivalenceClasses, 名Symmetric, astModule)

	boxOfTypeAlias: list[ast.stmt] = []
	NodeTourist(Be.TypeAlias.nameIs(Be.Name.idIs({名CrossingToDo, 名Interval, 名Milepost}.__contains__)), Then.appendTo(boxOfTypeAlias)).visit(astModuleTypes)
	astModuleTypeAlias: ast.Module = Make.Module(boxOfTypeAlias)
	NodeChanger(IfThis.isNameIdentifier('bool'), Then.removeIt).visit(astModuleTypeAlias)
	NodeChanger(Be.TypeAlias.nameIs(IfThis.isNameIdentifier(名CrossingToDo))
		, NodeChanger(Be.Tuple, Grab.eltsAttribute(Grab.index(-1, Then.removeIt))).visit).visit(astModuleTypeAlias)

	ingredientsModule: IngredientsModule = annexFunctions(astModuleTypeAlias, astModule)
	ingredientsModule.imports.addImportFrom_asStr('hunterMakesPy', 'oneIndexed')
	ingredientsModule.imports.addImportFrom_asStr(identifiers['module']['package'], 'leafOrigin')
	ingredientsModule.imports.addImport_asStr('numpy')
	return toDisk(ingredientsModule, identifiers, override, 名Module)

def makeStamps(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	identifiers = identifiers or defaultPermutations
	名CallableCanonical: str = override.get('名CallableCanonical') or identifiers['function']['canonical']
	名CallableCrossings: str = override.get('名CallableCrossings') or identifiers['function']['crossings']
	名CallableFoldings: str = override.get('名CallableFoldings') or identifiers['function']['foldings']
	名EquivalenceClasses: str = override.get('名EquivalenceClasses') or identifiers['variable']['equivalenceClasses']
	名Module: str = override.get('名Module') or identifiers['module']['stamps']
	名Symmetric: str = override.get('名Symmetric') or identifiers['variable']['symmetric']

	名Foldings: str = getIdentifierReturned(名CallableFoldings, astModule)
	n: str = raiseIfNone(NodeTourist(IfThis.isFunctionDefIdentifier(名CallableCrossings)
		, NodeTourist(Be.arg, DOT.arg).captureLastMatch).captureLastMatch(astModule))

	ast_exprRange: ast.expr = Make.Call(Make.Attribute(Make.Name('numpy'), 'arange'), [Make.Name(n)])
	rotateFoldings: ast.Assign = Make.Assign([Make.Name(名Foldings, Make.Store())], Make.Call(
		Make.Attribute(Make.Subscript(Make.Name(名Foldings), Make.Tuple([
			Make.Slice()
			, Make.Mod.join([
				Make.Call(Make.Attribute(Make.Attribute(Make.Name('numpy'), 'add'), 'outer'), [ast_exprRange, ast_exprRange])
				, Make.Name(n)])
		])), 'reshape')
		, [Make.UnaryOp(Make.USub(), Make.Constant(1)), Make.Name(n)]))
	selectCanonical: ast.If = Make.If(Make.Name(名EquivalenceClasses), [
		Make.Assign([Make.Name(名Foldings, Make.Store())], Make.Subscript(
			Make.Name(名Foldings), Make.Call(Make.Name(名CallableCanonical), [Make.Name(名Foldings)])))])

	NodeChanger(IfThis.isFunctionDefIdentifier(名CallableFoldings), Grab.andDoAllOf([
		NodeChanger(IfThis.isNameIdentifier(n), Then.replaceWith(Make.Sub.join([Make.Name(n), Make.Constant(1)]))).visit
		, NodeChanger(Be.BoolOp, NodeChanger(Be.UnaryOp.opIs(Be.Not), Then.removeIt).visit).visit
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
	pathFilename: PurePath = makeSemi(getModule(identifiers=defaultPermutations)
		, getModule(defaultPermutations['module']['types']), defaultPermutations)
	makeStamps(parsePathFilename2astModule(pathFilename), defaultPermutations)

if __name__ == '__main__':
	makeModulesPermutations()
