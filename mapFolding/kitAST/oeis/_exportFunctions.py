from __future__ import annotations

from astToolkit import Be, DOT, Grab, Make, NodeChanger, NodeTourist, Then
from astToolkit.changeDef import extractClassDef, extractFunctionDef, inlineFunctionDef
from astToolkit.filesystem import parseLogicalPath2astModule
from humpy_cytoolz import compose_left
from hunterMakesPy import raiseIfNone
from itertools import chain
from mapFolding.kitAST import astModuleToIngredientsFunction, IfThis, IngredientsModule, toDisk
from mapFolding.kitAST.oeis._exportData import lookupDocstringsExport, lookupIdentifiersExport, lookupTypesExport
from mapFolding.kitAST.paths import getLogicalPath
from mapFolding.kitAST.theSSOT import defaultOEIS
from mapFolding.oeis import getMetadata
from mapFolding.theSSOT import settingsPackage
from operator import attrgetter, itemgetter, methodcaller
from pathlib import Path
from pydantic.alias_generators import to_snake
from ruff import find_ruff_bin
from typing import TYPE_CHECKING
import ast
#ruff: ignore[suspicious-subprocess-import] #=SIN= `subprocess`: Ruff exposes its formatter and lint fixes through the command line.
import subprocess

if TYPE_CHECKING:
	from collections.abc import Mapping
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.kitAST import IngredientsFunction
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from typing import Unpack

#================== Transformations ===================================================

def assignCallAboveReturn(astFunctionDef: ast.FunctionDef, 名Callable: str, 名Variable: str, annotation: ast.expr) -> None:
	"""Move the call to `名Callable` in the `return` of `astFunctionDef` to an annotated assignment above the `return`."""
	boxOfCalls: list[ast.Call] = []
	NodeTourist(Be.Return, NodeTourist(IfThis.isCallIdentifier(名Callable), Then.appendTo(boxOfCalls)).visit).visit(astFunctionDef)
	astCall, = boxOfCalls
	NodeChanger(Be.Return, NodeChanger(IfThis.isCallIdentifier(名Callable), Then.replaceWith(Make.Name(名Variable))).visit).visit(astFunctionDef)
	NodeChanger(Be.Return, Then.insertThisAbove([Make.AnnAssign(Make.Name(名Variable, Make.Store()), annotation, astCall)])).visit(astFunctionDef)

def makeLookupSnakeCase(astAST: ast.AST, lookupIdentifiers: Mapping[str, str]) -> dict[str, str]:
	"""Map each identifier in `astAST` that is not in snake case to its snake case, and each key of `lookupIdentifiers` to its value.

	An identifier that begins with an uppercase letter, such as a class, keeps its spelling unless `lookupIdentifiers` names it.
	"""
	boxOfIdentifiers: list[str] = []
	NodeTourist(Be.Name, compose_left(DOT.id, boxOfIdentifiers.append)).visit(astAST)
	NodeTourist(Be.arg, compose_left(DOT.arg, boxOfIdentifiers.append)).visit(astAST)
	NodeTourist(Be.FunctionDef, compose_left(DOT.name, boxOfIdentifiers.append)).visit(astAST)
	NodeTourist(Be.keyword.argIs(bool), compose_left(attrgetter('arg'), boxOfIdentifiers.append)).visit(astAST)
	NodeTourist(Be.alias, compose_left(DOT.name, boxOfIdentifiers.append)).visit(astAST)
	return {identifier: to_snake(identifier) for identifier in dict.fromkeys(boxOfIdentifiers)
		if not (identifier[0].isupper() or identifier.islower())} | dict(lookupIdentifiers)

def makeLookupTypes(astModuleTypes: ast.Module, lookupTypes: Mapping[str, str]) -> dict[str, ast.expr]:
	"""Map each type in `lookupTypes` to the name of its replacement, and each type alias in `astModuleTypes` to its value."""
	lookupReplacements: dict[str, ast.expr] = {identifier: Make.Name(identifierReplacement) for identifier, identifierReplacement in lookupTypes.items()}
	NodeTourist(Be.TypeAlias, Then.updateKeyValueIn(attrgetter('name.id'), DOT.value, lookupReplacements)).visit(astModuleTypes)
	return lookupReplacements

def renameIdentifiers(astAST: ast.AST, lookupIdentifiers: Mapping[str, str]) -> None:
	"""Rename each identifier in `lookupIdentifiers` in `astAST`, and in each string constant that mentions it.

	A longer identifier is renamed first, so that a mention of `getTriangleCells` does not become `get_triangleCells`.
	"""
	for identifier in sorted(lookupIdentifiers, key=len, reverse=True):
		findThis = IfThis.isIdentifier(identifier)
		doThat = Then.replaceWith(lookupIdentifiers[identifier])
		NodeChanger(Be.Name.idIs(findThis), Grab.idAttribute(doThat)).visit(astAST)
		NodeChanger(Be.arg.argIs(findThis), Grab.argAttribute(doThat)).visit(astAST)
		NodeChanger(Be.FunctionDef.nameIs(findThis), Grab.nameAttribute(doThat)).visit(astAST)
		NodeChanger(Be.ClassDef.nameIs(findThis), Grab.nameAttribute(doThat)).visit(astAST)
		NodeChanger(Be.keyword.argIs(findThis), Grab.argAttribute(doThat)).visit(astAST)
		NodeChanger(Be.alias.nameIs(findThis), Grab.nameAttribute(doThat)).visit(astAST)
		NodeChanger(Be.Constant.valueIs(IfThis.isStrContaining(identifier))
			, Grab.valueAttribute(methodcaller('replace', identifier, lookupIdentifiers[identifier]))).visit(astAST)

def setDocstrings(astAST: ast.AST, lookupDocstrings: Mapping[str, str]) -> None:
	"""Replace the docstring of each function in `astAST` that `lookupDocstrings` names."""
	for identifier, docstring in lookupDocstrings.items():
		NodeChanger(IfThis.isFunctionDefIdentifier(identifier)
			, Grab.bodyAttribute(Grab.index(0, Then.replaceWith(Make.Expr(Make.Constant(docstring)))))
		).visit(astAST)

def substituteNames(astAST: ast.AST, lookupReplacements: Mapping[str, ast.expr]) -> None:
	"""Replace each name in `astAST` that `lookupReplacements` maps with its replacement."""
	NodeChanger(Be.Name.idIs(lookupReplacements.__contains__), compose_left(DOT.id, lookupReplacements.__getitem__)).visit(astAST)

def _makeAssertEqual(astCall: ast.Call) -> ast.Assert:
	return Make.Assert(Make.Compare(astCall.args[0], [Make.Eq()], [astCall.args[1]]))

def _split_into2map(astCall: ast.Call) -> ast.Call:
	iterable, sizes = astCall.args
	return Make.Call(Make.Name('map'), [Make.Name('list'), Make.Call(Make.Name('map'), [
		Make.Call(Make.Name('partial'), [Make.Name('islice'), Make.Call(Make.Name('iter'), [iterable])])
		, sizes
	])])

#================== Exports ===========================================================

def getLookupExport(identifiers: Default) -> dict[identifierDotAttribute, tuple[str, ...]]:
	"""Map the logical path of each source module to the functions that the export copies from it, in their exported order."""
	return {
		getLogicalPath(settingsPackage.identifierPackage, identifiers['logicalPath']['sourceDataStructures']): (
			identifiers['function']['makeTriangle'], identifiers['function']['makeLookupDiagonal'])
		, getLogicalPath(settingsPackage.identifierPackage, identifiers['logicalPath']['sourceMetadata']): (
			identifiers['function']['makeCoordinatesRow'], identifiers['function']['getMetadataTriangle'], identifiers['function']['getTriangle']
			, identifiers['function']['getTriangleDiagonal'], identifiers['function']['getTriangleCells'])
	}

def exportTriangles(identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	identifiers = identifiers or defaultOEIS
	名CallableFormat: str = identifiers['function']['formatOEISid']
	名CallableGetMetadata: str = identifiers['function']['getMetadataTriangle']
	名CallableHalfRoundedUp: str = identifiers['function']['halfRoundedUp']
	名CallableMakeLayout: str = identifiers['function']['makeMetadataTriangle']
	名BFile: str = identifiers['variable']['bFile']
	名ClassBFile: str = identifiers['variable']['exportBFile']
	名Metadata: str = identifiers['variable']['metadata']
	名Offset: str = identifiers['variable']['offset']
	名ValuesKnown: str = identifiers['variable']['valuesKnown']
	logicalPathDataBaskets: identifierDotAttribute = getLogicalPath(settingsPackage.identifierPackage, identifiers['logicalPath']['sourceDataBaskets'])
	logicalPathMetadata: identifierDotAttribute = getLogicalPath(settingsPackage.identifierPackage, identifiers['logicalPath']['sourceMetadata'])

	lookupExport: dict[identifierDotAttribute, tuple[str, ...]] = getLookupExport(identifiers)
	lookupModule: dict[identifierDotAttribute, ast.Module] = dict(zip(lookupExport, map(parseLogicalPath2astModule, lookupExport), strict=True))
	astModuleDataBaskets: ast.Module = parseLogicalPath2astModule(logicalPathDataBaskets)
	astFunctionDefFormat: ast.FunctionDef = raiseIfNone(extractFunctionDef(parseLogicalPath2astModule(
		getLogicalPath(settingsPackage.identifierPackage, identifiers['logicalPath']['sourceBeDRY'])), 名CallableFormat))

	ingredientsModule = IngredientsModule()
	ingredientsModule.appendIngredientsFunction(*(astModuleToIngredientsFunction(lookupModule[logicalPath], 名Callable)
		for logicalPath, boxOf名Callable in lookupExport.items() for 名Callable in boxOf名Callable))
	for logicalPath in (*lookupExport, logicalPathDataBaskets):
		ingredientsModule.removeImportFromModule(logicalPath)
	ingredientsModule.imports.addImportFrom_asStr(identifiers['logicalPath']['export'], 名ClassBFile)
	ingredientsModule.imports.addImportFrom_asStr('typing', 'TypedDict')
	ingredientsModule.imports.typeChecking.addImportFrom_asStr('collections.abc', 'Sequence')

	名ClassMetadata: str = raiseIfNone(NodeTourist[ast.Name, str](Be.Name, DOT.id).captureLastMatch(
		raiseIfNone(raiseIfNone(extractFunctionDef(lookupModule[logicalPathMetadata], 名CallableGetMetadata)).returns)))
	astClassDefMetadata: ast.ClassDef = raiseIfNone(extractClassDef(astModuleDataBaskets, 名ClassMetadata))
	boxOfFields: list[ast.AnnAssign] = []
	NodeTourist(Be.ClassDef.nameIs({*map(DOT.id, filter(Be.Name, astClassDefMetadata.bases))}.__contains__)
		, NodeTourist(Be.AnnAssign.targetIs(Be.Name.idIs({名Offset, 名ValuesKnown}.__contains__)), Then.appendTo(boxOfFields)).visit
	).visit(astModuleDataBaskets)
	NodeTourist(Be.AnnAssign, Then.appendTo(boxOfFields)).visit(astClassDefMetadata)
	ingredientsModule.appendPrologue(statement=Make.ClassDef(名ClassMetadata, [Make.Name('TypedDict')], body=[
		Make.Expr(Make.Constant(lookupDocstringsExport[名ClassMetadata])), *boxOfFields]))

	boxOfLayouts: list[ast.AnnAssign] = []
	NodeTourist(Be.AnnAssign.targetIs(IfThis.isNameIdentifier(identifiers['variable']['dictionaryTriangle'])), Then.appendTo(boxOfLayouts)
		).visit(lookupModule[logicalPathMetadata])
	ingredientsModule.appendEpilogue(statement=boxOfLayouts)
	findThisLayout = IfThis.isCallIdentifier(名CallableMakeLayout)
	keywordValuesKnown: ast.keyword = Make.keyword(名ValuesKnown, Make.Dict())
	boxOfOEISid: list[ast.expr] = []
	NodeTourist(findThisLayout, compose_left(DOT.args, boxOfOEISid.extend)).visit(ingredientsModule.epilogue)
	for astConstant in filter(Be.Constant, boxOfOEISid):
		NodeChanger(IfThis.isAllOf(findThisLayout, Be.Call.argsIs(Be.at(0, IfThis.isConstant_value(astConstant.value))))
			, Grab.keywordsAttribute([Make.keyword(名Offset, Make.Constant(getMetadata(str(astConstant.value))['offset'])), keywordValuesKnown].__add__)
		).visit(ingredientsModule.epilogue)
	NodeChanger(findThisLayout, Grab.andDoAllOf([
		Grab.funcAttribute(Then.replaceWith(Make.Name(名ClassMetadata)))
		, Grab.argsAttribute(Then.replaceWith([]))
	])).visit(ingredientsModule.epilogue)
	NodeChanger(IfThis.isCallIdentifier('compose_left'), Then.replaceWith(Make.Name(名CallableHalfRoundedUp))).visit(ingredientsModule.epilogue)
	ingredientsModule.appendPrologue(statement=Make.FunctionDef(名CallableHalfRoundedUp
		, Make.arguments(list_arg=[Make.arg('nRow', Make.Name('int'))])
		, [Make.Return(Make.FloorDiv.join([Make.Add.join([Make.Name('nRow'), Make.Constant(1)]), Make.Constant(2)]))]
		, returns=Make.Name('int')))

	astModule: ast.Module = Make.Module(ingredientsModule.body)
	setDocstrings(astModule, lookupDocstringsExport)
	substituteNames(astModule, makeLookupTypes(parseLogicalPath2astModule(
		getLogicalPath(settingsPackage.identifierPackage, identifiers['logicalPath']['sourceTypes'])), lookupTypesExport))
	NodeChanger(IfThis.isCallIdentifier('split_into'), _split_into2map).visit(astModule)
	assignCallAboveReturn(raiseIfNone(extractFunctionDef(astModule, identifiers['function']['makeTriangle'])), 'takewhile', 'rows'
		, Make.Subscript(Make.Name('Iterator'), Make.Subscript(Make.Name('list'), Make.Name('int'))))
	assignCallAboveReturn(raiseIfNone(extractFunctionDef(astModule, identifiers['function']['getTriangle'])), 'takewhile', 'indices'
		, Make.Subscript(Make.Name('Iterator'), Make.Name('int')))

	astFunctionDefGetMetadata: ast.FunctionDef = raiseIfNone(extractFunctionDef(astModule, 名CallableGetMetadata))
	inlineFunctionDef(identifiers['function']['getTriangleDiagonal'], Make.Module([
		raiseIfNone(extractFunctionDef(astModule, identifiers['function']['getTriangleDiagonal'])), astFunctionDefGetMetadata]))
	NodeChanger(Be.FunctionDef, Grab.decorator_listAttribute(Then.replaceWith([]))).visit(astFunctionDefGetMetadata)
	ast_exprMetadata: ast.expr = raiseIfNone(NodeTourist[ast.Return, ast.expr | None](Be.Return, DOT.value).captureLastMatch(astFunctionDefGetMetadata))
	astSubscriptValuesKnown: ast.Subscript = Make.Subscript(Make.Name(名Metadata), Make.Constant(名ValuesKnown))
	astAttributeIndices: ast.Attribute = Make.Attribute(Make.Name(名BFile), 'indices')
	astAttributeData: ast.Attribute = Make.Attribute(Make.Name(名BFile), 'data')
	NodeChanger(Be.Return, Then.insertThisAbove([
		Make.Assign([Make.Name(名Metadata, Make.Store())], ast_exprMetadata)
		, Make.If(Make.UnaryOp(Make.Not(), astSubscriptValuesKnown), [
			Make.Assign([Make.Name(名BFile, Make.Store())], Make.Call(Make.Name(名ClassBFile), [
				raiseIfNone(NodeTourist[ast.Subscript, ast.expr](Be.Subscript, DOT.slice).captureLastMatch(ast_exprMetadata))]))
			, Make.If(Make.And.join([
				Make.Compare(astAttributeIndices, [Make.IsNot()], [Make.Constant(None)])
				, Make.Compare(astAttributeData, [Make.IsNot()], [Make.Constant(None)])
			]), [Make.Expr(Make.Call(Make.Attribute(astSubscriptValuesKnown, 'update'), [
				Make.Call(Make.Name('zip'), [astAttributeIndices, astAttributeData], [Make.keyword('strict', Make.Constant(value=True))])
			]))])
		])
	])).visit(astFunctionDefGetMetadata)
	NodeChanger(Be.Return, Grab.valueAttribute(Then.replaceWith(Make.Name(名Metadata)))).visit(astFunctionDefGetMetadata)
	NodeChanger(IfThis.isCallIdentifier(名CallableFormat), Then.replaceWith(raiseIfNone(NodeTourist[ast.Return, ast.expr](Be.Return.valueIs(Be.Call)
		, compose_left(DOT.value, DOT.args, itemgetter(-1))).captureLastMatch(astFunctionDefFormat)))).visit(astModule)
	NodeChanger(IfThis.isFunctionDefIdentifier(identifiers['function']['getTriangleCells'])
		, NodeChanger(IfThis.isCallIdentifier('max'), Grab.keywordsAttribute(Then.replaceWith([
			Make.keyword('default', Make.Sub.join([Make.Subscript(Make.Name(名Metadata), Make.Constant(名Offset)), Make.Constant(1)]))
		]))).visit).visit(astModule)

	renameIdentifiers(astModule, makeLookupSnakeCase(astModule, lookupIdentifiersExport))
	astModule.body.insert(0, Make.Expr(Make.Constant(lookupDocstringsExport[identifiers['module']['triangles']])))
	return toDisk(IngredientsModule(epilogue=astModule), identifiers, override, override.get('名Module') or identifiers['module']['triangles'])

def exportTestsTriangles(identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	identifiers = identifiers or defaultOEIS
	名DictionaryTriangle: str = identifiers['variable']['dictionaryTriangle']
	名ValuesKnown: str = identifiers['variable']['valuesKnown']
	logicalPathTriangles: identifierDotAttribute = f"{identifiers['logicalPath']['export']}.{identifiers['module']['triangles']}"
	astModuleSource: ast.Module = Make.Module([*chain.from_iterable(DOT.body(parseLogicalPath2astModule(
		getLogicalPath(settingsPackage.identifierPackage, identifiers['logicalPath'][label])))
		for label in ('sourceConftest', 'sourceTestsDataStructures', 'sourceTestsOEIS'))])
	NodeChanger(Be.ImportFrom.moduleIs({getLogicalPath(settingsPackage.identifierPackage, identifiers['logicalPath'][label])
			for label in ('sourceDataStructures', 'sourceOEIS')}.__contains__)
		, Grab.moduleAttribute(Then.replaceWith(logicalPathTriangles))).visit(astModuleSource)
	NodeChanger(Be.ImportFrom.moduleIs(methodcaller('startswith', settingsPackage.identifierPackage)), Then.removeIt).visit(astModuleSource)

	lookupSamples: dict[str, ast.expr | None] = {}
	NodeTourist(Be.AnnAssign.targetIs(Be.Name), Then.updateKeyValueIn(attrgetter('target.id'), DOT.value, lookupSamples)).visit(
		parseLogicalPath2astModule(getLogicalPath(settingsPackage.identifierPackage, identifiers['logicalPath']['sourceSamplesTriangles'])))
	NodeChanger(Be.Name.idIs(lookupSamples.__contains__), compose_left(DOT.id, lookupSamples.__getitem__)).visit(astModuleSource)
	NodeChanger(Be.Expr.valueIs(IfThis.isCallIdentifier('assertEqualTo')), compose_left(DOT.value, _makeAssertEqual)).visit(astModuleSource)
	substituteNames(astModuleSource, makeLookupTypes(parseLogicalPath2astModule(
		getLogicalPath(settingsPackage.identifierPackage, identifiers['logicalPath']['sourceTypes'])), lookupTypesExport))

	ingredientsFixture: IngredientsFunction = astModuleToIngredientsFunction(astModuleSource, 名ValuesKnown)
	名OEISid: str = raiseIfNone(NodeTourist[ast.arg, str](Be.arg, DOT.arg).captureLastMatch(ingredientsFixture.astFunctionDef.args))
	requestParam: ast.Attribute = Make.Attribute(Make.Name('request'), 'param')
	NodeChanger(Be.arguments, Grab.argsAttribute([Make.arg('monkeypatch', Make.Attribute(Make.Name('pytest'), 'MonkeyPatch'))].__add__)
		).visit(ingredientsFixture.astFunctionDef)
	NodeChanger(Be.FunctionDef, Grab.andDoAllOf([
		Grab.returnsAttribute(attrgetter('slice'))
		, Grab.bodyAttribute(Then.replaceWith([
			Make.Expr(Make.Constant(lookupDocstringsExport[名ValuesKnown]))
			, Make.Expr(Make.Call(Make.Attribute(Make.Name('monkeypatch'), 'setitem'), [
				Make.Subscript(Make.Name(名DictionaryTriangle), Make.Name(名OEISid)), Make.Constant(名ValuesKnown), Make.Dict()]))
			, Make.Expr(Make.Call(Make.Attribute(Make.Name('monkeypatch'), 'setattr'), [Make.Constant('requests.get')
				, Make.Call(Make.Name('Mock'), list_keyword=[Make.keyword('return_value', Make.Call(Make.Name('Mock'), list_keyword=[
					Make.keyword('text', Make.Call(Make.Attribute(Make.Constant('\n'), 'join'), [Make.Call(Make.Name('starmap'), [
						Make.Attribute(Make.Constant('{} {}'), 'format'), Make.Call(Make.Attribute(requestParam, 'items'))
					])]))
				]))])
			]))
			, Make.Return(requestParam)
		]))
	])).visit(ingredientsFixture.astFunctionDef)
	ingredientsFixture.imports.addImportFrom_asStr(logicalPathTriangles, 名DictionaryTriangle)
	ingredientsFixture.imports.addImportFrom_asStr('itertools', 'starmap')
	ingredientsFixture.imports.addImportFrom_asStr('unittest.mock', 'Mock')

	boxOf名Test: list[str] = []
	for 名Callable in chain.from_iterable(getLookupExport(identifiers).values()):
		NodeTourist(Be.FunctionDef.nameIs(methodcaller('startswith', f'test_{名Callable}')), compose_left(DOT.name, boxOf名Test.append)
			).visit(astModuleSource)
	ingredientsModule = IngredientsModule(ingredientsFixture)
	ingredientsModule.appendIngredientsFunction(*(astModuleToIngredientsFunction(astModuleSource, 名Test) for 名Test in dict.fromkeys(boxOf名Test)))
	ingredientsModule.imports.typeChecking.addImportFrom_asStr('collections.abc', 'Mapping')
	ingredientsModule.imports.typeChecking.addImportFrom_asStr('collections.abc', 'Sequence')

	astModule: ast.Module = Make.Module(ingredientsModule.body)
	renameIdentifiers(astModule, makeLookupSnakeCase(astModule, lookupIdentifiersExport))
	astModule.body.insert(0, Make.Expr(Make.Constant(lookupDocstringsExport[identifiers['module']['exportTests']])))
	return toDisk(IngredientsModule(epilogue=astModule), identifiers, override, override.get('名Module') or identifiers['module']['exportTests'])

def formatModule(pathFilename: PurePath, pathFilenameRuff: PurePath) -> None:
	"""Format `pathFilename` with the Ruff settings of the receiving package, then check it."""
	ruff: str = find_ruff_bin()
	subprocess.run([ruff, 'check', '--fix-only', '--config', pathFilenameRuff, pathFilename], check=True)
	subprocess.run([ruff, 'format', '--config', pathFilenameRuff, pathFilename], check=True)
	subprocess.run([ruff, 'check', '--no-fix', '--config', pathFilenameRuff, pathFilename], check=True)

if __name__ == '__main__':
	pathRepository = Path('/clones/oeis-tools')
	pathFilenameRuff: Path = pathRepository / 'pyproject.toml'
	formatModule(exportTriangles(pathFilename=pathRepository / 'src' / 'oeis_tools' / 'triangles.py'), pathFilenameRuff)
	formatModule(exportTestsTriangles(pathFilename=pathRepository / 'tests' / 'test_triangles.py'), pathFilenameRuff)
