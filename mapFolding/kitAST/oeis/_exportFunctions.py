from __future__ import annotations

from astToolkit import Be, DOT, Grab, IfThis, Make, NodeChanger, NodeTourist, Then
from astToolkit.changeDef import extractClassDef, extractFunctionDef, inlineFunctionDef
from astToolkit.filesystem import parseLogicalPath2astModule
from functools import partial, reduce
from humpy_cytoolz import compose_left
from hunterMakesPy import raiseIfNone
from hunterMakesPy.kitFilesystem import writeStringToHere
from io import StringIO
from mapFolding.kitAST import astModuleToIngredientsFunction, IngredientsModule, toDisk
from mapFolding.kitAST.theSSOT import defaultOEIS
from mapFolding.oeis import getMetadata
from mapFolding.theSSOT import settingsPackage
from operator import attrgetter, methodcaller
from pathlib import Path
from rope.base.libutils import get_string_module
from rope.base.project import get_no_project
from rope.refactor.occurrences import Finder
from rope.refactor.rename import rename_in_module
from ruff import find_ruff_bin
from tokenize import generate_tokens, NAME, TokenInfo
from typing import TYPE_CHECKING
#ruff: ignore[suspicious-subprocess-import] #=SIN= `subprocess`: Ruff exposes its formatter and lint fixes through the command line.
import subprocess

if TYPE_CHECKING:
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.kitAST import IngredientsFunction
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from typing import Unpack
	import ast

def _makeLayout(astCall: ast.Call) -> ast.Call:
	astConstant, = filter(Be.Constant, astCall.args)
	return Make.Call(Make.Name('MetadataOEISidTriangle'), list_keyword=[
		Make.keyword('offset', Make.Constant(getMetadata(astConstant.value)['offset']))
		, Make.keyword('valuesKnown', Make.Dict())
		, *astCall.keywords
	])

def _splitRows(astCall: ast.Call) -> ast.Call:
	boxOfIntegers, sizes = astCall.args
	return Make.Call(Make.Name('map'), [Make.Name('list'), Make.Call(Make.Name('map'), [
		Make.Call(Make.Name('partial'), [Make.Name('islice'), Make.Call(Make.Name('iter'), [boxOfIntegers])])
		, sizes
	])])

def _annotateTakewhile(astReturn: ast.Return) -> list[ast.stmt]:
	boxOfCalls: list[ast.Call] = []
	NodeTourist(IfThis.isCallIdentifier('takewhile'), boxOfCalls.append).visit(astReturn)
	astCall, = boxOfCalls
	if IfThis.isCallIdentifier('makeTriangle')(raiseIfNone(astReturn.value)):
		identifier: str = 'indices'
		annotation: ast.expr = Make.Name('int')
	else:
		identifier = 'rows'
		annotation = Make.Subscript(Make.Name('list'), Make.Name('int'))
	NodeChanger(IfThis.isCallIdentifier('takewhile'), Then.replaceWith(Make.Name(identifier))).visit(astReturn)
	return [
		Make.AnnAssign(Make.Name(identifier, Make.Store()), Make.Subscript(Make.Name('Iterator'), annotation), astCall)
		, astReturn
	]

def _loadBFileTerms(astReturn: ast.Return) -> list[ast.stmt]:
	indices: ast.Attribute = Make.Attribute(Make.Name('bFile'), 'indices')
	data: ast.Attribute = Make.Attribute(Make.Name('bFile'), 'data')
	valuesKnown: ast.Subscript = Make.Subscript(Make.Name('metadata'), Make.Constant('valuesKnown'))
	return [
		Make.Assign([Make.Name('metadata', Make.Store())], raiseIfNone(astReturn.value))
		, Make.If(Make.UnaryOp(Make.Not(), valuesKnown), [
			Make.Assign([Make.Name('bFile', Make.Store())], Make.Call(Make.Name('BFile'), [
				Make.Call(Make.Name('formatOEISid'), [Make.Name('oeisID')])
			]))
			, Make.If(Make.And.join([
				Make.Compare(indices, [Make.IsNot()], [Make.Constant(None)])
				, Make.Compare(data, [Make.IsNot()], [Make.Constant(None)])
			]), [Make.Expr(Make.Call(Make.Attribute(valuesKnown, 'update'), [
				Make.Call(Make.Name('zip'), [indices, data], [Make.keyword('strict', Make.Constant(value=True))])
			]))])
		])
		, Make.Return(Make.Name('metadata'))
	]

def _makeAssertEqual(astCall: ast.Call) -> ast.Assert:
	return Make.Assert(Make.Compare(astCall.args[0], [Make.Eq()], [astCall.args[1]]))

def _substituteTypes(astAST: ast.AST) -> None:
	NodeChanger(IfThis.isNameIdentifier('OEISid'), Then.replaceWith(Make.Name('str'))).visit(astAST)
	boxOfTypes: list[ast.TypeAlias] = []
	NodeTourist(Be.TypeAlias.nameIs(IfThis.isNameIdentifier('形Triangle')), boxOfTypes.append).visit(
		parseLogicalPath2astModule('mapFolding.theTypes'))
	astTypeAlias, = boxOfTypes
	NodeChanger(IfThis.isNameIdentifier('形Triangle'), Then.replaceWith(DOT.value(astTypeAlias))).visit(astAST)

def _setDocstring(astModule: ast.Module, identifier: str, docstring: str) -> None:
	NodeChanger(IfThis.isFunctionDefIdentifier(identifier)
		, Grab.bodyAttribute(Grab.index(0, Then.replaceWith(Make.Expr(Make.Constant(docstring)))))
	).visit(astModule)

def _documentTriangles(astModule: ast.Module) -> None:
	_setDocstring(astModule, 'getMetadataTriangle', """Get a triangle's layout and indexed b-file terms.

	(AI generated docstring)

	Parameters
	----------
	oeisID : str
		Registered triangle ID, ignoring case and outer spaces.

	Returns
	-------
	metadata : MetadataOEISidTriangle
		Shared layout and terms. If the download fails, the
		terms stay empty and the next lookup tries again.
	""")
	_setDocstring(astModule, 'getTriangle', """Group consecutive b-file terms into triangle rows.

	(AI generated docstring)

	Parameters
	----------
	oeisID : str
		Registered triangle ID.

	Returns
	-------
	triangle : dict[int, list[int]]
		Rows up to the first missing index, starting at the
		OEIS offset. The last row can be partial.
	""")
	_setDocstring(astModule, 'getTriangleDiagonal', """Select a diagonal from the triangle's known rows.

	(AI generated docstring)

	Parameters
	----------
	oeisID : str
		Registered triangle ID.
	次diagonal : int
		Distance from the end of a complete row, starting at 1.

	Returns
	-------
	diagonal : dict[int, int]
		Known cells by row, including the last partial row
		when it contains the selected cell.
	""")
	_setDocstring(astModule, 'getTriangleCells', """Index known b-file terms by row and column.

	(AI generated docstring)

	Parameters
	----------
	oeisID : str
		Registered triangle ID.

	Returns
	-------
	cells : dict[tuple[int, int], int]
		Known values keyed by the OEIS coordinates `(n, k)`.
		Gaps in the b-file leave the other keys unchanged.
	""")
	_setDocstring(astModule, 'makeTriangle', """Group integers into numbered rows.

	(AI generated docstring)

	Parameters
	----------
	boxOfIntegers : Iterable[int]
		Consecutive terms in row order.
	rowLength : Callable[[int], int]
		Number of cells in a complete row given its number.
	rowStart : int
		First row number.

	Returns
	-------
	triangle : dict[int, list[int]]
		Nonempty rows up to the first empty row.
	""")
	_setDocstring(astModule, 'makeLookupDiagonal', """Select diagonal cells using complete row lengths.

	(AI generated docstring)

	Parameters
	----------
	triangle : Mapping[int, Sequence[int]]
		Complete rows or prefixes keyed by row number.
	次diagonal : int
		Distance from the end of a complete row, starting at 1.
	rowLength : Callable[[int], int]
		Number of cells in a complete row given its number.

	Returns
	-------
	diagonal : dict[int, int]
		Each available cell keyed by its row number.
	""")

def exportTriangles(identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	identifiers = identifiers or defaultOEIS
	astModuleMetadata: ast.Module = parseLogicalPath2astModule('mapFolding.oeis._metadata')
	astModuleBaskets: ast.Module = parseLogicalPath2astModule('mapFolding.oeis._dataBaskets')
	astModuleStructures: ast.Module = parseLogicalPath2astModule('mapFolding.dataStructures')
	ingredientsModule = IngredientsModule(docstring="""Read OEIS b-files by row, diagonal, or cell.

(AI generated docstring)

The first lookup downloads the b-file. Later lookups reuse its terms.
""")
	ingredientsModule.appendIngredientsFunction(
		*map(partial(astModuleToIngredientsFunction, astModuleStructures), ('makeTriangle', 'makeLookupDiagonal'))
		, *map(partial(astModuleToIngredientsFunction, astModuleMetadata)
			, ('_makeCoordinatesRow', 'getMetadataTriangle', 'getTriangle', 'getTriangleDiagonal', 'getTriangleCells'))
	)
	ingredientsModule.removeImportFromModule('mapFolding.dataStructures')
	ingredientsModule.removeImportFromModule('mapFolding.oeis._dataBaskets')
	ingredientsModule.imports.addImportFrom_asStr(identifiers['logicalPath']['export'], 'BFile')
	ingredientsModule.imports.addImportFrom_asStr('typing', 'TypedDict')
	ingredientsModule.imports.typeChecking.addImportFrom_asStr('collections.abc', 'Sequence')

	boxOfFields: list[ast.AnnAssign] = []
	NodeTourist(Be.AnnAssign.targetIs(Be.Name.idIs({'offset', 'valuesKnown'}.__contains__)), boxOfFields.append).visit(
		raiseIfNone(extractClassDef(astModuleBaskets, 'MetadataOEISid')))
	NodeTourist(Be.AnnAssign, boxOfFields.append).visit(raiseIfNone(extractClassDef(astModuleBaskets, 'MetadataOEISidTriangle')))
	ingredientsModule.appendPrologue(statement=Make.ClassDef('MetadataOEISidTriangle', [Make.Name('TypedDict')], body=[
		Make.Expr(Make.Constant("""Describe the row layout and indexed terms of a b-file.

	(AI generated docstring)
	"""))
		, *boxOfFields
	]))

	boxOfLayouts: list[ast.AnnAssign] = []
	NodeTourist(Be.AnnAssign.targetIs(IfThis.isNameIdentifier('dictionaryTriangle')), boxOfLayouts.append).visit(astModuleMetadata)
	ingredientsModule.appendEpilogue(statement=boxOfLayouts)
	NodeChanger(IfThis.isCallIdentifier('_makeMetadataOEISidTriangle'), _makeLayout).visit(ingredientsModule.epilogue)
	NodeChanger(IfThis.isCallIdentifier('compose_left'), Then.replaceWith(Make.Name('_halfRoundedUp'))).visit(ingredientsModule.epilogue)
	ingredientsModule.appendPrologue(statement=Make.FunctionDef('_halfRoundedUp'
		, Make.arguments(list_arg=[Make.arg('nRow', Make.Name('int'))])
		, [Make.Return(Make.FloorDiv.join([Make.Add.join([Make.Name('nRow'), Make.Constant(1)]), Make.Constant(2)]))]
		, returns=Make.Name('int')))

	astModule: ast.Module = Make.Module(ingredientsModule.body)
	_documentTriangles(astModule)
	_substituteTypes(astModule)
	NodeChanger(IfThis.isCallIdentifier('split_into'), _splitRows).visit(astModule)
	NodeChanger(Be.FunctionDef.nameIs({'makeTriangle', 'getTriangle'}.__contains__)
		, NodeChanger(Be.Return, _annotateTakewhile).visit).visit(astModule)
	inlineFunctionDef('getTriangleDiagonal', Make.Module([
		raiseIfNone(extractFunctionDef(astModule, 'getTriangleDiagonal'))
		, raiseIfNone(extractFunctionDef(astModule, 'getMetadataTriangle'))
	]))
	NodeChanger(IfThis.isFunctionDefIdentifier('getMetadataTriangle'), Grab.decorator_listAttribute(Then.replaceWith([]))).visit(astModule)
	NodeChanger(IfThis.isFunctionDefIdentifier('getMetadataTriangle'), NodeChanger(Be.Return, _loadBFileTerms).visit).visit(astModule)
	boxOfCalls: list[ast.Call] = []
	NodeTourist(IfThis.isCallIdentifier('ILiterallyPromiseLiteralLiterallyMeansLiteral'), boxOfCalls.append).visit(
		raiseIfNone(extractFunctionDef(parseLogicalPath2astModule('mapFolding.oeis._beDRY'), 'formatOEISid')))
	astCall, = boxOfCalls
	NodeChanger(IfThis.isCallIdentifier('formatOEISid'), Then.replaceWith(astCall.args[1])).visit(astModule)
	NodeChanger(IfThis.isFunctionDefIdentifier('getTriangleCells')
		, NodeChanger(IfThis.isCallIdentifier('max'), Grab.keywordsAttribute(Then.replaceWith([
			Make.keyword('default', Make.Sub.join([Make.Subscript(Make.Name('metadata'), Make.Constant('offset')), Make.Constant(1)]))
		]))).visit).visit(astModule)
	return toDisk(ingredientsModule, identifiers, override, override.get('名Module') or identifiers['module']['triangles'])

def exportTestsTriangles(identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	identifiers = identifiers or defaultOEIS
	logicalPathTriangles: identifierDotAttribute = f"{identifiers['logicalPath']['export']}.{identifiers['module']['triangles']}"
	astModuleSource: ast.Module = Make.Module([
		*parseLogicalPath2astModule('mapFolding.tests.conftest').body
		, *parseLogicalPath2astModule('mapFolding.tests.test_dataStructures').body
		, *parseLogicalPath2astModule('mapFolding.tests.test_oeis').body
	])
	NodeChanger(Be.ImportFrom.moduleIs({'mapFolding.dataStructures', 'mapFolding.oeis'}.__contains__)
		, Grab.moduleAttribute(Then.replaceWith(logicalPathTriangles))).visit(astModuleSource)
	NodeChanger(Be.ImportFrom.moduleIs(methodcaller('startswith', settingsPackage.identifierPackage)), Then.removeIt).visit(astModuleSource)

	lookupSamples: dict[str, ast.expr | None] = {}
	NodeTourist(Be.AnnAssign.targetIs(Be.Name), Then.updateKeyValueIn(attrgetter('target.id'), DOT.value, lookupSamples)).visit(
		parseLogicalPath2astModule('mapFolding.tests.dataSamples.triangles'))
	NodeChanger(Be.Name.idIs(lookupSamples.__contains__), compose_left(DOT.id, lookupSamples.__getitem__)).visit(astModuleSource)
	NodeChanger(Be.Expr.valueIs(IfThis.isCallIdentifier('assertEqualTo')), compose_left(DOT.value, _makeAssertEqual)).visit(astModuleSource)
	_substituteTypes(astModuleSource)

	ingredientsFixture: IngredientsFunction = astModuleToIngredientsFunction(astModuleSource, 'valuesKnown')
	requestParam: ast.Attribute = Make.Attribute(Make.Name('request'), 'param')
	NodeChanger(Be.arguments, Grab.argsAttribute([Make.arg('monkeypatch', Make.Attribute(Make.Name('pytest'), 'MonkeyPatch'))].__add__)
		).visit(ingredientsFixture.astFunctionDef)
	NodeChanger(Be.FunctionDef, Grab.andDoAllOf([
		Grab.returnsAttribute(attrgetter('slice'))
		, Grab.bodyAttribute(Then.replaceWith([
			Make.Expr(Make.Constant("""Serve `request.param` as the b-file of `oeisID` with no cached terms.

	(AI generated docstring)
	"""))
			, Make.Expr(Make.Call(Make.Attribute(Make.Name('monkeypatch'), 'setitem'), [
				Make.Subscript(Make.Name('dictionaryTriangle'), Make.Name('oeisID')), Make.Constant('valuesKnown'), Make.Dict()]))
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
	ingredientsFixture.imports.addImportFrom_asStr(logicalPathTriangles, 'dictionaryTriangle')
	ingredientsFixture.imports.addImportFrom_asStr('itertools', 'starmap')
	ingredientsFixture.imports.addImportFrom_asStr('unittest.mock', 'Mock')

	ingredientsModule = IngredientsModule(ingredientsFixture, docstring="""Test triangle helpers and lookups with offline b-files.

(AI generated docstring)
""")
	ingredientsModule.appendIngredientsFunction(*map(partial(astModuleToIngredientsFunction, astModuleSource), (
		'test_makeTriangle', 'test_makeLookupDiagonal', 'test_getTriangle', 'test_getTriangleDiagonal', 'test_getTriangleCells'
		, 'test_getTriangleUnknown')))
	ingredientsModule.imports.typeChecking.addImportFrom_asStr('collections.abc', 'Mapping')
	ingredientsModule.imports.typeChecking.addImportFrom_asStr('collections.abc', 'Sequence')
	return toDisk(ingredientsModule, identifiers, override, override.get('名Module') or identifiers['module']['exportTests'])

#================== Steps 2 and 3===================================================

lookupNames: dict[str, str] = {'次diagonal': 'diagonal_index', 'hasCell吗': 'has_cell', 'MetadataOEISidTriangle': 'TriangleMetadata'}

def _rename吗(token: TokenInfo) -> bool:
	return token.type == NAME and (token.string in lookupNames or (not token.string[0].isupper() and not token.string.islower()))

def _renameIdentifier(source: str, identifier: str) -> str:
	#ruff: ignore[import-outside-top-level] #=SIN= Import inside a function: `pydantic` is optional, but a required distribution can supply it, so without the `export` extra the module consistently lacks `rope`.
	from pydantic.alias_generators import to_snake

	return rename_in_module(Finder(get_no_project(), identifier, docs=True), lookupNames.get(identifier, to_snake(identifier))
		, pymodule=get_string_module(get_no_project(), source)) or source

def renameTriangles(pathFilename: PurePath) -> None:
	source: str = get_no_project().get_file(pathFilename.as_posix()).read()
	boxOfNames: dict[str, None] = dict.fromkeys(map(attrgetter('string'), filter(_rename吗, generate_tokens(StringIO(source).readline))))
	writeStringToHere(reduce(_renameIdentifier, boxOfNames, source), pathFilename)

def formatTriangles(pathFilename: PurePath, pathFilenameRuff: PurePath) -> None:
	ruff: str = find_ruff_bin()
	subprocess.run([ruff, 'check', '--fix-only', '--config', pathFilenameRuff, pathFilename], check=True)
	subprocess.run([ruff, 'format', '--config', pathFilenameRuff, pathFilename], check=True)
	subprocess.run([ruff, 'check', '--no-fix', '--config', pathFilenameRuff, pathFilename], check=True)

if __name__ == '__main__':
	pathRepository = Path('/clones/oeis-tools')
	pathFilenameRuff: Path = pathRepository / 'pyproject.toml'
	pathFilenameTriangles: PurePath = exportTriangles(pathFilename=pathRepository / 'src' / 'oeis_tools' / 'triangles.py')
	renameTriangles(pathFilenameTriangles)
	formatTriangles(pathFilenameTriangles, pathFilenameRuff)
	pathFilenameTests: PurePath = exportTestsTriangles(pathFilename=pathRepository / 'tests' / 'test_triangles.py')
	renameTriangles(pathFilenameTests)
	formatTriangles(pathFilenameTests, pathFilenameRuff)
