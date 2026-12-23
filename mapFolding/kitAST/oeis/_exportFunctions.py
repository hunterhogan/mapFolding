"""Transform functions and tests of mapFolding into modules of `oeis_tools`.

(AI generated docstring)

`_exportData` has the settings and the documentation. Each public `make...` function is one export, and it writes one module and its
tests in the fork at `defaultExport['filesystem']['pathRoot']`. If the fork already has the file, the export changes the file as it is
now, and every statement that the export does not change keeps its text. So, restore the files before you repeat an export.

`makeOeisdata` needs the module that `makeTerms` writes. The other exports are independent.

Contents
--------
Exports
	makeOeisdata
		Export the functions that read a copy of the oeisdata repository.
	makeTerms
		Export the local store of terms.
	makeTriangles
		Export the triangle functions, and let the caller supply terms to the existing functions.
Transformations
	addParameterTerms
		Let the caller supply terms to the triangle functions of the receiving package.
	conformModule
		Replace the calls, types, and identifiers that the receiving package lacks.
	conformTests
		Replace the assertions, samples, and fixtures that the receiving package lacks.
	makeLookupSnakeCase
		Map each identifier to its snake case.
	makeLookupTypes
		Map each type to its replacement.
	removeImportsUnused
		Remove imported names that the module does not use.
	renameIdentifiers
		Rename each identifier, and each mention of it.
	spliceSource
		Unparse a module with the original text of each statement that did not change.
	substituteNames
		Replace names with expressions.
Text
	formatModule
		Format a module with the settings of the receiving package.
	make1docstring
		Make the text of a docstring.
"""
from __future__ import annotations

from astToolkit import Be, DOT, Grab, Make, NodeChanger, NodeTourist, Then
from astToolkit.filesystem import parseLogicalPath2astModule
from functools import partial, reduce
from humpy_cytoolz import compose_left
from inspect import cleandoc
from itertools import chain, filterfalse, pairwise, repeat, starmap
from mapFolding.kitAST import astModuleToIngredientsFunction, IfThis, IngredientsModule, resolvePathFilenameModule
from mapFolding.kitAST.oeis._exportData import (
	boxOfExports, defaultExport, documentTermsSupplied, exportOeisdata, exportTerms, exportTriangles, headerHARDCODED, lookupDocstrings,
	lookupIdentifiersExport, lookupTypesExport)
from mapFolding.kitAST.paths import getLogicalPath
from mapFolding.kitFilesystem import readText, writeText
from mapFolding.theSSOT import settingsPackage
from more_itertools import consume
from operator import attrgetter, itemgetter, methodcaller, not_
from pathlib import Path
from pydantic.alias_generators import to_snake
from ruff import find_ruff_bin
from typing import TYPE_CHECKING
import ast
import re as regex
#ruff: ignore[suspicious-subprocess-import] #=SIN= `subprocess`: Ruff exposes its formatter and lint fixes through the command line.
import subprocess
import textwrap

if TYPE_CHECKING:
	from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.kitAST import IngredientsFunction
	from mapFolding.kitAST.oeis._exportData import aDocument, Docstring, ExportModule
	from mapFolding.theTypes import Default, DefaultOverride
	from typing import Unpack

#================== Text ==============================================================

widthDocstring: int = 72
"""Columns of a line in a docstring of the receiving package, with its indentation."""
indentation: str = ' ' * 4

def _wrapParagraph(paragraph: str, width: int) -> str:
	return textwrap.fill(paragraph, width, break_long_words=False, break_on_hyphens=False)

def _makeEntry(identifier: str, document: aDocument, width: int) -> str:
	return '\n'.join((' : '.join(filter(None, (identifier, document.subtitle)))
		, textwrap.indent(_wrapParagraph(document.description, width - len(indentation)), indentation)))

def _makeSection(heading: str, lookupDocuments: Mapping[str, aDocument], width: int) -> str:
	return '\n'.join((heading, '-' * len(heading), *map(_makeEntry, lookupDocuments.keys(), lookupDocuments.values(), repeat(width))))

def make1docstring(data: Docstring, width: int) -> str:
	"""Make the text of a docstring from `data`, in the order that numpydoc prescribes.

	Parameters
	----------
	data : Docstring
		The parts of the docstring.
	width : int
		Columns that are left for a line after the indentation of the docstring.

	Returns
	-------
	docstring : str
		The parts, separated by blank lines. A docstring that is only a summary stays on one line.
	"""
	boxOfParts: list[str] = [data.summary.description]
	if data.introduction:
		boxOfParts.extend(map(_wrapParagraph, data.introduction.description.splitlines(), repeat(width)))
	boxOfSections: dict[str, Mapping[str, aDocument]] = {'Parameters': data.Parameters, 'Returns': data.Returns, 'Raises': data.Raises}
	boxOfParts.extend(map(_makeSection, filter(boxOfSections.get, boxOfSections), filter(None, boxOfSections.values()), repeat(width)))
	return '\n\n'.join(boxOfParts) + '\n' * (1 < len(boxOfParts))

def _indentDocstring(docstring: str) -> str:
	docstring = cleandoc(docstring.rstrip())
	return textwrap.indent(docstring, indentation).lstrip() + f'\n{indentation}' * ('\n' in docstring)

def formatModule(pathFilename: Path) -> None:
	"""Format `pathFilename` with the Ruff settings of the package that contains it, then check it."""
	ruff: str = find_ruff_bin()
	subprocess.run([ruff, 'check', '--fix-only', pathFilename], check=True)
	subprocess.run([ruff, 'format', pathFilename], check=True)
	subprocess.run([ruff, 'check', '--no-fix', pathFilename], check=True)

#================== Splice ============================================================

def _isBody(field: object) -> bool:
	return isinstance(field, list) and any(map(Be.stmt, field))

def _getLineFirst(ast_stmt: ast.stmt) -> int:
	return min(map(attrgetter('lineno'), (ast_stmt, *getattr(ast_stmt, 'decorator_list', ()))))

def _makeKey(astAST: ast.AST) -> tuple[int, int | None, str]:
	return getattr(astAST, 'lineno', 0), getattr(astAST, 'end_lineno', 0), ast.dump(astAST)

def _makeTexts(body: Sequence[ast.stmt], lines: Sequence[str]) -> Iterator[tuple[int, str]]:
	lineFirst: int = min(body[0].col_offset, 1) * (_getLineFirst(body[0]) - 1)
	return zip(map(attrgetter('col_offset'), body), map('\n'.join, map(lines.__getitem__, starmap(slice
		, pairwise((lineFirst, *map(attrgetter('end_lineno'), body)))))), strict=True)

def _indentText(lookupTexts: Mapping[str, tuple[int, str]], match: regex.Match[str]) -> str:
	column, text = lookupTexts[match['placeholder']]
	if column != len(match['indentation']):
		text = textwrap.indent(textwrap.dedent(text), match['indentation'])
	return text

def spliceSource(astModule: ast.Module, source: str) -> str:
	"""Unparse `astModule`, but keep the original text of each statement that did not change.

	`ast.unparse` discards comments, blank lines, and the way that strings are split, so a transformation of someone else's module would
	change much more than its subject. The text that this function keeps for a statement begins after the statement above it, so it
	includes the comments between them. A comment above a statement that changed, or above the first statement in its body, is lost.

	Parameters
	----------
	astModule : ast.Module
		Transformation of the tree that `ast.parse` makes from `source`. Each statement from `source` has its original location.
	source : str
		Text of the module before the transformation, with each statement on its own lines.

	Returns
	-------
	contents : str
		Text of the transformed module.
	"""
	boxOfBodies: list[list[ast.stmt]] = [*filter(_isBody, map(itemgetter(1), chain.from_iterable(map(ast.iter_fields, ast.walk(ast.parse(source))))))]
	boxOfPlaceholders: list[str] = [*map('spliced{}'.format, range(sum(map(len, boxOfBodies))))]
	lookupTexts: dict[str, tuple[int, str]] = dict(zip(boxOfPlaceholders
		, chain.from_iterable(map(_makeTexts, boxOfBodies, repeat(source.splitlines()))), strict=True))
	lookupPlaceholders: dict[tuple[int, int | None, str], ast.Expr] = dict(zip(map(_makeKey, chain.from_iterable(boxOfBodies))
		, map(Make.Expr, map(Make.Name, boxOfPlaceholders)), strict=True))
	NodeChanger(IfThis.isAllOf(Be.stmt, compose_left(_makeKey, lookupPlaceholders.__contains__))
		, compose_left(_makeKey, lookupPlaceholders.__getitem__)).visit(astModule)
	return regex.sub(r'^(?P<indentation> *)(?P<placeholder>spliced\d+)$', partial(_indentText, lookupTexts), ast.unparse(ast.fix_missing_locations(astModule))
		, flags=regex.MULTILINE) + '\n'

#================== Transformations ===================================================

def makeLookupSnakeCase(astAST: ast.AST, lookupIdentifiers: Mapping[str, str]) -> dict[str, str]:
	"""Map each identifier in `astAST` that is not in snake case to its snake case, and each key of `lookupIdentifiers` to its value.

	An identifier that contains a key of `lookupIdentifiers` has the value in the same place. An identifier that begins with an
	uppercase letter, such as a class, keeps its spelling unless `lookupIdentifiers` names it.
	"""
	boxOfIdentifiers: list[str] = []
	NodeTourist(Be.Name, compose_left(DOT.id, boxOfIdentifiers.append)).visit(astAST)
	NodeTourist(Be.arg, compose_left(DOT.arg, boxOfIdentifiers.append)).visit(astAST)
	NodeTourist(Be.FunctionDef, compose_left(DOT.name, boxOfIdentifiers.append)).visit(astAST)
	NodeTourist(Be.keyword.argIs(bool), compose_left(attrgetter('arg'), boxOfIdentifiers.append)).visit(astAST)
	NodeTourist(Be.alias, compose_left(DOT.name, boxOfIdentifiers.append)).visit(astAST)
	boxOfCamelCase: tuple[str, ...] = tuple(filterfalse(str.islower, filterfalse(compose_left(itemgetter(0), str.isupper), dict.fromkeys(boxOfIdentifiers))))
	return dict(zip(boxOfCamelCase, map(to_snake, map(partial(reduce, _replaceIdentifier, lookupIdentifiers.items()), boxOfCamelCase)), strict=True)
		) | dict(lookupIdentifiers)

def _replaceIdentifier(identifier: str, replacement: tuple[str, str]) -> str:
	return identifier.replace(*replacement)

def makeLookupTypes(astModuleTypes: ast.Module, lookupTypes: Mapping[str, str]) -> dict[str, ast.expr]:
	"""Map each type in `lookupTypes` to the name of its replacement, and each type alias in `astModuleTypes` to its value."""
	lookupReplacements: dict[str, ast.expr] = dict(zip(lookupTypes, map(Make.Name, lookupTypes.values()), strict=True))
	NodeTourist(Be.TypeAlias, Then.updateKeyValueIn(attrgetter('name.id'), DOT.value, lookupReplacements)).visit(astModuleTypes)
	return lookupReplacements

def renameIdentifiers(astAST: ast.AST, lookupIdentifiers: Mapping[str, str]) -> None:
	"""Rename each identifier in `lookupIdentifiers` in `astAST`, and in each string constant that mentions it.

	An import that has one of the identifiers as its alias loses the alias.
	"""
	NodeChanger(Be.alias.asnameIs(lookupIdentifiers.__contains__), Grab.asnameAttribute(Then.replaceWith(None))).visit(astAST)
	#=SIN= sorted: a longer identifier is renamed first, so that a mention of `getTriangleCells` does not become `get_triangleCells`.
	for identifier in sorted(lookupIdentifiers, key=len, reverse=True):
		findThis = IfThis.isIdentifier(identifier)
		doThat = Then.replaceWith(lookupIdentifiers[identifier])
		NodeChanger(Be.Name.idIs(findThis), Grab.idAttribute(doThat)).visit(astAST)
		NodeChanger(Be.arg.argIs(findThis), Grab.argAttribute(doThat)).visit(astAST)
		NodeChanger(Be.FunctionDef.nameIs(findThis), Grab.nameAttribute(doThat)).visit(astAST)
		NodeChanger(Be.keyword.argIs(findThis), Grab.argAttribute(doThat)).visit(astAST)
		NodeChanger(Be.alias.nameIs(findThis), Grab.nameAttribute(doThat)).visit(astAST)
		NodeChanger(Be.Constant.valueIs(IfThis.isStrContaining(identifier))
			, Grab.valueAttribute(methodcaller('replace', identifier, lookupIdentifiers[identifier]))).visit(astAST)

def removeImportsUnused(astModule: ast.Module) -> None:
	"""Remove each imported name that `astModule` does not use, and each import statement or `if` block that has nothing left.

	Ruff removes unused imports too, but it leaves `pass` in an empty block, and the parentheses around a name that was in a long list.
	No import in `astModule` can have an alias.
	"""
	boxOfNames: set[str] = set()
	NodeTourist(Be.Name, compose_left(DOT.id, boxOfNames.add)).visit(astModule)
	NodeChanger(Be.alias.nameIs(compose_left(boxOfNames.__contains__, not_)), Then.removeIt).visit(astModule)
	NodeChanger(IfThis.isAnyOf(Be.Import.namesIs(not_), Be.ImportFrom.namesIs(not_)), Then.removeIt).visit(astModule)
	NodeChanger(Be.If.bodyIs(not_), Then.removeIt).visit(astModule)

def substituteNames(astAST: ast.AST, lookupReplacements: Mapping[str, ast.expr | None]) -> None:
	"""Replace each name in `astAST` that `lookupReplacements` maps with its replacement."""
	NodeChanger(Be.Name.idIs(lookupReplacements.__contains__), compose_left(DOT.id, lookupReplacements.__getitem__)).visit(astAST)

def _makeAssertEqual(astCall: ast.Call) -> ast.Assert:
	return Make.Assert(Make.Compare(astCall.args[0], [Make.Eq()], [astCall.args[1]]))

def _makeCallItems(astCall: ast.Call) -> ast.Call:
	return Make.Call(Make.Attribute(astCall.args[0], 'items'))

def _makeCallRead(astCall: ast.Call) -> ast.Call:
	return Make.Call(Make.Attribute(astCall.args[0], 'read_text'), list_keyword=[Make.keyword('encoding', Make.Constant('utf-8'))])

def _makePathJoined(astCall: ast.Call) -> ast.expr:
	return Make.Div.join([astCall.args[0], Make.Add.join([*astCall.args[1:], *map(DOT.value, astCall.keywords)])])

def _makeStatementsWrite(astCall: ast.Call) -> list[ast.stmt]:
	contents, pathFilename = astCall.args
	return [
		Make.Expr(Make.Call(Make.Attribute(Make.Attribute(pathFilename, 'parent'), 'mkdir')
			, list_keyword=[Make.keyword('parents', Make.Constant(value=True)), Make.keyword('exist_ok', Make.Constant(value=True))]))
		, Make.Expr(Make.Call(Make.Attribute(pathFilename, 'write_text'), [contents]
			, [Make.keyword('encoding', Make.Constant('utf-8')), Make.keyword('newline', Make.Constant('\n'))]))
	]

def _indentConstant(astConstant: ast.Constant) -> ast.Constant:
	return Make.Constant(_indentDocstring(str(astConstant.value)))

def _setDocstring(astFunctionDef: ast.FunctionDef) -> ast.FunctionDef:
	NodeChanger(Be.Expr.valueIs(Be.Constant), Then.removeIt).visit(astFunctionDef)
	NodeChanger(Be.FunctionDef, Grab.bodyAttribute([Make.Expr(Make.Constant(_indentDocstring(
		make1docstring(lookupDocstrings[astFunctionDef.name], widthDocstring - len(indentation)))))].__add__)).visit(astFunctionDef)
	return astFunctionDef

def conformModule(astModule: ast.Module, identifiers: Default) -> None:
	"""Replace the calls, types, and identifiers of mapFolding that the receiving package lacks, and document the functions.

	Python 3.10 is the oldest version that the receiving package supports, so functions lose their type parameters, and `map` its `strict`.
	"""
	名Package: identifierDotAttribute = identifiers['logicalPath']['export']
	NodeChanger(Be.ImportFrom.moduleIs({'__future__', 'Z0Z_tools'}.__contains__), Then.removeIt).visit(astModule)
	NodeChanger(Be.ImportFrom.moduleIs(methodcaller('startswith', settingsPackage.identifierPackage)), Then.removeIt).visit(astModule)
	NodeChanger(Be.ImportFrom.moduleIs(IfThis.isIdentifier(名Package))
		, Grab.moduleAttribute(Then.replaceWith(getLogicalPath(名Package, identifiers['logicalPath']['exportUtils'])))).visit(astModule)

	NodeChanger(Be.FunctionDef, Grab.type_paramsAttribute(Then.replaceWith([]))).visit(astModule)
	NodeChanger(IfThis.isCallIdentifier('map'), Grab.keywordsAttribute(Then.replaceWith([]))).visit(astModule)
	NodeChanger(IfThis.isCallIdentifier(identifiers['function']['DOTitems']), _makeCallItems).visit(astModule)
	NodeChanger(IfThis.isCallIdentifier(identifiers['function']['makePathFilename']), _makePathJoined).visit(astModule)
	NodeChanger(IfThis.isAllOf(IfThis.isCallIdentifier(identifiers['function']['readText']), Be.Call.keywordsIs(not_)), _makeCallRead).visit(astModule)
	NodeChanger(Be.Expr.valueIs(IfThis.isCallIdentifier(identifiers['function']['writeText'])), compose_left(DOT.value, _makeStatementsWrite)).visit(astModule)
	substituteNames(astModule, makeLookupTypes(parseLogicalPath2astModule(
		getLogicalPath(settingsPackage.identifierPackage, identifiers['logicalPath']['sourceTypes'])), lookupTypesExport))

	renameIdentifiers(astModule, makeLookupSnakeCase(astModule, lookupIdentifiersExport))
	NodeChanger(Be.FunctionDef.nameIs(lookupDocstrings.__contains__), _setDocstring).visit(astModule)
	removeImportsUnused(astModule)

def conformTests(astModule: ast.Module, identifiers: Default) -> None:
	"""Replace the assertions, samples, and fixtures of mapFolding that the receiving package lacks, then call `conformModule`.

	A test that puts known values in the metadata of mapFolding supplies them to the function as its `terms` instead.
	"""
	lookupSamples: dict[str, ast.expr | None] = {}
	NodeTourist(Be.AnnAssign.targetIs(Be.Name), Then.updateKeyValueIn(attrgetter('target.id'), DOT.value, lookupSamples)).visit(
		parseLogicalPath2astModule(getLogicalPath(settingsPackage.identifierPackage, identifiers['logicalPath']['sourceSamplesTriangles'])))
	substituteNames(astModule, lookupSamples)
	NodeChanger(Be.Expr.valueIs(IfThis.isCallIdentifier(identifiers['function']['assertEqualTo'])), compose_left(DOT.value, _makeAssertEqual)).visit(astModule)
	NodeChanger(IfThis.isCallIdentifier(identifiers['function']['formatOEISid']), compose_left(DOT.args, itemgetter(0))).visit(astModule)
	NodeChanger(Be.Call.argsIs(compose_left(partial(map, Be.Constant.valueIs(IfThis.isStrContaining(identifiers['variable']['valuesKnown']))), any))
		, NodeChanger(Be.keyword.argIs(IfThis.isIdentifier('indirect')), Then.removeIt).visit).visit(astModule)
	NodeChanger(Be.Constant.valueIs(IfThis.isStrContaining(identifiers['variable']['markerAI']))
		, Grab.valueAttribute(methodcaller('replace', identifiers['variable']['markerAI'], ''))).visit(astModule)
	NodeChanger(Be.Expr.valueIs(Be.Constant), NodeChanger(Be.Constant, _indentConstant).visit).visit(astModule)

	conformModule(astModule, identifiers)
	名Terms: str = identifiers['variable']['terms']
	NodeChanger(Be.Call.funcIs(Be.Name.idIs(_getLookupsTriangle(identifiers).__contains__))
		, Grab.keywordsAttribute([Make.keyword(名Terms, Make.Name(名Terms))].__add__)).visit(astModule)

def _getLookupsTriangle(identifiers: Default) -> set[str]:
	return {*map(identifiers['function'].__getitem__, ('getTriangle', 'getTriangleCells', 'getTriangleDiagonal'))}

def addParameterTerms(astModule: ast.Module, identifiers: Default) -> None:
	"""Let the caller supply terms to the triangle functions of the receiving package, so that they can use terms from any source.

	Each function passes its new last parameter, `terms`, to the function that resolves the layout and the terms. That function
	downloads the terms, and compares their first index with the offset of the layout, only if the caller supplies none: supplied terms
	can lack the first term of the sequence. It checks the ID in both cases.
	"""
	名GetTriangle: str = identifiers['function']['getTriangle']
	名OEISid: str = identifiers['variable']['oeisID']
	名Resolve: str = identifiers['function']['resolve']
	名Terms: str = identifiers['variable']['terms']
	boxOf名Lookup: set[str] = _getLookupsTriangle(identifiers)
	findThisResolve = Be.FunctionDef.nameIs(IfThis.isIdentifier(名Resolve))
	findThisDownload = Be.Assign.valueIs(IfThis.isCallIdentifier(identifiers['function']['getTerms']))
	findThisOffset = Be.If.bodyIs(Be.at(0, Be.Raise))

	ast_arg: ast.arg = Make.arg(名Terms, Make.BitOr.join([
		Make.Subscript(Make.Name('Mapping'), Make.Tuple([Make.Name('int'), Make.Name('int')])), Make.Constant(None)]))
	NodeChanger(Be.FunctionDef.nameIs({名Resolve, *boxOf名Lookup}.__contains__)
		, NodeChanger(Be.arguments, Grab.argsAttribute(Grab.index(-1, Then.insertThisBelow([ast_arg])))).visit).visit(astModule)
	NodeChanger(Be.FunctionDef.nameIs(boxOf名Lookup.__contains__)
		, NodeChanger(Be.arguments, Grab.defaultsAttribute(Grab.index(-1, Then.insertThisBelow([Make.Constant(None)])))).visit).visit(astModule)
	NodeChanger(Be.Call.funcIs(Be.Name.idIs({名GetTriangle, 名Resolve}.__contains__))
		, Grab.argsAttribute(Grab.index(-1, Then.insertThisBelow([Make.Name(名Terms)])))).visit(astModule)

	entry: str = textwrap.indent(_makeEntry(名Terms, documentTermsSupplied, widthDocstring - len(indentation)), indentation)
	sectionReturns: str = f'\n\n{indentation}Returns\n'
	NodeChanger(Be.FunctionDef.nameIs(boxOf名Lookup.__contains__)
		, NodeChanger(Be.Constant.valueIs(IfThis.isStrContaining(sectionReturns))
			, Grab.valueAttribute(methodcaller('replace', sectionReturns, f'\n{entry}{sectionReturns}'))).visit).visit(astModule)

	boxOfDownload: list[ast.stmt] = []
	NodeTourist(findThisResolve, NodeTourist(IfThis.isAnyOf(findThisDownload, findThisOffset), Then.appendTo(boxOfDownload)).visit).visit(astModule)
	NodeChanger(findThisResolve, NodeChanger(findThisOffset, Then.removeIt).visit).visit(astModule)
	NodeChanger(findThisResolve, NodeChanger(findThisDownload, Then.replaceWith(
		Make.If(Make.Compare(Make.Name(名Terms), [Make.Is()], [Make.Constant(None)]), boxOfDownload))).visit).visit(astModule)
	NodeChanger(findThisResolve, Grab.bodyAttribute(Grab.index(0, Then.insertThisBelow([
		Make.Assign([Make.Name(名OEISid, Make.Store())], Make.Call(Make.Name(identifiers['function']['normalizeID']), [Make.Name(名OEISid)]))
	])))).visit(astModule)

#================== Exports ===========================================================

def _streamImports(identifiers: Default, export: ExportModule) -> Iterator[tuple[identifierDotAttribute, str]]:
	return zip(repeat(getLogicalPath(identifiers['logicalPath']['export'], export.名Module)), chain.from_iterable(export.lookupCallables.values()))

def _extractFunctions(logicalPath: identifierDotAttribute, boxOf名Callable: Iterable[str]) -> Iterator[IngredientsFunction]:
	return map(astModuleToIngredientsFunction, repeat(parseLogicalPath2astModule(logicalPath)), boxOf名Callable)

def _makeStatements(lookupSources: Mapping[identifierDotAttribute, tuple[str, ...]], boxOfImports: Iterable[ExportModule], identifiers: Default) -> ast.Module:
	ingredientsModule = IngredientsModule()
	ingredientsModule.appendIngredientsFunction(*chain.from_iterable(starmap(_extractFunctions, lookupSources.items())))
	consume(starmap(ingredientsModule.imports.addImportFrom_asStr, chain.from_iterable(map(partial(_streamImports, identifiers), boxOfImports))))
	return Make.Module(ingredientsModule.body)

def _insertStatements(astModule: ast.Module, body: Sequence[ast.stmt], 名Above: str) -> None:
	findThisTypeChecking = Be.If.testIs(IfThis.isNameIdentifier('TYPE_CHECKING'))
	boxOfTypeChecking: list[ast.stmt] = [*chain.from_iterable(map(DOT.body, filter(findThisTypeChecking, body)))]
	NodeChanger(findThisTypeChecking, Grab.bodyAttribute(boxOfTypeChecking.__add__)).visit(astModule)
	NodeChanger(Be.ImportFrom.moduleIs(IfThis.isIdentifier('__future__'))
		, Then.insertThisBelow([*filter(IfThis.isAnyOf(Be.Import, Be.ImportFrom), body)])).visit(astModule)
	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(名Above)), Then.insertThisBelow([*filter(Be.FunctionDef, body)])).visit(astModule)

def _makeModuleNew(body: Sequence[ast.stmt], document: Docstring) -> str:
	return headerHARDCODED + ast.unparse(ast.fix_missing_locations(Make.Module([
		Make.Expr(Make.Constant(make1docstring(document, widthDocstring)))
		, Make.ImportFrom('__future__', [Make.alias('annotations')])
		, *body]))) + '\n'

def _exportModule(export: ExportModule, identifiers: Default, override: DefaultOverride, *transformations: Callable[[ast.Module, Default], None]) -> Path:
	pathFilename = Path(resolvePathFilenameModule(identifiers, override, export.名Module))
	prefixPackage: str = identifiers['logicalPath']['export'] + '.'
	astModuleExport: ast.Module = _makeStatements(export.lookupCallables, filter(export.__ne__, boxOfExports), identifiers)
	conformModule(astModuleExport, identifiers)
	NodeChanger(Be.ImportFrom.moduleIs(methodcaller('startswith', prefixPackage)), Grab.andDoAllOf([
		Grab.moduleAttribute(methodcaller('removeprefix', prefixPackage)), Grab.levelAttribute(Then.replaceWith(1))])).visit(astModuleExport)

	contents: str = readText(pathFilename, default='')
	if contents:
		astModule: ast.Module = ast.parse(contents)
		consume(map(methodcaller('__call__', astModule, identifiers), transformations))
		_insertStatements(astModule, astModuleExport.body, export.名CallableAbove)
		contents = spliceSource(astModule, contents)
	else:
		contents = _makeModuleNew(astModuleExport.body, export.documentModule)
	formatModule(writeText(contents, pathFilename))
	return pathFilename

def _exportTests(export: ExportModule, identifiers: Default, override: DefaultOverride) -> Path:
	pathFilename = Path(resolvePathFilenameModule(identifiers, {'logicalPathInfix': identifiers['logicalPath']['tests'], **override}, f'test_{export.名Module}'))
	astModuleExport: ast.Module = _makeStatements(export.lookupTests, boxOfExports, identifiers)
	conformTests(astModuleExport, identifiers)

	contents: str = readText(pathFilename, default='')
	if contents:
		astModule: ast.Module = ast.parse(contents)
		_insertStatements(astModule, astModuleExport.body, export.名TestAbove)
		contents = spliceSource(astModule, contents)
	else:
		contents = _makeModuleNew(astModuleExport.body, export.documentTests)
	formatModule(writeText(contents, pathFilename))
	return pathFilename

def makeOeisdata(identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> tuple[Path, Path]:
	"""Export the functions that read a copy of the oeisdata repository, and their tests, and return both locations."""
	identifiers = identifiers or defaultExport
	return _exportModule(exportOeisdata, identifiers, override), _exportTests(exportOeisdata, identifiers, override)

def makeTerms(identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> tuple[Path, Path]:
	"""Export the local store of terms and its tests, and return both locations."""
	identifiers = identifiers or defaultExport
	return _exportModule(exportTerms, identifiers, override), _exportTests(exportTerms, identifiers, override)

def makeTriangles(identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> tuple[Path, Path]:
	"""Export the triangle functions and their tests into the existing modules, and return both locations.

	`addParameterTerms` also lets the caller supply terms to the existing functions.
	"""
	identifiers = identifiers or defaultExport
	return _exportModule(exportTriangles, identifiers, override, addParameterTerms), _exportTests(exportTriangles, identifiers, override)

if __name__ == '__main__':
	makeTriangles()
	makeTerms()
	makeOeisdata()
