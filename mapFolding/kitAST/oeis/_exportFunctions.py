"""Export functions of mapFolding, and their tests, to `oeis_tools`.

(AI generated docstring)

The code, types, sample values, and docstrings come from the source modules. The names, paths, and format of the receiving package come
from `mapFolding.kitAST.oeis._exportSettings`. The transformations of syntax do not know the style of the receiving package: the functions
that change the text of the source code apply it.

Contents
--------
Syntax
	assertPlainly
		Replace each call to an assertion function with an `assert` statement.
	removeMapStrict
		Remove the parameter `strict` of `map`, which Python 3.14 added.
	substituteNames
		Replace names with expressions.
Text
	conformCase
		Change each camelCase word to snake case.
	wrapDocstrings
		Wrap the docstrings to the width of the receiving package.
Exports
	exportCallables
		Write a module of the receiving package from functions of `astModule`.
	makeModulesExport
		Write the exported module and the module of its tests.
"""
from __future__ import annotations

from astToolkit import Be, DOT, Grab, Make, NodeChanger, NodeTourist, Then
from astToolkit.filesystem import parseLogicalPath2astModule
from humpyToolz import compose_left, filterKey
from hunterMakesPy.kitFilesystem import writePython
from inspect import cleandoc
from itertools import chain, groupby, repeat
from mapFolding.kitAST import astModuleToIngredientsFunction, IfThis, IngredientsModule, resolvePathFilenameModule
from mapFolding.kitAST.oeis._exportSettings import (
	boxOfCallables, defaultExport, docstringModule, docstringTests, formatExport, headerExport, settingsExport)
from mapFolding.kitAST.paths import getLogicalPath
from more_itertools import consume
from operator import attrgetter, itemgetter, methodcaller
from pydantic.alias_generators import to_snake
from typing import TYPE_CHECKING
from Z0Z_tools.documentation import wrapDocstring
import ast
import re as regex

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator, Mapping
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from typing import Unpack

#================== Syntax ========================================================================

def _makeAssertEqual(astCall: ast.Call) -> ast.Assert:
	return Make.Assert(Make.Compare(astCall.args[0], [Make.Eq()], [astCall.args[1]]))

def assertPlainly(astModule: ast.Module, 名Callable: str) -> None:
	"""Replace each call to `名Callable`, which compares its first two arguments, with an `assert` statement."""
	NodeChanger(Be.Expr.valueIs(IfThis.isCallIdentifier(名Callable)), compose_left(DOT.value, _makeAssertEqual)).visit(astModule)

def removeMapStrict(astModule: ast.Module) -> None:
	"""Remove the parameter `strict` of `map`, which Python 3.14 added."""
	#=SIN= `NodeTourist` changes nodes: `NodeChanger` does not descend into a matched `map`, which can contain another `map`.
	NodeTourist(IfThis.isAllOf(IfThis.isCallIdentifier('map'), Be.Call.keywordsIs(bool)), Grab.keywordsAttribute(Then.replaceWith([]))).visit(astModule)

def substituteNames(astModule: ast.Module, lookupReplacements: Mapping[str, ast.expr]) -> None:
	"""Replace each name in `astModule` that `lookupReplacements` maps with its replacement."""
	NodeChanger(Be.Name.idIs(lookupReplacements.__contains__), compose_left(DOT.id, lookupReplacements.__getitem__)).visit(astModule)

#================== Text ==========================================================================

def conformCase(pythonSource: str) -> str:
	"""Change each camelCase word in `pythonSource` to snake case. A word that begins with an uppercase letter does not change."""
	return regex.sub(r'\b[a-z]\w*?[A-Z]\w*', compose_left(itemgetter(0), to_snake), pythonSource)

def _getIndentation(line: str) -> tuple[int, bool]:
	return len(line) - len(line.lstrip()), not line.strip(' -')

def _joinLines(indentationAndLines: tuple[tuple[int, bool], Iterator[str]]) -> str:
	(indentation, _isRule), lines = indentationAndLines
	return ' ' * indentation + ' '.join(map(str.strip, lines))

def _joinParagraphs(docstring: str) -> str:
	return '\n'.join(map(_joinLines, groupby(cleandoc(docstring).splitlines(), _getIndentation)))

def _wrapDocstring(astConstant: ast.Constant) -> ast.Constant:
	return wrapDocstring(astConstant, settingsExport)

def wrapDocstrings(pythonSource: str) -> str:
	"""Wrap each paragraph of the docstrings in `pythonSource` to the width of the receiving package."""
	#=SIN= `ast.parse`: `wrapDocstring` needs the column of each docstring, and only parsed source has columns.
	astModule: ast.Module = ast.parse(pythonSource)
	NodeChanger(Be.Expr.valueIs(Be.Constant), NodeChanger(Be.Constant, Grab.valueAttribute(compose_left(str, _joinParagraphs))).visit).visit(astModule)
	NodeChanger(Be.Expr.valueIs(Be.Constant), Grab.valueAttribute(_wrapDocstring)).visit(astModule)
	return ast.unparse(astModule)

#================== Exports =======================================================================

def exportCallables(astModule: ast.Module, boxOfCallables: Iterable[str], docstring: str, identifiers: Default | None = None
		, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write a module of the receiving package from the functions of `astModule` that `boxOfCallables` names.

	(AI generated docstring)

	The receiving package cannot import mapFolding, so the value of each type alias and variable that `astModule` imports from mapFolding
	replaces its name. The transformations of syntax end with `ast.unparse`. The case and the format are changes to the text.

	Parameters
	----------
	astModule : ast.Module
		Source module. This function changes it.
	boxOfCallables : Iterable[str]
		Identifiers of the functions in the source module, in the order of the export.
	docstring : str
		Docstring of the written module.
	identifiers : Default | None = None
		Identifiers and destinations. `None` means `defaultExport`.
	**override : Unpack[DefaultOverride]
		Values that precede `identifiers`: `名Module`, `logicalPathInfix`, `pathRoot`, `fileExtension`, and `pathFilename`.

	Returns
	-------
	pathFilename : PurePath
		The written module.
	"""
	identifiers = identifiers or defaultExport
	名Module: str = override.get('名Module') or identifiers['module']['triangleIndex']

	boxOfLogicalPaths: list[identifierDotAttribute] = []
	boxOfNames: list[str] = []
	NodeChanger(Be.ImportFrom.moduleIs(methodcaller('startswith', identifiers['module']['package'])), Grab.andDoAllOf([
		Grab.moduleAttribute(Then.appendTo(boxOfLogicalPaths))
		, NodeChanger(Be.alias, Grab.nameAttribute(Then.appendTo(boxOfNames))).visit
	])).visit(astModule)
	astModuleImported: ast.Module = Make.Module([*chain.from_iterable(map(DOT.body, map(parseLogicalPath2astModule, boxOfLogicalPaths)))])
	lookupTypes: dict[str, ast.expr] = {}
	NodeTourist(Be.TypeAlias, Then.updateKeyValueIn(compose_left(DOT.name, DOT.id), DOT.value, lookupTypes)).visit(astModuleImported)
	lookupTypes = filterKey(boxOfNames.__contains__, lookupTypes)
	lookupVariables: dict[str, ast.expr] = {}
	NodeTourist(Be.AnnAssign.targetIs(Be.Name), Then.updateKeyValueIn(attrgetter('target.id'), DOT.value, lookupVariables)).visit(astModuleImported)

	substituteNames(astModule, {**filterKey(boxOfNames.__contains__, lookupVariables), **lookupTypes})
	removeMapStrict(astModule)

	ingredientsModule = IngredientsModule([*map(astModuleToIngredientsFunction, repeat(astModule), boxOfCallables)])
	consume(map(ingredientsModule.removeImportFromModule, boxOfLogicalPaths))
	NodeTourist(Be.ImportFrom.moduleIs(IfThis.isIdentifier('collections.abc')), ingredientsModule.imports.typeChecking.addAst).visit(astModuleImported)
	pythonSource: str = ast.unparse(ast.fix_missing_locations(Make.Module([Make.Expr(Make.Constant(docstring)), *ingredientsModule.body])))

	pythonSource = compose_left(
		methodcaller('expandtabs', settingsExport.docstringTabSize)
		, methodcaller('replace', f"{settingsExport.docstringIndent}{settingsExport.docstringAIgenerated}\n\n", '')
		, *map(methodcaller, repeat('replace'), lookupTypes.keys(), map(ast.unparse, lookupTypes.values()))
		, conformCase
		, wrapDocstrings
	)(pythonSource)
	return writePython(headerExport + pythonSource, resolvePathFilenameModule(identifiers, override, 名Module), **formatExport)

def makeModulesExport(identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> tuple[PurePath, PurePath]:
	"""Write the exported module and the module of its tests, and return their paths.

	(AI generated docstring)

	`override` applies to both modules, so it can have `pathRoot` but not `pathFilename`.
	"""
	identifiers = identifiers or defaultExport
	package: str = identifiers['module']['package']
	logicalPathSource: identifierDotAttribute = getLogicalPath(package, identifiers['logicalPath']['source'])
	pathFilename: PurePath = exportCallables(parseLogicalPath2astModule(logicalPathSource), boxOfCallables, docstringModule, identifiers, **override)

	astModuleTests: ast.Module = parseLogicalPath2astModule(getLogicalPath(package, identifiers['logicalPath']['sourceTests']))
	assertPlainly(astModuleTests, identifiers['function']['assertEqualTo'])
	NodeChanger(Be.ImportFrom.moduleIs(IfThis.isIdentifier(logicalPathSource)), Grab.moduleAttribute(Then.replaceWith(
		getLogicalPath(identifiers['logicalPath']['export'], None, identifiers['module']['triangleIndex'])))).visit(astModuleTests)
	override['logicalPathInfix'] = identifiers['logicalPath']['tests']
	override['名Module'] = identifiers['module']['tests']
	return pathFilename, exportCallables(astModuleTests, map('test_{}'.format, boxOfCallables), docstringTests, identifiers, **override)

if __name__ == '__main__':
	makeModulesExport()
