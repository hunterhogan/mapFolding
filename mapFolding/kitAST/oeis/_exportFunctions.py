"""Export OEIS functions of mapFolding, and their tests, to `oeis_tools`.

(AI generated docstring)

You can use this module to write modules in a clone of `oeis_tools`. A module that the receiving package already has, such as its
`triangles`, is an input: the export adds functions to the tree of the module and writes the module again. Every setting is in
`mapFolding.kitAST.oeis._exportSettings`.

Run each export on a file that the export has not already changed: a second run adds the same functions again.

Contents
--------
Functions
	addImports
		Record imports in a ledger.
	addParameterTerms
		Let the triangle functions of the receiving package use terms that the caller supplies.
	conformPython
		Replace what only mapFolding has, or only its Python versions have.
	exportCallables
		Add the functions of one recipe to a module, and write the module.
	exportRecipe
		Write the module of one recipe.
	makeLookupSnakeCase
		Map each identifier that is not in snake case to its snake case.
	makeLookupTypes
		Map each source type to its replacement.
	makeModuleReceiver
		Make the module that receives the functions of one recipe.
	makeModulesExport
		Write the module of each recipe.
	renameIdentifiers
		Rename identifiers, including those that `pytest.mark.parametrize` reads from a string.
	setDocstring
		Replace the docstring of a function.
	substituteNames
		Replace names with expressions.
"""
from __future__ import annotations

from astToolFactory.documentation import make1docstring, wrapDocstring
from astToolkit import Be, DOT, Grab, Make, NodeChanger, NodeTourist, Then
from astToolkit.filesystem import parseLogicalPath2astModule, parsePathFilename2astModule
from black import format_str
from hunterMakesPy.kitFilesystem import writePython
from functools import partial
from humpy_cytoolz import compose, compose_left
from itertools import chain, filterfalse, repeat, starmap
from mapFolding.kitAST import astModuleToIngredientsFunction, IfThis, IngredientsModule, resolvePathFilenameModule
from mapFolding.kitAST.oeis._exportSettings import (
	boxOfRecipes, defaultExport, formatBlack, formatPython, headerHARDCODED, lookupIdentifiersExport, lookupImportsTyping, lookupTypesExport, settingsExport)
from mapFolding.kitAST.paths import getLogicalPath
from more_itertools import consume
from operator import attrgetter, itemgetter, methodcaller, not_
from pydantic.alias_generators import to_snake
from typing import TYPE_CHECKING
import ast

if TYPE_CHECKING:
	from astToolkit import ast_ConstantValue
	from astToolFactory.documentation import Docstring
	from collections.abc import Iterator, Mapping
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.kitAST import LedgerOfImports
	from mapFolding.kitAST.oeis._exportSettings import RecipeExport
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import Path
	from typing import Unpack

findThisParametrize = Be.Call.funcIs(Be.Attribute.attrIs(IfThis.isIdentifier('parametrize')))

#================== Transformations ===================================================

def _pairUp(lookup: Mapping[identifierDotAttribute, tuple[str, ...]]) -> Iterator[tuple[identifierDotAttribute, str]]:
	return chain.from_iterable(map(zip, map(repeat, lookup.keys()), lookup.values(), strict=True))

def addImports(ledgerOfImports: LedgerOfImports, lookupImports: Mapping[identifierDotAttribute, tuple[str, ...]]) -> None:
	"""Record in `ledgerOfImports` the import of each object from the module that `lookupImports` maps to it."""
	consume(starmap(ledgerOfImports.addImportFrom_asStr, _pairUp(lookupImports)))

def addParameterTerms(astModule: ast.Module, identifiers: Default) -> None:
	"""Let the triangle functions of the receiving package use terms that the caller supplies.

	(AI generated docstring)

	Each function that looks up a triangle gains a last parameter, `identifiers['variable']['terms']`, and passes it to the function that
	resolves the terms. That function downloads the b-file, and checks its offset, only if the caller supplies no terms. It normalizes the
	ID first, so an invalid ID has the same effect with and without terms.
	"""
	名OEISid: str = identifiers['variable']['oeis_id']
	名Terms: str = identifiers['variable']['terms']
	boxOf名Callable: set[str] = {identifiers['function']['get_triangle'], identifiers['function']['get_triangle_cells'], identifiers['function']['get_triangle_diagonal']}
	findThisCallable = Be.FunctionDef.nameIs({identifiers['function']['resolve'], *boxOf名Callable}.__contains__)
	findThisDownload = Be.Assign.valueIs(IfThis.isCallIdentifier(identifiers['function']['get_triangle_terms']))
	findThisOffset = Be.If.bodyIs(Be.at(0, Be.Raise))
	findThisResolve = IfThis.isFunctionDefIdentifier(identifiers['function']['resolve'])
	annotation: ast.expr = Make.BitOr.join([
		Make.Subscript(Make.Name('Mapping'), Make.Tuple([Make.Name('int'), Make.Name('int')])), Make.Constant(None)])

	NodeChanger(findThisCallable, NodeChanger(Be.Call.funcIs(Be.Name.idIs({identifiers['function']['resolve'], *boxOf名Callable}.__contains__))
		, Grab.argsAttribute(Grab.index(-1, Then.insertThisBelow([Make.Name(名Terms)])))).visit).visit(astModule)
	NodeChanger(findThisCallable, NodeChanger(Be.arguments, Grab.argsAttribute(Grab.index(-1, Then.insertThisBelow([Make.arg(名Terms, annotation)])))).visit
		).visit(astModule)
	NodeChanger(Be.FunctionDef.nameIs(boxOf名Callable.__contains__), NodeChanger(Be.arguments, Grab.defaultsAttribute([Make.Constant(None)].__add__)).visit
		).visit(astModule)

	boxOfStatements: list[ast.stmt] = []
	NodeTourist(findThisResolve, NodeTourist(IfThis.isAnyOf(findThisDownload, findThisOffset), Then.appendTo(boxOfStatements)).visit).visit(astModule)
	NodeChanger(findThisResolve, NodeChanger(findThisOffset, Then.removeIt).visit).visit(astModule)
	NodeChanger(findThisResolve, NodeChanger(findThisDownload, Then.replaceWith(
		Make.If(Make.Compare(Make.Name(名Terms), [Make.Is()], [Make.Constant(None)]), boxOfStatements))).visit).visit(astModule)
	NodeChanger(findThisResolve, Grab.bodyAttribute(Grab.index(0, Then.insertThisBelow([
		Make.Assign([Make.Name(名OEISid, Make.Store())], Make.Call(Make.Name(identifiers['function']['normalizeID']), [Make.Name(名OEISid)]))])))
	).visit(astModule)

def _joinPath(astCall: ast.Call) -> ast.expr:
	ast_exprPath, *boxOfStems = astCall.args
	return Make.Div.join([ast_exprPath, Make.Add.join([*boxOfStems, *map(DOT.value, astCall.keywords)])])

def _makeAssertEqual(astCall: ast.Call) -> ast.Assert:
	return Make.Assert(Make.Compare(astCall.args[0], [Make.Eq()], [astCall.args[1]]))

def _makeCallItems(astCall: ast.Call) -> ast.Call:
	return Make.Call(Make.Attribute(astCall.args[0], 'items'))

def _makeCallReadText(astCall: ast.Call) -> ast.Call:
	return Make.Call(Make.Attribute(astCall.args[0], 'read_text'), list_keyword=[Make.keyword('encoding', Make.Constant('utf-8'))])

def _makeWriteText(astCall: ast.Call) -> list[ast.stmt]:
	ast_exprContents, ast_exprPath = astCall.args
	return [
		Make.Expr(Make.Call(Make.Attribute(Make.Attribute(ast_exprPath, 'parent'), 'mkdir')
			, list_keyword=[Make.keyword('parents', Make.Constant(value=True)), Make.keyword('exist_ok', Make.Constant(value=True))]))
		, Make.Expr(Make.Call(Make.Attribute(ast_exprPath, 'write_text'), [ast_exprContents], [Make.keyword('encoding', Make.Constant('utf-8'))]))
	]

def conformPython(astModule: ast.Module, identifiers: Default) -> None:
	"""Replace what only mapFolding has, or only its Python versions have.

	(AI generated docstring)

	A call to a function of mapFolding, or of the packages that it uses, becomes a method, an operator, or a statement of plain Python. A
	lookup of a triangle gains the terms that it reads, because mapFolding stores them and the receiving package does not. Python 3.10 has
	no type parameters in a function definition, and before 3.14, `map` has no `strict`.
	"""
	function: dict[str, str] = identifiers['function']
	名ValuesKnown: str = identifiers['variable']['valuesKnown']

	NodeChanger(Be.FunctionDef, Grab.type_paramsAttribute(Then.replaceWith([]))).visit(astModule)
	NodeChanger(IfThis.isAllOf(IfThis.isCallIdentifier('map'), Be.Call.keywordsIs(bool)), Grab.keywordsAttribute(Then.replaceWith([]))).visit(astModule)

	NodeChanger(IfThis.isCallIdentifier(function['formatOEISid']), compose_left(DOT.args, itemgetter(0))).visit(astModule)
	NodeChanger(IfThis.isCallIdentifier(function['DOTitems']), _makeCallItems).visit(astModule)
	NodeChanger(IfThis.isCallIdentifier(function['makePathFilename']), _joinPath).visit(astModule)
	NodeChanger(IfThis.isAllOf(IfThis.isCallIdentifier(function['readText']), Be.Call.keywordsIs(not_)), _makeCallReadText).visit(astModule)
	NodeChanger(Be.Expr.valueIs(IfThis.isCallIdentifier(function['writeText'])), compose_left(DOT.value, _makeWriteText)).visit(astModule)
	NodeChanger(Be.Expr.valueIs(IfThis.isCallIdentifier(function['assertEqualTo'])), compose_left(DOT.value, _makeAssertEqual)).visit(astModule)

	NodeChanger(Be.Call.funcIs(Be.Name.idIs({function['getTriangle'], function['getTriangleCells'], function['getTriangleDiagonal']}.__contains__))
		, Grab.keywordsAttribute([Make.keyword(identifiers['variable']['terms'], Make.Name(名ValuesKnown))].__add__)).visit(astModule)
	NodeChanger(IfThis.isAllOf(findThisParametrize, Be.Call.argsIs(Be.at(0, Be.Constant.valueIs(IfThis.isStrContaining(名ValuesKnown)))))
		, NodeChanger(Be.keyword.argIs(IfThis.isIdentifier('indirect')), Then.removeIt).visit).visit(astModule)

def makeLookupSnakeCase(astModule: ast.Module, lookupIdentifiers: Mapping[str, str]) -> dict[str, str]:
	"""Map each identifier in `astModule` that is not in snake case to its snake case, and each key of `lookupIdentifiers` to its value.

	(AI generated docstring)

	An identifier that begins with an uppercase letter, such as a class, keeps its spelling unless `lookupIdentifiers` names it.
	"""
	boxOfIdentifiers: list[str] = []
	NodeTourist(Be.Name, compose_left(DOT.id, boxOfIdentifiers.append)).visit(astModule)
	NodeTourist(Be.arg, compose_left(DOT.arg, boxOfIdentifiers.append)).visit(astModule)
	NodeTourist(Be.FunctionDef, compose_left(DOT.name, boxOfIdentifiers.append)).visit(astModule)
	boxOfIdentifiers = [*filterfalse(compose(str.isupper, itemgetter(0)), filterfalse(str.islower, boxOfIdentifiers))]
	return {**dict(zip(boxOfIdentifiers, map(to_snake, boxOfIdentifiers), strict=True)), **lookupIdentifiers}

def makeLookupTypes(astModuleTypes: ast.Module, lookupTypes: Mapping[str, str]) -> dict[str, ast.expr]:
	"""Map each type in `lookupTypes` to the name of its replacement, and each type alias in `astModuleTypes` to its value."""
	lookupReplacements: dict[str, ast.expr] = dict(zip(lookupTypes, map(Make.Name, lookupTypes.values()), strict=True))
	NodeTourist(Be.TypeAlias, Then.updateKeyValueIn(attrgetter('name.id'), DOT.value, lookupReplacements)).visit(astModuleTypes)
	return lookupReplacements

def _renameNames(names: str, lookupIdentifiers: Mapping[str, str]) -> str:
	boxOfNames: list[str] = names.split(', ')
	return ', '.join(map(lookupIdentifiers.get, boxOfNames, boxOfNames, strict=True))

def renameIdentifiers(astModule: ast.Module, lookupIdentifiers: Mapping[str, str]) -> None:
	"""Rename in `astModule` each identifier in `lookupIdentifiers`, including those that `pytest.mark.parametrize` reads from a string."""
	NodeChanger(Be.Name.idIs(lookupIdentifiers.__contains__), Grab.idAttribute(lookupIdentifiers.__getitem__)).visit(astModule)
	NodeTourist(Be.arg.argIs(lookupIdentifiers.__contains__), Grab.argAttribute(lookupIdentifiers.__getitem__)).visit(astModule)
	NodeTourist(Be.keyword.argIs(lookupIdentifiers.__contains__), Grab.argAttribute(lookupIdentifiers.__getitem__)).visit(astModule)
	NodeTourist(Be.FunctionDef.nameIs(lookupIdentifiers.__contains__), Grab.nameAttribute(lookupIdentifiers.__getitem__)).visit(astModule)

	boxOfNames: list[str] = []
	NodeTourist(findThisParametrize, compose_left(DOT.args, itemgetter(0), DOT.value, boxOfNames.append)).visit(astModule)
	NodeTourist(Be.keyword.argIs(IfThis.isIdentifier('indirect')), NodeTourist(Be.Constant.valueIs(lookupIdentifiers.__contains__)
		, compose_left(DOT.value, boxOfNames.append)).visit).visit(astModule)
	lookupNames: dict[ast_ConstantValue, ast_ConstantValue] = dict(zip(boxOfNames, map(_renameNames, boxOfNames, repeat(lookupIdentifiers)), strict=True))
	NodeChanger(Be.Constant.valueIs(lookupNames.__contains__), Grab.valueAttribute(lookupNames.__getitem__)).visit(astModule)

def setDocstring(astModule: ast.Module, docstring: Docstring) -> None:
	"""Give the function in `astModule` that `docstring` identifies its docstring, in place of any that it has."""
	findThis = IfThis.isFunctionDefIdentifier(docstring.identifier)
	NodeChanger(findThis, NodeChanger(Be.FunctionDef.bodyIs(Be.at(0, Be.Expr.valueIs(Be.Constant))), Grab.bodyAttribute(Grab.index(0, Then.removeIt))).visit
		).visit(astModule)
	NodeChanger(findThis, Grab.bodyAttribute([_makeExprDocstring(docstring, len(settingsExport.docstringIndent))].__add__)).visit(astModule)

def _makeExprDocstring(docstring: Docstring, col_offset: int) -> ast.Expr:
	return Make.Expr(wrapDocstring(Make.Constant(make1docstring(docstring, settingsExport), col_offset=col_offset), settingsExport))

def substituteNames(astModule: ast.Module, lookupReplacements: Mapping[str, ast.expr]) -> None:
	"""Replace each name in `astModule` that `lookupReplacements` maps with its replacement."""
	NodeChanger(Be.Name.idIs(lookupReplacements.__contains__), compose_left(DOT.id, lookupReplacements.__getitem__)).visit(astModule)

#================== Exports ===========================================================

def makeModuleReceiver(recipe: RecipeExport, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> ast.Module:
	"""Make the module that receives the functions of `recipe`.

	(AI generated docstring)

	If `recipe` documents the module, it is new and has only its docstring. Otherwise, the function parses the module of the receiving
	package, so that an export can add to it.
	"""
	identifiers = identifiers or defaultExport
	if recipe.document:
		astModule: ast.Module = Make.Module([_makeExprDocstring(recipe.document, 0)])
	else:
		override.setdefault('logicalPathInfix', recipe.logicalPathInfix)
		astModule = parsePathFilename2astModule(resolvePathFilenameModule(identifiers, override, recipe.名Module))
	return astModule

def exportCallables(astModule: ast.Module, recipe: RecipeExport, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> Path:
	"""Add the functions of `recipe` to `astModule`, and write the module.

	(AI generated docstring)

	The functions follow the statements that `astModule` already has. They have the identifiers, types, and documentation of the receiving
	package, and the module has its format.

	Parameters
	----------
	astModule : ast.Module
		Module of the receiving package. Its first statement is its docstring.
	recipe : RecipeExport
		The functions, their imports, and their documentation.
	identifiers : Default | None = None
		Identifiers and destinations. `None` means `defaultExport`.
	**override : Unpack[DefaultOverride]
		Values that precede `identifiers` and `recipe`: `logicalPathInfix`, `pathRoot`, `fileExtension`, and `pathFilename`.

	Returns
	-------
	pathFilename : Path
		The written module.
	"""
	identifiers = identifiers or defaultExport
	package: str = identifiers['module']['package']
	override.setdefault('logicalPathInfix', recipe.logicalPathInfix)

	lookupModules: dict[identifierDotAttribute, ast.Module] = dict(zip(recipe.lookupCallables, map(parseLogicalPath2astModule, recipe.lookupCallables), strict=True))
	consume(map(NodeChanger(Be.ImportFrom.moduleIs(methodcaller('startswith', (package, identifiers['logicalPath']['export']))), Then.removeIt).visit
		, lookupModules.values()))

	astExprDocstring, *astModule.body = astModule.body
	ingredientsModule = IngredientsModule(prologue=astModule)
	ingredientsModule.imports.extractImports(ingredientsModule.prologue)
	addImports(ingredientsModule.imports, recipe.lookupImports)
	addImports(ingredientsModule.imports.typeChecking, lookupImportsTyping)
	ingredientsModule.appendIngredientsFunction(*map(astModuleToIngredientsFunction
		, map(lookupModules.__getitem__, map(itemgetter(0), _pairUp(recipe.lookupCallables))), map(itemgetter(1), _pairUp(recipe.lookupCallables)), strict=True))

	astModuleCallables: ast.Module = Make.Module([*map(attrgetter('astFunctionDef'), ingredientsModule.listIngredientsFunctions)])
	lookupSamples: dict[str, ast.expr] = {}
	NodeTourist(Be.AnnAssign.targetIs(Be.Name), Then.updateKeyValueIn(attrgetter('target.id'), DOT.value, lookupSamples)).visit(
		parseLogicalPath2astModule(getLogicalPath(package, identifiers['logicalPath']['sourceSamples'])))
	substituteNames(astModuleCallables, lookupSamples)
	substituteNames(astModuleCallables, makeLookupTypes(
		parseLogicalPath2astModule(getLogicalPath(package, identifiers['logicalPath']['sourceTypes'])), lookupTypesExport))
	conformPython(astModuleCallables, identifiers)
	renameIdentifiers(astModuleCallables, makeLookupSnakeCase(astModuleCallables, lookupIdentifiersExport))
	ingredientsModule.imports.addImport_asStr('re')

	astModuleExport: ast.Module = Make.Module([astExprDocstring, *ingredientsModule.body])
	consume(map(setDocstring, repeat(astModuleExport), recipe.boxOfDocstrings))
	return writePython(headerHARDCODED + format_str(ast.unparse(ast.fix_missing_locations(astModuleExport)), mode=formatBlack)
		, resolvePathFilenameModule(identifiers, override, recipe.名Module), **formatPython)

def exportRecipe(recipe: RecipeExport, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> Path:
	"""Write the module that `recipe` describes, from the module of the receiving package if it has one."""
	identifiers = identifiers or defaultExport
	astModule: ast.Module = makeModuleReceiver(recipe, identifiers, **override)
	addParameterTerms(astModule, identifiers)
	return exportCallables(astModule, recipe, identifiers, **override)

def makeModulesExport(identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> tuple[Path, ...]:
	"""Write the module of each recipe in `boxOfRecipes`.

	(AI generated docstring)

	Parameters
	----------
	identifiers : Default | None = None
		Identifiers and destinations. `None` means `defaultExport`.
	**override : Unpack[DefaultOverride]
		Values that precede `identifiers`. `pathRoot` is the root of the repository that receives the modules.

	Returns
	-------
	boxOfPaths : tuple[Path, ...]
		The written modules, in the order of `boxOfRecipes`.
	"""
	return tuple(map(partial(exportRecipe, identifiers=identifiers, **override), boxOfRecipes))

if __name__ == '__main__':
	makeModulesExport()
