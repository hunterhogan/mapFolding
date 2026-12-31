"""Apply common syntax transformations and write generated modules.

(AI generated docstring)

You can use this module to wrap expressions in calls, assemble a generated module from source
modules, remove docstrings and function definitions, rename identifiers in syntax trees, configure
datatype imports, and resolve output settings before writing source containers from `astToolkit`.

Contents
--------
Classes
	MakeCall
		Build calls that pass one expression to the same callable.

Functions
	annexFunctions
		Assemble a module in which the functions and type aliases of another module replace those that have the same names.
	makeIngredientsModule
		Assemble the statements of source modules into one `IngredientsModule`.
	makeStateTransition
		Make the statement that passes a state to a function and keeps the state that the function returns.
	removeDocstringModule
		Remove the module docstring from `astModule`.
	removeDocstrings
		Remove every bare string statement, including docstrings, from `node`.
	removeFunctionDef
		Remove a function definition from `node` when the function name matches `identifier`.
	renameAlias
		Rename an imported name in the import statements of `node`.
	renameArg
		Rename a parameter in the function signatures of `node`.
	renameAttribute
		Rename an attribute in the attribute accesses of `node`.
	renameFunctionDef
		Rename a function definition in `node` when the function name matches `identifier`.
	renameName
		Rename matching name nodes in the supplied syntax tree.
	resolvePathFilenameModule
		Resolve the filename of a generated module from the caller's `**override` and `identifiers`.
	setDatatypeViaImport
		Replace datatype import aliases in generated function and module containers.
	toDisk
		Write a generated module to the resolved output filename.
"""
from __future__ import annotations

from astToolkit import Be, DOT, Grab, Make, NodeChanger, NodeTourist, Then
from humpyToolz import compose
from mapFolding.kitAST import IfThis, IngredientsModule
from mapFolding.kitAST.paths import makePathFilenameModule
from mapFolding.theSSOT import settingsPackage
from more_itertools import consume
from operator import not_
from typing import TYPE_CHECKING
import dataclasses

if TYPE_CHECKING:
	from collections.abc import Iterable
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.kitAST import IngredientsFunction, Settings形
	from mapFolding.theTypes import Default, DefaultOverride
	from os import PathLike
	from pathlib import PurePath
	from typing import Unpack
	import ast

@dataclasses.dataclass
class MakeCall:
	"""Build calls that pass one expression to the same callable.

	(AI generated docstring)

	You can use this class to wrap one expression or many expressions in a call to the same
	callable, such as `int`. Each new `ast.Call` has one expression as its only argument. Every
	`ast.Call` holds the same `func` node, so a change to that node changes every call.

	Attributes
	----------
	func : ast.expr
		Expression that names the callable in each call.

	Examples
	--------
	In `mapFolding.kitAST.codon.makeJob`, the generated job converts values with calls to `int`.

		```python
		callInt = MakeCall(Make.Name('int'))
		```
	"""

	func: ast.expr

	def __call__(self, ast_expr: ast.expr) -> ast.Call:
		"""Wrap `ast_expr` in a call to `func`.

		(AI generated docstring)

		You can call the object itself to wrap one expression.

		Parameters
		----------
		ast_expr : ast.expr
			Argument of the new call.

		Returns
		-------
		ast_call : ast.Call
			Call to `func` with `ast_expr` as the only argument.
		"""
		return Make.Call(self.func, [ast_expr])

	def makeCalls(self, boxOf_expr: Iterable[ast.expr]) -> list[ast.expr]:
		"""Wrap each expression in `boxOf_expr` in its own call to `func`.

		(AI generated docstring)

		You can use this method to convert several expressions in one step, such as every index of a
		subscript.

		Parameters
		----------
		boxOf_expr : Iterable[ast.expr]
			Arguments of the new calls, one argument for each call.

		Returns
		-------
		boxOfCalls : list[ast.expr]
			One `ast.Call` for each expression, in the order of `boxOf_expr`.
		"""
		return list(map(self, boxOf_expr))

def annexFunctions(astModule: ast.Module, astModuleAnnex: ast.Module) -> IngredientsModule:
	"""Assemble a module in which the functions and type aliases of another module replace those that have the same names.

	(AI generated docstring)

	You can use this function to make a variant of an algorithm. Write only the functions that differ in a second module, the
	annex, and give them the names and parameters of the functions that they replace. The other functions of the annex go into
	the new module too. A `type` statement of the annex replaces the `type` statement for the same name, so the variant can hold
	its data in another container. The annex can import functions and type aliases from the module that it changes: the new module
	contains them, so it does not import them. To call a function that the annex replaces, import it from its own module with
	another name, such as `from chicken import hatch as hatchSlowly`. A `from` import of the annex replaces an import of the same
	name, so the variant can call a function of another module. This applies only to imports at the top level of both modules.

	Input Mutation
	--------------
	The function removes nodes from `astModule` and `astModuleAnnex`, and the new `IngredientsModule` holds the remaining nodes.
	To use a source again, parse it again.

	Parameters
	----------
	astModule : ast.Module
		Complete algorithm.
	astModuleAnnex : ast.Module
		Functions and type aliases to add to `astModule`, or to put in place of those that have the same names.

	Returns
	-------
	ingredientsModule : IngredientsModule
		New container with the statements and the imports of both modules. The statements of the annex are last.

	See Also
	--------
	`makeIngredientsModule`
		Assemble source modules that define different functions.

	Examples
	--------
	In `mapFolding.kitAST.mapFolding._count`, `nestOrbitSearch` adds the functions of a second search to `astModule` with the
	following call.

		```python
		toDisk(annexFunctions(astModule, astModuleSource), identifiers, override, 名Module)
		```
	"""
	boxOfDefinitions: set[str] = set()
	collectFunctionDef = NodeTourist(Be.FunctionDef, compose(boxOfDefinitions.add, DOT.name))
	collectTypeAlias = NodeTourist(Be.TypeAlias, compose(boxOfDefinitions.add, DOT.id, DOT.name))
	collectFunctionDef.visit(astModuleAnnex)
	collectTypeAlias.visit(astModuleAnnex)
	NodeChanger(Be.FunctionDef.nameIs(boxOfDefinitions.__contains__), Then.removeIt).visit(astModule)
	NodeChanger(Be.TypeAlias.nameIs(Be.Name.idIs(boxOfDefinitions.__contains__)), Then.removeIt).visit(astModule)
	collectFunctionDef.visit(astModule)
	collectTypeAlias.visit(astModule)
	NodeChanger(IfThis.isAllOf(Be.alias.nameIs(boxOfDefinitions.__contains__), Be.alias.asnameIs(not_)), Then.removeIt).visit(astModuleAnnex)
	NodeChanger(Be.ImportFrom.namesIs(not_), Then.removeIt).visit(astModuleAnnex)

	boxOfImports: set[str] = set()
	NodeTourist(IfThis.isAllOf(Be.alias, Be.alias.asnameIs(not_)), compose(boxOfImports.add, DOT.name)).visit(
		Make.Module(list(filter(Be.ImportFrom, astModuleAnnex.body))))
	NodeChanger(IfThis.isAllOf(Be.alias.nameIs(boxOfImports.__contains__), Be.alias.asnameIs(not_)), Then.removeIt).visit(
		Make.Module(list(filter(Be.ImportFrom, astModule.body))))
	NodeChanger(Be.ImportFrom.namesIs(not_), Then.removeIt).visit(astModule)
	return makeIngredientsModule(astModule, astModuleAnnex)

def makeIngredientsModule(*astModule: ast.Module) -> IngredientsModule:
	"""Assemble the statements of source modules into one `IngredientsModule`.

	(AI generated docstring)

	You can use this function when a transformation keeps whole source modules. The statements of
	each module go into the epilogue of a new `IngredientsModule`, in the order of the arguments, so
	the definitions keep their order and scope. Then the top-level imports move from the epilogue to
	the imports of the `IngredientsModule`, which consolidates the imports of all the source modules.
	`mapFolding.kitAST.LedgerOfImports.extractImports` decides which imports move.

	Input Mutation
	--------------
	The function removes the module docstring from each `astModule`, so that a source docstring does
	not become a bare string statement in the generated module. The new `IngredientsModule` holds the
	same statement nodes as the source modules, so a later change to a node affects both.

	Parameters
	----------
	*astModule : ast.Module
		Source modules. Each `body` has at least one statement.

	Returns
	-------
	ingredientsModule : IngredientsModule
		New container with the statements and the imports of the source modules.

	See Also
	--------
	`removeDocstringModule`
		Remove the module docstring of one source module.

	Examples
	--------
	In `mapFolding.kitAST.matrixMeanders.makeModules`, two source modules become one generated
	module with the following call.

		```python
		toDisk(makeIngredientsModule(astModuleShare, astModule), identifiers, override, 名Module)
		```
	"""
	ingredientsModule = IngredientsModule()
	consume(map(removeDocstringModule, astModule))
	consume(map(ingredientsModule.appendEpilogue, astModule))
	ingredientsModule.imports.extractImports(ingredientsModule.epilogue)
	return ingredientsModule

def makeStateTransition(名Callable: str, 名DataclassInstance: str) -> ast.Assign:
	"""Make the statement that passes a state to a function and keeps the state that the function returns.

	(AI generated docstring)

	You can use this function to add a step to an algorithm whose functions take and return one state,
	such as `state = transitionOnGroupsOfFolds(state)`. The statement assigns the returned state to the
	same name, so it is correct whether the function changes the state or returns a new state.

	Parameters
	----------
	名Callable : str
		Function that receives the state.
	名DataclassInstance : str
		Name of the state.

	Returns
	-------
	astAssign : ast.Assign
		New statement.

	Examples
	--------
	In `mapFolding.kitAST.mapFolding._count`, `makeTheorem2` puts the initializer above the count with the
	following action.

		```python
		Then.insertThisAbove([makeStateTransition(名CallableInitializeState, 名DataclassInstance)])
		```
	"""
	return Make.Assign([Make.Name(名DataclassInstance, Make.Store())], Make.Call(Make.Name(名Callable), [Make.Name(名DataclassInstance)]))

def removeFunctionDef(identifier: str, node: ast.AST) -> None:
	"""Remove a function definition from `node` when the function name matches `identifier`.

	(AI generated docstring)

	You can use this function to delete a `FunctionDef` from a parsed AST subtree without writing
	the `NodeChanger` traversal inline. The function mutates `node` in place and returns
	`None`. The function targets each `FunctionDef.name` value that matches `identifier` through
	`IfThis.isIdentifier`.

	Parameters
	----------
	identifier : str
		The function name to match for removal.
	node : ast.AST
		The AST subtree to traverse and mutate.

	See Also
	--------
	`renameFunctionDef`
		Rename a matching `FunctionDef` instead of removing the `FunctionDef`.

	Examples
	--------
	In `mapFolding.kitAST.matrixMeanders.makeModules.makeCountBigInt`, the generated dispatcher
	function is removed with the following call.

		```python
		removeFunctionDef(名CallableDispatcher, astModule)
		```
	"""
	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(identifier)), Then.removeIt).visit(node)

def removeDocstringModule(astModule: ast.Module) -> None:
	"""Remove the module docstring from `astModule`.

	(AI generated docstring)

	You can use this function before you put the statements of a source module into a generated module, so that the
	docstring of the source module does not become a bare string statement in the generated module. The function
	mutates `astModule` in place. Docstrings of the definitions in `astModule` stay.

	Parameters
	----------
	astModule : ast.Module
		The module to mutate. Its `body` has at least one statement.

	See Also
	--------
	`removeFunctionDef`
		Remove a matching `FunctionDef`.
	"""
	NodeChanger(Be.Module.bodyIs(Be.at(0, Be.Expr.valueIs(Be.Constant.valueIs(str.__instancecheck__))))
		, Grab.bodyAttribute(Grab.index(0, Then.removeIt))).visit(astModule)

def removeDocstrings(node: ast.AST) -> None:
	"""Remove every bare string statement, including docstrings, from `node`.

	(AI generated docstring)

	You can use this function to strip the documentation from source syntax before you reuse the
	syntax in a generated module. The function mutates `node` in place and removes every statement
	that is only a string literal, at every depth. A definition whose only statement is a docstring
	is left with an empty body, which is not valid Python.

	Parameters
	----------
	node : ast.AST
		Syntax tree or subtree to traverse and modify.

	See Also
	--------
	`removeDocstringModule`
		Remove only the module docstring.

	Examples
	--------
	In `mapFolding.kitAST.matrixMeanders.makeModulesAxis`, a source function loses its docstring with
	the following call.

		```python
		removeDocstrings(ingredientsFunction.astFunctionDef)
		```
	"""
	NodeChanger(Be.Expr.valueIs(Be.Constant.valueIs(str.__instancecheck__)), Then.removeIt).visit(node)

def renameAlias(identifier: str, identifierNew: str, node: ast.AST) -> None:
	"""Rename an imported name in the import statements of `node`.

	(AI generated docstring)

	You can use this function to change which object an import statement imports, for example after
	you rename a class in the rest of the source. The function mutates `node` in place and changes
	each `ast.alias.name` that matches `identifier`. The name after the Python keyword `as` does not
	change, and neither do the uses of the name outside import statements.

	Parameters
	----------
	identifier : str
		Current imported name to match.
	identifierNew : str
		Replacement imported name.
	node : ast.AST
		Syntax tree or subtree to traverse and modify.

	See Also
	--------
	`renameName`
		Rename the uses of the name outside import statements.

	Examples
	--------
	In `mapFolding.kitAST.mapFolding._count`, the imported dataclass changes to the parallel
	dataclass with the following call.

		```python
		renameAlias(名Dataclass, 名DataclassParallel, astModule)
		```
	"""
	NodeChanger(Be.alias.nameIs(IfThis.isIdentifier(identifier)), Grab.nameAttribute(Then.replaceWith(identifierNew))).visit(node)

def renameArg(identifier: str, identifierNew: str, node: ast.AST) -> None:
	"""Rename a parameter in the function signatures of `node`.

	(AI generated docstring)

	You can use this function to change the declaration of each parameter that is named
	`identifier`. The function mutates `node` in place. The uses of the parameter inside a function
	body do not change, so call `renameName` too when the body must follow. The keyword of an
	argument in a call does not change either.

	Parameters
	----------
	identifier : str
		Current parameter name to match.
	identifierNew : str
		Replacement parameter name.
	node : ast.AST
		Syntax tree or subtree to traverse and modify.

	See Also
	--------
	`renameName`
		Rename the uses of the parameter.

	Examples
	--------
	In `mapFolding.kitAST.mapFoldingSymmetric.makeModules`, the state parameter is renamed with the
	following call.

		```python
		renameArg(名DataclassInstanceSource, 名DataclassInstance, astModule)
		```
	"""
	NodeChanger(Be.arg.argIs(IfThis.isIdentifier(identifier)), Grab.argAttribute(Then.replaceWith(identifierNew))).visit(node)

def renameAttribute(identifier: str, identifierNew: str, node: ast.AST) -> None:
	"""Rename an attribute in the attribute accesses of `node`.

	(AI generated docstring)

	You can use this function to change `identifier` to `identifierNew` in accesses such as
	`state.identifier`, whatever object comes before the dot. The function mutates `node` in place.
	The function does not search inside a matched access, so in a chain such as
	`state.identifier.identifier`, only the last `identifier` changes. Field declarations in a class
	and keywords in a call do not change.

	Parameters
	----------
	identifier : str
		Current attribute name to match.
	identifierNew : str
		Replacement attribute name.
	node : ast.AST
		Syntax tree or subtree to traverse and modify.

	See Also
	--------
	`renameName`
		Rename a name that is not an attribute.

	Examples
	--------
	In `mapFolding.kitAST.mapFoldingSymmetric.makeModules`, the counting field is renamed with the
	following call.

		```python
		renameAttribute(名CountingFilterSource, 名Counting, astModuleFilterSource)
		```
	"""
	NodeChanger(Be.Attribute.attrIs(IfThis.isIdentifier(identifier)), Grab.attrAttribute(Then.replaceWith(identifierNew))).visit(node)

def renameFunctionDef(identifier: str, identifierNew: str, node: ast.AST) -> None:
	"""Rename a function definition in `node` when the function name matches `identifier`.

	(AI generated docstring)

	You can use this function to retitle a `FunctionDef` inside a parsed AST subtree without
	writing the `NodeChanger` traversal inline. The function mutates `node` in place and
	returns `None`. The function only rewrites `FunctionDef.name` values that match `identifier`
	through `IfThis.isIdentifier`.

	Parameters
	----------
	identifier : str
		The current function name to match.
	identifierNew : str
		The replacement function name written into `FunctionDef.name`.
	node : ast.AST
		The AST subtree to traverse and mutate.

	See Also
	--------
	`renameName`
		Rename matching `Name` nodes when the rewrite target is not a `FunctionDef`.

	Examples
	--------
	In `mapFolding.kitAST.matrixMeanders.makeModules.makeCountBigInt`, the source counting
	function is renamed before the generated module is written.

		```python
		renameFunctionDef(defaultMatrixMeanders['function']['counting'], 名Callable, astModule)
		```
	"""
	NodeChanger(Be.FunctionDef.nameIs(IfThis.isIdentifier(identifier)), Grab.nameAttribute(Then.replaceWith(identifierNew))).visit(node)

def renameName(identifier: str, identifierNew: str, node: ast.AST) -> None:
	"""Rename matching name nodes in the supplied syntax tree.

	(AI generated docstring)

	You can use this function to change each matching `ast.Name.id` in `node` from
	`identifier` to `identifierNew`. The function updates the supplied tree in place and returns
	`None`. Attribute names and function-definition names are outside this selection.

	Parameters
	----------
	identifier : str
		Current name identifier to match.
	identifierNew : str
		Replacement name identifier.
	node : ast.AST
		Syntax tree or subtree to traverse and modify.
	"""
	NodeChanger(Be.Name.idIs(IfThis.isIdentifier(identifier)), Grab.idAttribute(Then.replaceWith(identifierNew))).visit(node)

# IMPROVEMENT Use this concept in general modules, not just custom jobs.
def setDatatypeViaImport(ingredientsFunction: IngredientsFunction, ingredientsModule: IngredientsModule, boxOfSettings形: list[Settings形]) -> tuple[IngredientsFunction, IngredientsModule]:
	"""Customize data types in the given ingredients by adjusting imports.

	In the ecosystem of "Ingredients", "Recipes", "DataBaskets," and "shattered dataclasses," a ton of code is dedicated to
	preserving _abstract_ names for datatypes, such as `形ArrayTotalLeaves1D` and `形TotalFolds`. This function well
	illustrates why I put so much effort into preserving the abstract names. (Normally, Python will _immediately_ replace an alias
	name with the type for which it is a proxy.) Because transformed code, even if it has been through 10 transformations (see,
	for example, `mapFolding.synthesized.mapFoldingSymmetric.asynchronous` or its equivalent), ought to still have the abstract
	names, this function gives you the power to change the datatype from numpy to numba and/or from 8-bits to 16-bits merely by
	changing the import statements. You shouldn't need to change any "business" logic.

	This will not remove potentially conflicting existing imports from other modules.

	Returns
	-------
	datatypesIngredientsObjects : tuple[IngredientsFunction, IngredientsModule]
		A tuple containing the modified `IngredientsFunction` and `IngredientsModule` with updated imports for the specified datatypes.
	"""
	for datatypeConfig in boxOfSettings形:
		ingredientsFunction.imports.removeImportFrom(None, None, datatypeConfig.名TypeOriginal)
		ingredientsModule.removeImportFrom(None, None, datatypeConfig.名TypeOriginal)
		ingredientsFunction.imports.addImportFrom_asStr(datatypeConfig.dotModule, datatypeConfig.名Type, datatypeConfig.名TypeAlias)

	return ingredientsFunction, ingredientsModule

def toDisk(ingredientsModule: IngredientsModule, identifiers: Default, override: DefaultOverride, 名Module: str) -> PurePath:
	"""Write a generated module to the resolved output filename.

	(AI generated docstring)

	You can use this function to resolve an output path for `ingredientsModule` and write the
	assembled source. Truthy values in `override` precede `identifiers` for the logical path,
	root, and package. The function returns the writer path.

	Filename Overrides
	------------------
	An explicit truthy `pathFilename` in `override` bypasses filename construction. Otherwise,
	`mapFolding.kitAST.paths.makePathFilenameModule` constructs the destination.

	Parameters
	----------
	ingredientsModule : IngredientsModule
		Assembled source container to write.
	identifiers : Default
		Default physical root and generated logical path.
	override : DefaultOverride
		The caller's `**override`: `logicalPathInfix`, `pathRoot`, `fileExtension`, and
		`pathFilename` precede the defaults.
	名Module : str
		Module filename stem used unless an explicit destination path is supplied.

	Returns
	-------
	pathFilename : PurePath
		Destination path returned by the source writer.

	Examples
	--------
	The module `mapFolding.kitAST.mapFolding._count` uses this call.

		```python
		toDisk(ingredientsModule, identifiers, override, 名Module)
		```
	"""
	return ingredientsModule.write_astModule(resolvePathFilenameModule(identifiers, override, 名Module))

def resolvePathFilenameModule(identifiers: Default, override: DefaultOverride, 名Module: str) -> PurePath:
	"""Resolve the filename of a generated module from the caller's `**override` and `identifiers`.

	(AI generated docstring)

	An explicit truthy `pathFilename` in `override` is the filename. Otherwise, truthy values of `logicalPathInfix`,
	`pathRoot`, and `fileExtension` in `override` precede `identifiers['logicalPath']['synthetic']`,
	`identifiers['filesystem']['pathRoot']`, and `settingsPackage.fileExtension`, and
	`mapFolding.kitAST.paths.makePathFilenameModule` constructs the filename with the stem `名Module`.
	"""
	logicalPathInfix: identifierDotAttribute = override.get('logicalPathInfix') or identifiers['logicalPath']['synthetic']
	pathRoot: PathLike[str] = override.get('pathRoot') or identifiers['filesystem']['pathRoot']
	fileExtension: str = override.get('fileExtension') or settingsPackage.fileExtension
	return override.get('pathFilename') or makePathFilenameModule(pathRoot, logicalPathInfix, 名Module, fileExtension)
