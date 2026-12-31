"""I use this module to derive state initialization from counting source.

(AI generated docstring)

This module extracts and rewrites source counting so initialization stops after the first
counted group, then writes the derived function to a configured module.

Contents
--------
Functions
	makeInitializeState
		Write a state initializer that stops after the first counted fold group.
"""
from __future__ import annotations

from astToolkit import Grab, Make, NodeChanger, NodeTourist, Then
from astToolkit.changeDef import inlineFunctionDef
from mapFolding.kitAST import IfThis, IngredientsFunction, IngredientsModule, LedgerOfImports, renameFunctionDef, toDisk
from mapFolding.kitAST.theSSOT import default
from typing import TYPE_CHECKING
from warnings import warn

if TYPE_CHECKING:
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from typing import Unpack
	import ast

def makeInitializeState(astModule: ast.Module, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write a state initializer that stops after the first counted fold group.

	(AI generated docstring)

	You can use this function to inline source counting and derive a state-initialization function.
	The transformation adds a comparison of the counting field against zero to the selected
	active-leaf loop condition, renames the function, and writes the resulting module. The loop also
	stops when no leaf is active, because then the search is complete without a count.

	Loop Selection
	--------------
	The function searches the entire inlined function for the `while` statement that tests
	`0 < leaf1ndex`, where `leaf1ndex` is an attribute of the state parameter. The equivalent test
	`leaf1ndex > 0` does not match.

	Parameters
	----------
	astModule : ast.Module
		Source module syntax expected by this transformation; generation may modify the supplied
		nodes.
	identifiers : Default | None = None
		Identifier and destination defaults; a falsy value selects the base default mapping.
	**override : Unpack[DefaultOverride]
		Overrides for source callable, target `名Callable`, state parameter, counting field, module
		name, and writer settings.

	Returns
	-------
	pathFilename : PurePath
		Path to the generated Python module written by the transformation.

	Warns
	-----
	UserWarning
		If the function cannot find the search loop. The function still writes the module, but the
		initializer does not stop after the first counted fold group.

	Examples
	--------
	The module `mapFolding.kitAST.mapFolding.makeModules` uses this call.

		```python
		makeInitializeState(getModule(identifiers=defaultMapFolding), defaultMapFolding)
		```
	"""
	identifiers = identifiers or default
	名CallableSource: identifierDotAttribute = override.get('名CallableSource') or identifiers['function']['counting']
	ingredientsFunction = IngredientsFunction(inlineFunctionDef(名CallableSource, astModule), LedgerOfImports(astModule))
	名Callable: str = override.get('名Callable') or identifiers['function'].get('initializeState') or 名CallableSource
	renameFunctionDef(名CallableSource, 名Callable, ingredientsFunction.astFunctionDef)

	名DataclassInstance: str = override.get('名DataclassInstance') or identifiers['variable']['stateInstance']
	名Counting: identifierDotAttribute = override.get('名Counting') or identifiers['variable']['counting']

	findThisSearch = IfThis.isWhile0LessThanAttributeNamespaceIdentifier(名DataclassInstance, 'leaf1ndex')
	if NodeTourist(findThisSearch, Then.extractIt).captureLastMatch(ingredientsFunction.astFunctionDef) is None:
		message: str = f"I could not find `while 0 < {名DataclassInstance}.leaf1ndex` in `{名CallableSource}`, so I am writing `{名Callable}` without a stop after the first group."
		warn(message, stacklevel=2)

	NodeChanger(
		findThis=findThisSearch
		, doThat=Grab.testAttribute(Grab.andDoAllOf([
			Then.insertThisAbove([Make.Compare(Make.Attribute(Make.Name(名DataclassInstance), 名Counting), [Make.Eq()], [Make.Constant(0)])])
			, Make.And.join]))
	).visit(ingredientsFunction.astFunctionDef)

	ingredientsModule = IngredientsModule(ingredientsFunction)

	名Module: str = override.get('名Module') or identifiers['module']['initializeState']

	return toDisk(ingredientsModule, identifiers, override, 名Module)
