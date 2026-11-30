"""Generate the tests of the OEIS formulas and of the triangle relations, and the samples that they read.

(AI generated docstring)

Every expected value of a generated test reads the samples module, a static copy of the stored OEIS b-file values that
the parameters from `mapFolding.kitAST.oeis._parametersTest` reference.

Contents
--------
Functions
	getValueKnown
		Obtain a stored sequence value at a specified index.
	makeSamples
		Write the samples module with every value that the generated tests read.
	makeTestsByFormula
		Write the module that tests each function in `mapFolding.oeis.byFormula`.
	makeTestsTriangle
		Write the module that tests each triangle relation.
	make_astParameterFormula
		Represent a formula test parameter and its reference value as a pytest call.
	make_astParameterRelation
		Represent an instantiated relation test as a pytest parameter call.
	make_astReference
		Represent a sequence reference as an AST tuple.
	make_astSubscriptSamples
		Represent a stored reference value as a subscript of the samples.
	make_ast_exprSymbolic
		Represent a formula over stored sequence values as a Python AST expression.
"""

from __future__ import annotations

from ast import literal_eval
from astToolkit import Be, DOT, IfThis, Make, NodeTourist
from astToolkit.filesystem import parsePathFilename2astModule
from humpy_cytoolz import unique
from hunterMakesPy import raiseIfNone
from hunterMakesPy.kitFilesystem import settings_autoflakeDEFAULT
from itertools import filterfalse, repeat, starmap
from mapFolding.kitAST import IngredientsFunction, IngredientsModule, resolvePathFilenameModule, toDisk
from mapFolding.kitAST.oeis._byFormula import make_ast_exprInteger
from mapFolding.kitAST.oeis._parametersTest import makeIdentifier_f
from mapFolding.kitAST.paths import getLogicalPath
from mapFolding.kitAST.theSSOT import defaultOEIS
from mapFolding.oeis import getValuesKnown, settingsOEIS
from pathlib import Path
from sympy import Add, Integer, Mul, Pow, Rational
from sympy.core.function import AppliedUndef
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Iterable
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.kitAST.oeis._parametersTest import 形ParameterFormula, 形ParameterRelation, 形Reference
	from mapFolding.oeis import OEISid
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from sympy import Expr
	from typing import Unpack
	import ast

def make_astSubscriptSamples(名Samples: str, oeisID: OEISid, ast_exprIndex: ast.expr) -> ast.Subscript:
	"""Represent a stored reference value as a subscript of the samples dictionary.

	(AI generated docstring)

	Parameters
	----------
	名Samples : str
		Identifier of the samples dictionary.
	oeisID : OEISid
		Sequence whose stored value is required.
	ast_exprIndex : ast.expr
		AST expression for the sequence's b-file index.

	Returns
	-------
	astSubscript : ast.Subscript
		AST expression for `名Samples[(oeisID, index)]`, using the supplied index expression.
	"""
	return Make.Subscript(Make.Name(名Samples), Make.Tuple([Make.Constant(oeisID), ast_exprIndex]))

def make_ast_exprSymbolic(名Samples: str, expression: Expr) -> ast.expr:
	"""Represent a formula over stored sequence values as a Python AST expression.

	(AI generated docstring)

	Parameters
	----------
	名Samples : str
		Identifier of the samples dictionary from which the expression reads each sequence value.
	expression : Expr
		A formula composed of SymPy integers, rationals, sums, products, powers, and
		single-index sequence calls registered in `settingsOEIS.lookupID`. Each sequence
		call must have an integer index. `make_ast_exprInteger` represents any other form.

	Returns
	-------
	ast_expr : ast.expr
		An expression that reads sequence values with `make_astSubscriptSamples` and preserves
		rational arithmetic with `Rational` and `Pow`. The evaluation namespace must
		supply these names. Constructing the AST does not read sequence values.
	"""
	match expression:
		case Integer():
			ast_expr: ast.expr = Make.Constant(int(expression))
		case Rational():
			ast_expr = Make.Call(Make.Name('Rational'), listParameters=[Make.Constant(int(expression.p)), Make.Constant(int(expression.q))])
		case Add():
			ast_expr = Make.Add.join(map(make_ast_exprSymbolic, repeat(名Samples), expression.args))
		case Mul():
			ast_expr = Make.Mult.join(map(make_ast_exprSymbolic, repeat(名Samples), expression.args))
		case Pow():
			ast_expr = Make.Call(Make.Name('Pow'), listParameters=list(map(make_ast_exprSymbolic, repeat(名Samples), expression.args)))
		case AppliedUndef():
			ast_expr = make_astSubscriptSamples(名Samples, settingsOEIS.lookupID[expression.func], make_ast_exprInteger(expression.args[0]))
		case _:
			ast_expr = make_ast_exprInteger(expression)
	return ast_expr

def make_astParameterFormula(名Samples: str, parameter: 形ParameterFormula) -> ast.Call:
	"""Represent a formula test parameter and its stored reference as a `pytest.param` call.

	(AI generated docstring)

	Parameters
	----------
	名Samples : str
		Identifier of the samples dictionary.
	parameter : 形ParameterFormula
		Sequence ID, sequence index, and formula selector.

	Returns
	-------
	astCall : ast.Call
		Call supplying the sequence ID, index, selector, and expected value from the samples.
		The parameter ID joins the sequence ID, index, and normalized selector with hyphens.
	"""
	oeisID, n, f = parameter
	return Make.Call(Make.Attribute(Make.Name('pytest'), 'param')
		, [*map(Make.Constant, parameter), make_astSubscriptSamples(名Samples, oeisID, Make.Constant(n))]
		, list_keyword=[Make.keyword('id', Make.Constant(f'{oeisID}-{n}-{makeIdentifier_f(f)}'))])

def make_astParameterRelation(名Samples: str, parameter: 形ParameterRelation) -> ast.Call:
	"""Represent an instantiated relation test as a `pytest.param` call.

	(AI generated docstring)

	Parameters
	----------
	名Samples : str
		Identifier of the samples dictionary.
	parameter : 形ParameterRelation
		Relation identifier, index, actual expression, and expected expression. Sequence calls
		in both expressions must use concrete b-file indices.

	Returns
	-------
	astCall : ast.Call
		Call supplying the identifier, index, and both expressions with sequence values read
		from the samples. The parameter ID joins the relation identifier and index.
	"""
	identifierRelation, n, actual, expected = parameter
	return Make.Call(Make.Attribute(Make.Name('pytest'), 'param')
		, [Make.Constant(identifierRelation), Make.Constant(n)
			, make_ast_exprSymbolic(名Samples, actual), make_ast_exprSymbolic(名Samples, expected)]
		, list_keyword=[Make.keyword('id', Make.Constant(f'{identifierRelation}-{n}'))])

def makeTestsByFormula(boxOfParameters: tuple[形ParameterFormula, ...], identifiers: Default | None = None
	, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write the module that tests generated OEIS formulas against stored reference values.

	(AI generated docstring)

	Parameters
	----------
	boxOfParameters : tuple[形ParameterFormula, ...]
		Sequence IDs, indices, and formula selectors selected by `makeParametersFormula`.
	identifiers : Default | None = None
		Identifier and output defaults; a falsy value selects `mapFolding.kitAST.theSSOT.defaultOEIS`. The labels
		`byFormula` and `samples` locate the module under test and the samples.
	**override : Unpack[DefaultOverride]
		`名Callable`, `名Module`, `logicalPathInfix`, and `名Package` precede `identifiers`;
		`mapFolding.kitAST.toDisk` reads the other output overrides.

	Returns
	-------
	pathFilename : PurePath
		The path of the written module. Its parametrized test compares the selected
		`mapFolding.oeis.byFormula` result with its value in the samples.
	"""
	identifiers = identifiers or defaultOEIS
	logicalPathInfix: identifierDotAttribute = override.get('logicalPathInfix') or identifiers['logicalPath']['tests']
	名Callable: str = override.get('名Callable') or identifiers['function']['testsByFormula']
	名Module: str = override.get('名Module') or identifiers['module']['testsByFormula']
	名Package: str = override.get('名Package') or identifiers['module']['package']
	名ModuleByFormula: str = identifiers['module']['byFormula']
	名Samples: str = identifiers['variable']['samples']
	logicalPathSamples: identifierDotAttribute = getLogicalPath(名Package, identifiers['logicalPath']['samples'], identifiers['module']['samples'])

	ingredientsFunction = IngredientsFunction(Make.FunctionDef(名Callable
		, Make.arguments(list_arg=[Make.arg('oeisID', Make.Name('OEISid')), Make.arg('n', Make.Name('int'))
			, Make.arg('f', Make.BitOr.join([Make.Name('LiteralString'), Make.Constant(None)])), Make.arg('expected', Make.Name('int'))])
		, [Make.Expr(Make.Call(Make.Name('assertEqualTo')
			, [Make.Call(Make.Call(Make.Name('getattr'), [Make.Name(名ModuleByFormula), Make.Name('oeisID')]), [Make.Name('n'), Make.Name('f')])
				, Make.Name('expected'), Make.Name('oeisID'), Make.Name('n'), Make.Name('f')]))]
		, decorator_list=[Make.Call(Make.Attribute(Make.Attribute(Make.Name('pytest'), 'mark'), 'parametrize')
			, [Make.Constant('oeisID, n, f, expected'), Make.Tuple(list(map(make_astParameterFormula, repeat(名Samples), boxOfParameters)))])]
		, returns=Make.Constant(None)))
	ingredientsFunction.imports.addImportFrom_asStr('__future__', 'annotations')
	ingredientsFunction.imports.addImportFrom_asStr(getLogicalPath(名Package, identifiers['logicalPath']['byFormula']), 名ModuleByFormula)
	ingredientsFunction.imports.addImportFrom_asStr('mapFolding.tests', 'assertEqualTo')
	ingredientsFunction.imports.addImportFrom_asStr(logicalPathSamples, 名Samples)
	ingredientsFunction.imports.typeChecking.addImportFrom_asStr('mapFolding.oeis', 'OEISid')
	ingredientsFunction.imports.typeChecking.addImportFrom_asStr('typing', 'LiteralString')
	ingredientsFunction.imports.addImport_asStr('pytest')
	ingredientsModule = IngredientsModule(ingredientsFunction, docstring=(
		'Generated by mapFolding.kitAST.oeis.makeModules.makeModulesOEIS from the symbolic relations.\n\n'
		f'Reference: static OEIS b-file values in {logicalPathSamples}.\n'
		'Counting indices, symbolic fallbacks, expanded calls, and finite sums are bounded by'
		' mapFolding.kitAST.oeis._parametersTest.'), settings_autoflake={**settings_autoflakeDEFAULT, 'ignore_pass_statements': True})
	return toDisk(ingredientsModule, identifiers, {**override, 'logicalPathInfix': logicalPathInfix}, 名Module)

def makeTestsTriangle(boxOfParameters: tuple[形ParameterRelation, ...], identifiers: Default | None = None
	, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write the module that tests triangle relations using stored sequence values.

	(AI generated docstring)

	Parameters
	----------
	boxOfParameters : tuple[形ParameterRelation, ...]
		Relation identifiers, indices, right sides, and left sides from `makeParametersRelation`.
	identifiers : Default | None = None
		Identifier and output defaults; a falsy value selects `mapFolding.kitAST.theSSOT.defaultOEIS`. The label
		`samples` locates the samples.
	**override : Unpack[DefaultOverride]
		`名Callable`, `名Module`, `logicalPathInfix`, and `名Package` precede `identifiers`;
		`mapFolding.kitAST.toDisk` reads the other output overrides.

	Returns
	-------
	pathFilename : PurePath
		The path of the written module. Both sides of each case of its parametrized test read
		sequence values from the samples and must compare equal.
	"""
	identifiers = identifiers or defaultOEIS
	logicalPathInfix: identifierDotAttribute = override.get('logicalPathInfix') or identifiers['logicalPath']['tests']
	名Callable: str = override.get('名Callable') or identifiers['function']['testsTriangle']
	名Module: str = override.get('名Module') or identifiers['module']['testsTriangle']
	名Package: str = override.get('名Package') or identifiers['module']['package']
	名Samples: str = identifiers['variable']['samples']
	logicalPathSamples: identifierDotAttribute = getLogicalPath(名Package, identifiers['logicalPath']['samples'], identifiers['module']['samples'])

	ingredientsFunction = IngredientsFunction(Make.FunctionDef(名Callable
		, Make.arguments(list_arg=[Make.arg('relation', Make.Name('str')), Make.arg('n', Make.Name('int'))
			, Make.arg('actual', Make.BitOr.join([Make.Name('Expr'), Make.Name('int')]))
			, Make.arg('expected', Make.BitOr.join([Make.Name('Expr'), Make.Name('int')]))])
		, [Make.Expr(Make.Call(Make.Name('assertEqualTo')
			, [Make.Name('actual'), Make.Name('expected'), Make.Name('relation'), Make.Name('n')]))]
		, decorator_list=[Make.Call(Make.Attribute(Make.Attribute(Make.Name('pytest'), 'mark'), 'parametrize')
			, [Make.Constant('relation, n, actual, expected'), Make.Tuple(list(map(make_astParameterRelation, repeat(名Samples), boxOfParameters)))])]
		, returns=Make.Constant(None)))
	ingredientsFunction.imports.addImportFrom_asStr('__future__', 'annotations')
	ingredientsFunction.imports.addImportFrom_asStr('mapFolding.tests', 'assertEqualTo')
	ingredientsFunction.imports.addImportFrom_asStr(logicalPathSamples, 名Samples)
	ingredientsFunction.imports.addImportFrom_asStr('sympy', 'Rational')
	ingredientsFunction.imports.addImportFrom_asStr('sympy', 'Pow')
	ingredientsFunction.imports.typeChecking.addImportFrom_asStr('sympy', 'Expr')
	ingredientsFunction.imports.addImport_asStr('pytest')
	ingredientsModule = IngredientsModule(ingredientsFunction, docstring=(
		'Generated by mapFolding.kitAST.oeis.makeModules.makeModulesOEIS from the symbolic relations.\n\n'
		'Relation: each triangle relation in `boxOfRelations` at every index whose sequence values are stored.\n'
		f'Reference: static OEIS b-file values in {logicalPathSamples}.\n'
		'An id joins the sequences of a relation and its ordinal among the relations of those sequences, then n.')
		, settings_autoflake={**settings_autoflakeDEFAULT, 'ignore_pass_statements': True})
	return toDisk(ingredientsModule, identifiers, {**override, 'logicalPathInfix': logicalPathInfix}, 名Module)

def getValueKnown(oeisID: OEISid, n: int) -> int:
	"""Obtain a stored sequence value at a specified b-file index.

	(AI generated docstring)

	Parameters
	----------
	oeisID : OEISid
		Registered sequence whose stored value is required.
	n : int
		Index present in `getValuesKnown(oeisID)`.

	Returns
	-------
	value : int
		Stored value at `n`; no missing value is computed.
	"""
	return getValuesKnown(oeisID)[n]

def make_astReference(reference: 形Reference) -> ast.Tuple:
	"""Represent a sequence reference as an AST tuple for a samples dictionary key.

	(AI generated docstring)

	Parameters
	----------
	reference : 形Reference
		Sequence ID and integer b-file index.

	Returns
	-------
	astTuple : ast.Tuple
		Tuple expression containing the sequence ID and index as literal values.
	"""
	return Make.Tuple(list(map(Make.Constant, reference)))

def makeSamples(boxOfReferences: Iterable[形Reference], identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write the samples module with every stored sequence value that the generated tests read.

	(AI generated docstring)

	The samples are a static copy: a value already in the samples module keeps its recorded value even when the stored
	value has changed, and only the missing references are added, in first-occurrence order.

	Parameters
	----------
	boxOfReferences : Iterable[形Reference]
		Required sequence IDs and b-file indices, as from `makeReferences`. Every missing reference must have a stored
		value available through `getValuesKnown`.
	identifiers : Default | None = None
		Identifier and output defaults; a falsy value selects `mapFolding.kitAST.theSSOT.defaultOEIS`.
	**override : Unpack[DefaultOverride]
		`名Module` and `logicalPathInfix` precede `identifiers['module']['samples']` and
		`identifiers['logicalPath']['samples']`; `mapFolding.kitAST.toDisk` reads the other output overrides.

	Returns
	-------
	pathFilename : PurePath
		The path of the written module.
	"""
	identifiers = identifiers or defaultOEIS
	logicalPathInfix: identifierDotAttribute = override.get('logicalPathInfix') or identifiers['logicalPath']['samples']
	名Module: str = override.get('名Module') or identifiers['module']['samples']
	名Samples: str = identifiers['variable']['samples']
	overrideSamples: DefaultOverride = {**override, 'logicalPathInfix': logicalPathInfix}

	pathFilename: PurePath = resolvePathFilenameModule(identifiers, overrideSamples, 名Module)
	lookupSamples: dict[形Reference, int] = {}
	if Path(pathFilename).exists():
		lookupSamples = literal_eval(raiseIfNone(NodeTourist(Be.AnnAssign.targetIs(IfThis.isNameIdentifier(名Samples)), DOT.value
			).captureLastMatch(parsePathFilename2astModule(pathFilename))))
	boxOfMissing: tuple[形Reference, ...] = tuple(unique(filterfalse(lookupSamples.__contains__, boxOfReferences)))
	lookupSamples.update(zip(boxOfMissing, starmap(getValueKnown, boxOfMissing), strict=True))

	ingredientsModule = IngredientsModule(docstring=('Reference: values copied from the stored OEIS b-files by makeModulesOEIS.\n'
		'Existing values are preserved; only missing sequence indices are added.')
		, settings_autoflake={**settings_autoflakeDEFAULT, 'ignore_pass_statements': True})
	ingredientsModule.imports.addImportFrom_asStr('__future__', 'annotations')
	ingredientsModule.appendPrologue(statement=Make.AnnAssign(Make.Name(名Samples, Make.Store())
		, Make.Subscript(Make.Name('dict'), Make.Tuple([Make.Subscript(Make.Name('tuple'), Make.Tuple([Make.Name('str'), Make.Name('int')]))
			, Make.Name('int')]))
		, Make.Dict(list(map(make_astReference, lookupSamples)), list(map(Make.Constant, lookupSamples.values())))))
	return toDisk(ingredientsModule, identifiers, overrideSamples, 名Module)
