"""Generate `mapFolding.oeis.byFormula` from the symbolic relations.

(AI generated docstring)

Each relation, solved for a sequence at the general index `n`, is a formula of that sequence. A generated function of
`n` offers one selector for each formula that reads other sequences. When no selected formula applies, the function uses
the formulas from `mapFolding.kitAST.oeis._formulaDefault`.

Contents
--------
Functions
	makeBoxOf_f
		Make a distinct selector for each formula that depends on other sequences.
	makeByFormula
		Write the module of the functions that compute each sequence from its formulas.
	makeIngredientsOEISid
		Build a sequence function with formula selectors and its import dependencies.
	makeLookupSolutions
		Solve every relation for each sequence, and identify each solution of a sequence by its selector.
	make_ast_exprInteger
		Represent an integer-valued formula or condition as a Python AST expression.
	make_f
		Describe the sequence dependencies used to select a formula.

Types
	形Solution
		Selector, formula, and applicability condition of one solution of a sequence.
"""

from __future__ import annotations

from astToolkit import Be, DOT, IfThis, Make, NodeChanger, NodeTourist, Then
from functools import partial, reduce
from humpyToolz import compose, groupby as toolz_groupby, mapValue
from hunterMakesPy import raiseIfNone
from itertools import filterfalse, repeat, starmap
from mapFolding.kitAST import IngredientsFunction, IngredientsModule, toDisk
from mapFolding.kitAST.oeis._formulaDefault import coverIndices, getIndicesUncovered, makeLookupDefault
from mapFolding.kitAST.theSSOT import defaultOEIS
from mapFolding.oeis import boxOfOEISidTriangle, getMetadata, makeSolutionsSymbolic, settingsOEIS
from operator import attrgetter, itemgetter, methodcaller
from sympy import (
	Add, And, ceiling, Equality, factorial, floor, fraction, GreaterThan, Integer, LessThan, Mod, Mul, Piecewise, Pow, Rational,
	StrictGreaterThan, StrictLessThan, Sum, Symbol, together, true)
from sympy.core.function import AppliedUndef
from sympy.logic.boolalg import BooleanTrue
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Sequence
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.oeis import MetadataOEISid, OEISid
	from mapFolding.theTypes import Default, DefaultOverride
	from pathlib import PurePath
	from sympy import Basic, Expr
	from sympy.logic.boolalg import Boolean
	from typing import Unpack
	import ast

type 形Solution = tuple[str, Expr, Boolean]
"""Selector, formula, and applicability condition of one solution of a sequence.

The selector is the `f` that selects the formula in the generated function; a formula without sequence dependencies has
the empty selector.
"""

lookupOperator: dict[str, str] = {
	'Add': 'add', 'FloorDiv': 'floordiv', 'Mod': 'mod', 'Mult': 'mul', 'Pow': 'pow', 'Sub': 'sub', 'USub': 'neg',
}

def _addTerm(ast_expr: ast.expr, term: Expr) -> ast.expr:
	"""Append a symbolic term to an AST expression with its sign made explicit.

	(AI generated docstring)

	Parameters
	----------
	ast_expr : ast.expr
		The expression representing the accumulated sum.
	term : Expr
		The next term, accepted by `make_ast_exprInteger`. A term with an extractable
		minus sign is represented as subtraction of the negated term.

	Returns
	-------
	ast_expr : ast.expr
		A new addition or subtraction expression containing the supplied `ast_expr`.
	"""
	if term.could_extract_minus_sign():
		ast_expr = Make.Sub.join([ast_expr, make_ast_exprInteger(-term)])
	else:
		ast_expr = Make.Add.join([ast_expr, make_ast_exprInteger(term)])
	return ast_expr

def _identifySolutions(boxOfSolutions: list[tuple[OEISid, Expr, Boolean]]) -> tuple[形Solution, ...]:
	return tuple(zip(makeBoxOf_f(boxOfSolutions), map(itemgetter(1), boxOfSolutions), map(itemgetter(2), boxOfSolutions), strict=True))

def _makeFraction(expression: Expr) -> tuple[Expr, Expr]:
	"""Combine a symbolic expression into a numerator and denominator.

	(AI generated docstring)

	Parameters
	----------
	expression : Expr
		An expression whose terms can be combined over a common denominator.

	Returns
	-------
	numerator, denominator : tuple[Expr, Expr]
		Expressions whose quotient equals `expression`. If the denominator has a negative
		constant additive term, both signs are reversed. This convention does not imply
		that a symbolic denominator is positive throughout its domain.
	"""
	numerator, denominator = fraction(together(expression))
	if denominator.as_coeff_Add()[0] < 0:
		numerator, denominator = -numerator, -denominator
	return numerator, denominator

def _makeKeywordStrict(boxOfIterables: list[ast.Call]) -> list[ast.keyword]:
	"""I use this function to declare whether the iterables of a generated `map` or `zip` must have equal lengths.

	Every iterable from `_makeMapInteger` is finite, with the length of the range of `k`, except `repeat(...)`.
	"""
	listKeyword: list[ast.keyword] = []
	if 1 < len(boxOfIterables):
		listKeyword.append(Make.keyword('strict', Make.Constant(not any(map(IfThis.isCallIdentifier('repeat'), boxOfIterables)))))
	return listKeyword

def _makeMapInteger(ast_expr: ast.expr, k: Symbol, astCallRange: ast.Call) -> ast.Call:
	if IfThis.isNameIdentifier(k.name)(ast_expr):
		astCall: ast.Call = astCallRange
	elif NodeTourist(IfThis.isNameIdentifier(k.name), Then.extractIt).captureLastMatch(ast_expr) is None:
		astCall = Make.Call(Make.Name('repeat'), [ast_expr])
	elif Be.BinOp(ast_expr):
		boxOfIterables: list[ast.Call] = list(map(_makeMapInteger, [ast_expr.left, ast_expr.right], repeat(k), repeat(astCallRange)))
		astCall = Make.Call(Make.Name('map'), [Make.Name(lookupOperator[type(ast_expr.op).__name__]), *boxOfIterables]
			, _makeKeywordStrict(boxOfIterables))
	elif Be.UnaryOp(ast_expr):
		astCall = Make.Call(Make.Name('map'), [Make.Name(lookupOperator[type(ast_expr.op).__name__])
			, _makeMapInteger(ast_expr.operand, k, astCallRange)])
	elif Be.Subscript(ast_expr):
		boxOfIterables = list(map(_makeMapInteger, [ast_expr.value, ast_expr.slice], repeat(k), repeat(astCallRange)))
		astCall = Make.Call(Make.Name('map'), [Make.Name('getitem'), *boxOfIterables], _makeKeywordStrict(boxOfIterables))
	elif Be.Call(ast_expr):
		boxOfIterables = list(map(_makeMapInteger, ast_expr.args, repeat(k), repeat(astCallRange)))
		astCall = Make.Call(Make.Name('map'), [ast_expr.func, *boxOfIterables], _makeKeywordStrict(boxOfIterables))
	elif Be.Tuple(ast_expr):
		boxOfIterables = list(map(_makeMapInteger, ast_expr.elts, repeat(k), repeat(astCallRange)))
		astCall = Make.Call(Make.Name('zip'), boxOfIterables, _makeKeywordStrict(boxOfIterables))
	else:
		astCall = Make.Call(Make.Name('map'), [Make.Lambda(Make.arguments(list_arg=[Make.arg(k.name)]), ast_expr), astCallRange])
	return astCall

def _makeMatch_case(oeisID: OEISid, boxOfDefault: tuple[形Solution, ...], solution: 形Solution) -> ast.match_case:
	"""Build the case of a selector that is not the default.

	(AI generated docstring)

	Parameters
	----------
	oeisID : OEISid
		The sequence to compute.
	boxOfDefault : tuple[形Solution, ...]
		The default solutions, which compute the indices at which the formula of `solution` does not apply.
	solution : 形Solution
		The selector to match, the formula, and the condition under which the formula applies.

	Returns
	-------
	astMatch_case : ast.match_case
		A case matching the selector without a guard. Formula conditions appear inside the case body.
	"""
	return Make.match_case(Make.MatchValue(Make.Constant(solution[0]))
		, body=[_make_ast_stmtSolutions(oeisID, coverIndices(oeisID, (solution, *boxOfDefault)))])

def _make_ast_stmtSolution(ast_stmt: ast.stmt, solution: 形Solution) -> ast.stmt:
	"""Build a statement that assigns the value of a formula to `countTotal`.

	(AI generated docstring)

	Parameters
	----------
	ast_stmt : ast.stmt
		The statement to execute when the condition of `solution` is false.
	solution : 形Solution
		The formula and the condition under which it applies. `true` applies unconditionally. For a `Piecewise`
		formula, earlier branches retain their conditions, and the last expression supplies the default result.

	Returns
	-------
	ast_stmtFormula : ast.stmt
		The assignment, inside each condition that it needs.
	"""
	_f, expression, condition = solution
	boxOfBranches: list[tuple[Expr, Boolean]] = []
	if isinstance(expression, Piecewise):
		*boxOfBranches, branchLast = map(attrgetter('expr', 'cond'), expression.args)
		expression = branchLast[0]
	ast_stmtFormula: ast.stmt = Make.Assign([Make.Name('countTotal', Make.Store())], make_ast_exprInteger(expression))
	ast_stmtFormula = reduce(_make_astIf, reversed(boxOfBranches), ast_stmtFormula)
	if condition != true:
		ast_stmtFormula = Make.If(make_ast_exprInteger(condition), [ast_stmtFormula], [ast_stmt])
	return ast_stmtFormula

def _make_ast_stmtSolutions(oeisID: OEISid, boxOfSolutions: tuple[形Solution, ...]) -> ast.stmt:
	"""Build a statement that computes `countTotal` from the first applicable solution.

	(AI generated docstring)

	Parameters
	----------
	oeisID : OEISid
		The sequence to compute.
	boxOfSolutions : tuple[形Solution, ...]
		Solutions of `oeisID` in order of precedence, as from `coverIndices`.

	Returns
	-------
	ast_stmt : ast.stmt
		The conditional assignments. If the solutions apply at every stored index, the last solution needs no
		condition. Otherwise, the remaining indices read the stored value.
	"""
	ast_stmtLast: ast.stmt = Make.Assign([Make.Name('countTotal', Make.Store())]
		, Make.Subscript(Make.Call(Make.Name('getValuesKnown'), [Make.Constant(oeisID)]), Make.Name('n')))
	boxOfConditional: list[形Solution] = list(boxOfSolutions)
	if not getIndicesUncovered(oeisID, boxOfSolutions):
		f, expression, _condition = boxOfConditional.pop()
		ast_stmtLast = _make_ast_stmtSolution(ast_stmtLast, (f, expression, true))
	return reduce(_make_ast_stmtSolution, reversed(boxOfConditional), ast_stmtLast)

def _makeCallCounter(astCall: ast.Call) -> ast.Call:
	return Make.Call(Make.Name('oeisIDfor_n'), [Make.Constant(raiseIfNone(NodeTourist(Be.Name, DOT.id).captureLastMatch(astCall.func))), *astCall.args])

def _make_astIf(ast_stmt: ast.stmt, branch: tuple[Expr, Boolean]) -> ast.If:
	"""Build a conditional assignment to the generated result `countTotal`.

	(AI generated docstring)

	Parameters
	----------
	ast_stmt : ast.stmt
		The statement to execute when the branch condition is false.
	branch : tuple[Expr, Boolean]
		A formula and its applicability condition, both accepted by
		`make_ast_exprInteger`.

	Returns
	-------
	astIf : ast.If
		A statement that assigns the formula value to `countTotal` when the condition
		holds and otherwise executes `ast_stmt`.
	"""
	expression, condition = branch
	return Make.If(make_ast_exprInteger(condition)
		, [Make.Assign([Make.Name('countTotal', Make.Store())], make_ast_exprInteger(expression))]
		, [ast_stmt])

def make_ast_exprInteger(expression: Basic) -> ast.expr:
	"""Represent an integer-valued formula or condition as a Python AST expression.

	(AI generated docstring)

	Parameters
	----------
	expression : Basic
		A symbolic formula or condition built from integers, symbols, arithmetic,
		factorials, finite single-index sums, equality and order comparisons,
		conjunctions, `true`, and named function calls. Sum bounds must be integers.

	Returns
	-------
	ast_expr : ast.expr
		The corresponding Python expression. Quotients within additions and products use
		floor division, and square roots use `isqrt`; the formula's intended domain
		must make these integer operations appropriate. Summation bounds are inclusive.
		The evaluation namespace must supply symbol names, named functions, `factorial`,
		and `isqrt` as needed. Constructing the AST does not evaluate the formula.

	See Also
	--------
	`makeIngredientsOEISid`
		Package a sequence formula in a function with its import dependencies.
	"""
	match expression:
		case BooleanTrue():
			ast_expr: ast.expr = Make.Constant(value=True)
		case Integer():
			ast_expr = Make.Constant(int(expression))
		case Symbol():
			ast_expr = Make.Name(expression.name)
		case Add() | Mul() if (quotient := _makeFraction(expression))[1] != 1:
			ast_expr = Make.FloorDiv.join(list(map(make_ast_exprInteger, quotient)))
		case Add():
			termFirst, *boxOfTerms = sorted(expression.as_ordered_terms(), key=methodcaller('could_extract_minus_sign'))
			ast_expr = reduce(_addTerm, boxOfTerms, make_ast_exprInteger(termFirst))
		case Mul() if expression.could_extract_minus_sign():
			ast_expr = Make.UnaryOp(Make.USub(), make_ast_exprInteger(-expression))
		case Mul() if expression.has(Mod) and expression.has(*map(settingsOEIS.lookupSymbolic.__getitem__, boxOfOEISidTriangle)):
			coefficient: Expr = Mul(*filterfalse(methodcaller('has', *map(settingsOEIS.lookupSymbolic.__getitem__, boxOfOEISidTriangle))
				, expression.args))
			ast_expr = Make.And.join([make_ast_exprInteger(coefficient)
				, Make.Mult.join(list(map(make_ast_exprInteger, expression.as_ordered_factors())))])
		case Mul():
			ast_expr = Make.Mult.join(list(map(make_ast_exprInteger, expression.as_ordered_factors())))
		case Pow() if expression.exp == Rational(1, 2):
			ast_expr = Make.Call(Make.Name('isqrt'), [make_ast_exprInteger(expression.base)])
		case Pow():
			ast_expr = Make.Pow.join([make_ast_exprInteger(expression.base), make_ast_exprInteger(expression.exp)])
		case Mod():
			ast_expr = Make.Mod.join(list(map(make_ast_exprInteger, expression.args)))
		case factorial():
			ast_expr = Make.Call(Make.Name('factorial'), [make_ast_exprInteger(expression.args[0])])
		case floor():
			ast_expr = Make.FloorDiv.join(list(map(make_ast_exprInteger, _makeFraction(expression.args[0]))))
		case ceiling():
			numerator, denominator = _makeFraction(expression.args[0])
			ast_expr = Make.UnaryOp(Make.USub(), Make.FloorDiv.join([
				make_ast_exprInteger(-numerator), make_ast_exprInteger(denominator)]))
		case Sum():
			k, lowerBound, upperBound = expression.limits[0]
			boxOfBounds: list[ast.expr] = [make_ast_exprInteger(upperBound + 1)]
			if lowerBound != 0:
				boxOfBounds.insert(0, make_ast_exprInteger(lowerBound))
			ast_expr = Make.Call(Make.Name('sum'), [_makeMapInteger(make_ast_exprInteger(expression.function), k
				, Make.Call(Make.Name('range'), boxOfBounds))])
		case Equality():
			ast_expr = Make.Compare(make_ast_exprInteger(expression.lhs), [Make.Eq()], [make_ast_exprInteger(expression.rhs)])
		case GreaterThan():
			ast_expr = Make.Compare(make_ast_exprInteger(expression.rhs), [Make.LtE()], [make_ast_exprInteger(expression.lhs)])
		case LessThan():
			ast_expr = Make.Compare(make_ast_exprInteger(expression.lhs), [Make.LtE()], [make_ast_exprInteger(expression.rhs)])
		case StrictGreaterThan():
			ast_expr = Make.Compare(make_ast_exprInteger(expression.rhs), [Make.Lt()], [make_ast_exprInteger(expression.lhs)])
		case StrictLessThan():
			ast_expr = Make.Compare(make_ast_exprInteger(expression.lhs), [Make.Lt()], [make_ast_exprInteger(expression.rhs)])
		case And():
			ast_expr = Make.And.join(list(map(make_ast_exprInteger, expression.args)))
		case AppliedUndef() if len(expression.args) == 2 and expression.func in tuple(map(settingsOEIS.lookupSymbolic.__getitem__, boxOfOEISidTriangle)):
			ast_expr = Make.Subscript(Make.Call(Make.Name('getTriangleCells'), [Make.Constant(settingsOEIS.lookupOEISid[expression.func])])
				, Make.Tuple(list(map(make_ast_exprInteger, expression.args))))
		case _:
			ast_expr = Make.Call(Make.Name(expression.func.__name__), list(map(make_ast_exprInteger, expression.args)))

	return ast_expr

def makeBoxOf_f(boxOfSolutions: Sequence[tuple[OEISid, Expr, Boolean]]) -> tuple[str, ...]:
	"""Make a distinct selector for each formula that depends on other sequences.

	(AI generated docstring)

	The selector of a formula is `make_f` of the formula. When several formulas of one sequence have the same
	dependencies, the first formula keeps the selector, and each later formula appends its ordinal, as in
	`'A331499'`, `'A331499_2'`, and `'A331499_3'`. Each formula is therefore selectable and testable.

	Parameters
	----------
	boxOfSolutions : Sequence[tuple[OEISid, Expr, Boolean]]
		Solutions for one sequence, in order of precedence.

	Returns
	-------
	boxOf_f : tuple[str, ...]
		Selector of each solution, in the order of `boxOfSolutions`. A formula without sequence dependencies has
		the empty selector.
	"""
	boxOf_fShared: tuple[str, ...] = tuple(map(compose(make_f, itemgetter(1)), boxOfSolutions))
	boxOf_f: list[str] = []
	次Solution: int = 0
	while 次Solution < len(boxOf_fShared):
		f: str = boxOf_fShared[次Solution]
		ordinal: int = boxOf_fShared[:次Solution].count(f) + 1
		if f and 1 < ordinal:
			f = f'{f}_{ordinal}'
		boxOf_f.append(f)
		次Solution += 1
	return tuple(boxOf_f)

def makeIngredientsOEISid(lookupDefault: dict[OEISid, tuple[形Solution, ...]], oeisID: OEISid, boxOfSolutions: tuple[形Solution, ...]
	) -> IngredientsFunction:
	"""Build a sequence function with selectable formulas and its import dependencies.

	(AI generated docstring)

	Parameters
	----------
	lookupDefault : dict[OEISid, tuple[形Solution, ...]]
		The default solutions of each sequence, as from `makeLookupDefault`.
	oeisID : OEISid
		The sequence to compute and the name of the generated function. Sequence metadata
		supplies the generated documentation.
	boxOfSolutions : tuple[形Solution, ...]
		Solutions for `oeisID`, each containing a selector, a formula, and its
		applicability condition. Order determines precedence when conditions overlap.
		Formulas must be accepted by `make_ast_exprInteger`.

	Returns
	-------
	ingredientsFunction : IngredientsFunction
		A function definition with parameters `n` and `f=None`, an integer return
		annotation, generated documentation, and its import dependencies. Each nonempty
		selector selects its formula. The last case has the default formula, and its pattern
		matches the selector of that formula and every other value. An inapplicable selected
		formula uses the default formulas. A formula reads another sequence that has a
		counting algorithm from `oeisIDfor_n`; no function passes its own ID to `oeisIDfor_n`.
		Constructing the definition does not compute terms.

	See Also
	--------
	`makeByFormula`
		Write the module of the functions that compute each sequence from its formulas.
	"""
	boxOfSolutionsSelector: tuple[形Solution, ...] = tuple(filter(itemgetter(0), boxOfSolutions))
	boxOf_fFormula: tuple[str, ...] = tuple(map(itemgetter(0), boxOfSolutionsSelector))
	ast_exprAnnotation: ast.expr = Make.Name('LiteralString')
	if boxOf_fFormula:
		if len(boxOf_fFormula) == 1:
			ast_expr: ast.expr = Make.Constant(boxOf_fFormula[0])
		else:
			ast_expr = Make.Tuple(list(map(Make.Constant, boxOf_fFormula)))
		astSubscript: ast.Subscript = Make.Subscript(Make.Name('Literal'), ast_expr)
		ast_exprAnnotation = Make.BitOr.join([astSubscript, ast_exprAnnotation])
	metadata: MetadataOEISid = getMetadata(oeisID)
	boxOfDefault: tuple[形Solution, ...] = lookupDefault[oeisID]
	fDefault: str = boxOfDefault[0][0]
	astPattern: ast.pattern = Make.MatchAs()
	descriptionDefault: str = 'a formula of `n` alone'
	if fDefault:
		astPattern = Make.MatchOr([Make.MatchValue(Make.Constant(fDefault)), astPattern])
		descriptionDefault = f"`'{fDefault}'`"

	docstring: str = f"""
	Compute {oeisID}(n) as a function of {' or '.join(boxOf_fFormula) or 'n'}.

	*The On-Line Encyclopedia of Integer Sequences* (OEIS) description of {oeisID} is
	"{metadata['description']}".

	I wish my template for these docstrings were better. Will you help me improve the template or
	template system?

	The domain of {oeisID} starts at {metadata['offset']}, therefore for values of `n` < {metadata['offset']},
	a(n) is undefined. The smallest value of n for which a(n) has not yet been computed is {metadata['valueUnknown']}.

	Parameters
	----------
	n : int
		Index (n-dex) for a(n) in the sequence of values. "n" (lower case) and "a(n)" are conventions in mathematics.
	f : str | None = None
		The sequences from which to compute a(n). Any other value selects {descriptionDefault}.

	Returns
	-------
	a(n) : int
		{metadata['description']}

	Would You Like to Know More?
	----------------------------
	OEIS : webpage
		https://oeis.org/{oeisID}
	"""

	ingredientsFunction: IngredientsFunction = IngredientsFunction(Make.FunctionDef(oeisID
		, Make.arguments(list_arg=[Make.arg('n', Make.Name('int'))
			, Make.arg('f', Make.BitOr.join([ast_exprAnnotation, Make.Constant(None)]))], defaults=[Make.Constant(None)])
		, body=[Make.Expr(Make.Constant(docstring)), Make.AnnAssign(Make.Name('countTotal', Make.Store()), Make.Name('int'))
			, Make.Match(Make.Name('f'), [*map(partial(_makeMatch_case, oeisID, boxOfDefault)
					, filterfalse(compose(fDefault.__eq__, itemgetter(0)), boxOfSolutionsSelector))
				, Make.match_case(astPattern, body=[_make_ast_stmtSolutions(oeisID, boxOfDefault)])])
			, Make.Return(Make.Name('countTotal'))]
		, returns=Make.Name('int')))
	NodeChanger(Be.Call.funcIs(Be.Name.idIs(frozenset(settingsOEIS.boxOfIDsCounting).difference((oeisID,)).__contains__))
		, _makeCallCounter).visit(ingredientsFunction.astFunctionDef)
	ingredientsFunction.imports.addImportFrom_asStr('__future__', 'annotations')
	ingredientsFunction.imports.addImportFrom_asStr('mapFolding.oeis', 'oeisIDfor_n')
	ingredientsFunction.imports.addImportFrom_asStr('mapFolding.oeis', 'getTriangleCells')
	ingredientsFunction.imports.addImportFrom_asStr('mapFolding.oeis', 'getValuesKnown')
	ingredientsFunction.imports.addImportFrom_asStr('itertools', 'repeat')
	ingredientsFunction.imports.addImportFrom_asStr('math', 'factorial')
	ingredientsFunction.imports.addImportFrom_asStr('math', 'isqrt')
	ingredientsFunction.imports.addImportFrom_asStr('operator', 'add')
	ingredientsFunction.imports.addImportFrom_asStr('operator', 'floordiv')
	ingredientsFunction.imports.addImportFrom_asStr('operator', 'getitem')
	ingredientsFunction.imports.addImportFrom_asStr('operator', 'mod')
	ingredientsFunction.imports.addImportFrom_asStr('operator', 'mul')
	ingredientsFunction.imports.addImportFrom_asStr('operator', 'neg')
	ingredientsFunction.imports.addImportFrom_asStr('operator', 'sub')
	ingredientsFunction.imports.addImportFrom_asStr('typing', 'Literal')
	ingredientsFunction.imports.addImportFrom_asStr('typing', 'LiteralString')
	return ingredientsFunction

def makeLookupSolutions() -> dict[OEISid, tuple[形Solution, ...]]:
	"""Solve every relation for each sequence, and identify each solution of a sequence by its selector.

	(AI generated docstring)

	Returns
	-------
	lookupSolutions : dict[OEISid, tuple[形Solution, ...]]
		The solutions of each sequence in order of precedence, with the sequences in order of OEIS ID. The selectors
		come from `makeBoxOf_f`.

	See Also
	--------
	`mapFolding.oeis.makeSolutionsSymbolic`
		Obtain the sequence formulas and their applicability conditions.
	"""
	return mapValue(_identifySolutions, dict(sorted(toolz_groupby(itemgetter(0), makeSolutionsSymbolic()).items())))

def makeByFormula(lookupSolutions: dict[OEISid, tuple[形Solution, ...]], identifiers: Default | None = None
	, **override: Unpack[DefaultOverride]) -> PurePath:
	"""Write the module of the functions that compute each sequence from its formulas.

	(AI generated docstring)

	Parameters
	----------
	lookupSolutions : dict[OEISid, tuple[形Solution, ...]]
		The identified solutions of each sequence, as from `makeLookupSolutions`. The generated functions follow the
		order of the sequences.
	identifiers : Default | None = None
		Identifier and output defaults; a falsy value selects `mapFolding.kitAST.theSSOT.defaultOEIS`.
	**override : Unpack[DefaultOverride]
		`名Module` and `logicalPathInfix` precede `identifiers['module']['byFormula']` and
		`identifiers['logicalPath']['byFormula']`; `mapFolding.kitAST.toDisk` reads the other output overrides.

	Returns
	-------
	pathFilename : PurePath
		The path of the written module.
	"""
	identifiers = identifiers or defaultOEIS
	logicalPathInfix: identifierDotAttribute = override.get('logicalPathInfix') or identifiers['logicalPath']['byFormula']
	名Module: str = override.get('名Module') or identifiers['module']['byFormula']
	ingredientsModule = IngredientsModule(list(starmap(partial(makeIngredientsOEISid, makeLookupDefault(lookupSolutions))
		, lookupSolutions.items())))
	return toDisk(ingredientsModule, identifiers, {**override, 'logicalPathInfix': logicalPathInfix}, 名Module)

def make_f(expression: Basic) -> str:
	"""Describe a formula's sequence dependencies for use as a selector.

	(AI generated docstring)

	Parameters
	----------
	expression : Basic
		A formula whose undefined function calls represent sequences registered in
		`settingsOEIS.lookupOEISid`.

	Returns
	-------
	f : str
		The distinct OEIS IDs in sorted order, joined with commas and a final `and`.
		A single dependency produces its OEIS ID alone. A formula without sequence
		dependencies produces an empty string.
	"""
	boxOfOEISid: list[str] = sorted(set(map(settingsOEIS.lookupOEISid.__getitem__, map(attrgetter('func'), expression.atoms(AppliedUndef)))))
	match boxOfOEISid:
		case []:
			f: str = ''
		case [oeisID]:
			f = oeisID
		case [oeisID, oeisIDLast]:
			f = f'{oeisID} and {oeisIDLast}'
		case _:
			f = f"{', '.join(boxOfOEISid[:-1])}, and {boxOfOEISid[-1]}"
	return f
