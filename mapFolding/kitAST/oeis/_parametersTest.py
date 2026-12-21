"""Select the parameters of the tests of the OEIS formulas and of the triangle relations.

(AI generated docstring)

The parameters come from the same symbolic relations that generate `mapFolding.oeis.byFormula`. Every value that a
test reads is stored, and `makeReferences` lists those values for the samples module.

Contents
--------
Functions
	callIndexInteger吗
		Check whether a symbolic sequence call has an integer first argument.
	callTriangle吗
		Check whether a symbolic call names a registered triangle.
	formulaApplies吗
		Check whether a formula's condition holds at an index.
	formulaBounded吗
		Check a formula test and its dependencies against the test selection limits.
	formulaTriangle吗
		Check whether a symbolic expression contains a registered triangle.
	getReference
		Obtain the sequence ID and integer index from a symbolic call.
	identifyRelations
		Give each relation of the same sequences a numbered identifier.
	instantiateRelation
		Instantiate a relation where every required sequence value is stored.
	makeIdentifier_f
		Make the formula selector's contribution to a pytest parameter ID.
	makeParameterFormula
		Make a formula test parameter from a symbolic sequence call.
	makeParameterRelation
		Make a relation test parameter from an instance of the relation.
	makeParametersFormula
		Select the formula selectors and indices whose evaluation the test settings bound.
	makeParametersFormulaSequence
		Collect candidate formula tests for one sequence.
	makeParametersFormulaTriangle
		Collect candidate tests for a formula that reads a triangle.
	makeParametersRelation
		Instantiate each triangle relation at every index whose sequence values are stored.
	makeReferences
		Collect the sequence values that the generated tests read.
	makeReferencesRelation
		Collect the sequence references from both sides of a relation test.
	relationTriangle吗
		Check whether a symbolic relation is an equality containing a registered triangle.
	selectFormula
		Select the first applicable formula and substitute its index.
	sumBounded吗
		Check the length of a sum's first index range against the configured limit.

Types
	形ParameterFormula
		Sequence ID, index, and formula selector of a formula test.
	形ParameterRelation
		Relation identifier, index, right side, and left side of a relation test.
	形Reference
		Sequence ID and b-file index of a stored value.

Test settings
	boxOfIndicesLarge
		Additional sequence indices considered alongside the initial indices.
	countCallsMaximum
		Maximum number of formula requests examined for one candidate test.
	countIndicesFirst
		Number of candidate indices beginning at each sequence's offset.
	lengthSumMaximum
		Maximum accepted length of a sum's first index range.
	nCountedMaximum
		Maximum fallback index for counting sequences, apart from their offset.
	nDerivedMaximum
		Maximum fallback index for other sequences, apart from their offset.
"""

from __future__ import annotations

from collections import deque
from functools import partial
from humpy_cytoolz import compose_left, first, groupby as toolz_groupby, unique
from hunterMakesPy import raiseIfNone
from itertools import chain, count, filterfalse, product as CartesianProduct, repeat, starmap
from mapFolding.kitAST.oeis._byFormula import make_f
from mapFolding.oeis import (
	boxOfOEISidTriangle, boxOfRelations, callStored吗, getMetadata, getOEISid, getValuesKnown, makeIndicesCall, makeInstancesRelation,
	makeTermLast, settingsOEIS)
from operator import eq, itemgetter
from sympy import Equality, Expr, Integer, oo, Range, Sum, true
from sympy.core.function import AppliedUndef
from tqdm.auto import tqdm
from typing import TYPE_CHECKING
import re as regex

if TYPE_CHECKING:
	from collections.abc import Iterator
	from mapFolding.kitAST.oeis._byFormula import 形Solution
	from mapFolding.oeis import OEISid, 形Relation
	from sympy import Basic

type 形ParameterFormula = tuple[OEISid, int, str | None]
"""Sequence ID, index, and formula selector of a formula test; the selector `None` selects no formula."""

type 形ParameterRelation = tuple[str, int, Expr, Expr]
"""Relation identifier, index, right side, and left side of a relation test, each triangle cell by its b-file index."""

type 形Reference = tuple[OEISid, int]
"""Sequence ID and b-file index of a stored value."""

countIndicesFirst: int = 8
boxOfIndicesLarge: tuple[int, ...] = (31, 129, 300)
countCallsMaximum: int = 256
lengthSumMaximum: int = 32
nCountedMaximum: int = 7
nDerivedMaximum: int = 4

def formulaApplies吗(n: int, solution: 形Solution) -> bool:
	"""Check whether a formula's applicability condition holds at `n`.

	(AI generated docstring)

	Parameters
	----------
	n : int
		Sequence index to substitute for `settingsOEIS.n` in the condition.
	solution : 形Solution
		Selector, formula, and applicability condition.

	Returns
	-------
	applies : bool
		Whether the substituted condition is SymPy's `true`.
	"""
	_f, _formula, condition = solution
	return condition.xreplace({settingsOEIS.n: Integer(n)}) is true

def formulaTriangle吗(formula: Basic) -> bool:
	"""Check whether a symbolic expression contains a registered triangle function.

	(AI generated docstring)

	Parameters
	----------
	formula : Basic
		Symbolic expression or relation to inspect.

	Returns
	-------
	containsTriangle : bool
		Whether any function registered in `boxOfOEISidTriangle` occurs in `formula`.
	"""
	return formula.has(*map(settingsOEIS.lookupSymbolic.__getitem__, boxOfOEISidTriangle))

def callTriangle吗(call: AppliedUndef) -> bool:
	"""Check whether a symbolic call names a registered OEIS triangle.

	(AI generated docstring)

	Parameters
	----------
	call : AppliedUndef
		Call to a sequence function registered in `settingsOEIS.lookupID`.

	Returns
	-------
	triangle : bool
		Whether the sequence ID belongs to `boxOfOEISidTriangle`, regardless of the arguments.
	"""
	return getOEISid(call) in boxOfOEISidTriangle

def callIndexInteger吗(call: AppliedUndef) -> bool:
	"""Check whether a symbolic sequence call has an integer first argument.

	(AI generated docstring)

	Parameters
	----------
	call : AppliedUndef
		Symbolic call with at least one argument.

	Returns
	-------
	indexInteger : bool
		Whether the first argument is a SymPy `Integer`. Other arguments are not checked.
	"""
	return isinstance(call.args[0], Integer)

def sumBounded吗(summation: Sum) -> bool:
	"""Check whether a sum's first index range satisfies `lengthSumMaximum`.

	(AI generated docstring)

	Parameters
	----------
	summation : Sum
		Symbolic sum whose first limit supplies an index, a lower bound, and an upper bound.

	Returns
	-------
	bounded : bool
		Whether upper minus lower plus one is an integer no greater than `lengthSumMaximum`.
		Additional index ranges and the summand's cost are not checked.
	"""
	_k, lower, upper = summation.limits[0]
	length = upper - lower + 1
	return length.is_Integer is True and bool(length <= lengthSumMaximum)

def selectFormula(n: int, f: str | None, boxOfSolutions: tuple[形Solution, ...]) -> Expr | None:
	"""Select the first applicable formula and substitute the sequence index.

	(AI generated docstring)

	Parameters
	----------
	n : int
		Sequence index at which the formula must apply.
	f : str | None
		Formula selector. Matching formulas take precedence over formulas with an empty selector. `None` considers only
		formulas with an empty selector.
	boxOfSolutions : tuple[形Solution, ...]
		Solutions for one sequence, in precedence order, each containing the selector, formula, and applicability
		condition.

	Returns
	-------
	expression : Expr | None
		First applicable formula with `settingsOEIS.n` replaced by `n`, or `None` when no
		candidate applies. Sequence calls and sums remain symbolic.
	"""
	boxOfCandidates: Iterator[形Solution] = chain(filter(compose_left(itemgetter(0), partial(eq, f)), boxOfSolutions)
		, filter(compose_left(itemgetter(0), partial(eq, '')), boxOfSolutions))
	solution: 形Solution | None = next(filter(partial(formulaApplies吗, n), boxOfCandidates), None)
	expression: Expr | None = None
	if solution is not None:
		_f, formula, _condition = solution
		expression = formula.xreplace({settingsOEIS.n: Integer(n)})
	return expression

def formulaBounded吗(lookupSolutions: dict[OEISid, tuple[形Solution, ...]], parameter: 形ParameterFormula) -> bool:
	"""Check a formula test and its dependencies against the test selection limits.

	(AI generated docstring)

	Every requested index must be at least its sequence's offset. A request without an applicable
	formula must satisfy `nCountedMaximum` for counting sequences or `nDerivedMaximum` for
	other sequences; the sequence's offset is always allowed. Sums must satisfy
	`sumBounded吗`, and at most `countCallsMaximum` requests may be examined.

	A formula containing a triangle requires stored values for every call after sum evaluation.
	Other formulas require integer first arguments. Non-triangle dependencies are checked
	with selector `None`. These checks select test parameters without computing sequence counts.

	Parameters
	----------
	lookupSolutions : dict[OEISid, tuple[形Solution, ...]]
		Ordered symbolic solutions for every sequence reached by the candidate test.
	parameter : 形ParameterFormula
		Sequence ID, index, and formula selector of the candidate test.

	Returns
	-------
	bounded : bool
		Whether every request satisfies the limits and no dependency remains unchecked.
	"""
	boxOfPending: deque[形ParameterFormula] = deque((parameter,))
	countCalls: int = 0
	bounded: bool = True
	while bounded and boxOfPending and countCalls < countCallsMaximum:
		oeisID, n, f = boxOfPending.popleft()
		countCalls += 1
		bounded = getMetadata(oeisID)['offset'] <= n
		if bounded:
			expression: Expr | None = selectFormula(n, f, lookupSolutions[oeisID])
			if expression is None:
				limit: int = nDerivedMaximum
				if oeisID in settingsOEIS.boxOfIDsCounting:
					limit = nCountedMaximum
				bounded = n <= limit or n == getMetadata(oeisID)['offset']
			else:
				bounded = all(map(sumBounded吗, expression.atoms(Sum)))
				if bounded:
					boxOfCalls: set[AppliedUndef] = expression.doit().atoms(AppliedUndef)
					if formulaTriangle吗(expression):
						bounded = all(map(callStored吗, boxOfCalls))
					else:
						bounded = all(map(callIndexInteger吗, boxOfCalls))
					if bounded:
						boxOfPending.extend(map(makeParameterFormula, filterfalse(callTriangle吗, boxOfCalls)))
	return bounded and not boxOfPending

def makeParameterFormula(call: AppliedUndef) -> 形ParameterFormula:
	"""Make a formula test parameter for a symbolic call with the default selector.

	(AI generated docstring)

	Parameters
	----------
	call : AppliedUndef
		Registered sequence call with exactly one SymPy `Integer` argument.

	Returns
	-------
	parameter : 形ParameterFormula
		Sequence ID, integer index, and selector `None`.
	"""
	return (*getReference(call), None)

def makeParametersFormulaTriangle(oeisID: OEISid, solution: 形Solution) -> Iterator[形ParameterFormula]:
	"""Collect candidate tests for a formula that reads registered triangles.

	(AI generated docstring)

	Candidate indices come from the stored triangle rows referenced by the formula. The
	formula's final summand supplies the row index for a sum. A candidate must have a stored
	value for the result sequence and satisfy the formula's applicability condition.

	Parameters
	----------
	oeisID : OEISid
		Result sequence of the formula.
	solution : 形Solution
		Selector to attach to each candidate test, formula containing triangle calls, and applicability condition.

	Returns
	-------
	boxOfParameters : Iterator[形ParameterFormula]
		Sequence ID, index, and selector for each candidate, ordered by increasing index. Candidates
		still require the dependency and computation checks in `formulaBounded吗`.
	"""
	f, formula, _condition = solution
	boxOfIndices: frozenset[int] = frozenset[int]().union(*map(partial(makeIndicesCall, Range(getMetadata(oeisID)['offset'], oo))
		, filter(callTriangle吗, formula.replace(Sum, makeTermLast).atoms(AppliedUndef))))
	boxOfStored: Iterator[int] = filter(partial(formulaApplies吗, solution=solution), sorted(boxOfIndices.intersection(getValuesKnown(oeisID))))
	return CartesianProduct((oeisID,), boxOfStored, (f,))

def makeParametersFormulaSequence(oeisID: OEISid, boxOfSolutions: tuple[形Solution, ...]) -> Iterator[形ParameterFormula]:
	"""Collect candidate formula tests for one OEIS sequence.

	(AI generated docstring)

	Candidates use stored indices among the first `countIndicesFirst` indices from the offset
	and `boxOfIndicesLarge`, paired with each nonempty formula selector and `None`. Formulas
	that read triangles contribute the additional candidates from `makeParametersFormulaTriangle`.

	Parameters
	----------
	oeisID : OEISid
		Sequence whose formulas and stored reference values supply the candidates.
	boxOfSolutions : tuple[形Solution, ...]
		Symbolic solutions for `oeisID`, in precedence order.

	Returns
	-------
	boxOfParameters : Iterator[形ParameterFormula]
		Candidate sequence IDs, indices, and selectors. Candidates can repeat and have not
		been checked by `formulaBounded吗`.
	"""
	offset: int = getMetadata(oeisID)['offset']
	boxOfIndices: tuple[int, ...] = tuple(filter(getValuesKnown(oeisID).__contains__
		, unique((*range(offset, offset + countIndicesFirst), *boxOfIndicesLarge))))
	boxOfSelectors: tuple[str | None, ...] = (*filter(None, map(itemgetter(0), boxOfSolutions)), None)
	return chain(CartesianProduct((oeisID,), boxOfIndices, boxOfSelectors)
		, chain.from_iterable(map(partial(makeParametersFormulaTriangle, oeisID)
			, filter(compose_left(itemgetter(1), formulaTriangle吗), boxOfSolutions))))

def makeParametersFormula(lookupSolutions: dict[OEISid, tuple[形Solution, ...]]) -> tuple[形ParameterFormula, ...]:
	"""Select, for each sequence, the indices and formula selectors whose evaluation the bounds in this module limit.

	(AI generated docstring)

	Each sequence contributes its first `countIndicesFirst` indices and `boxOfIndicesLarge`, crossed with every selector and `None`,
	and each formula that reads a triangle contributes every stored index at which the formula applies.
	"""
	message: str = 'I am selecting formula test parameters'
	with tqdm(lookupSolutions.items(), desc=message, leave=False, unit='sequence') as statusBar:
		boxOfParameters: Iterator[形ParameterFormula] = chain.from_iterable(starmap(makeParametersFormulaSequence, statusBar))
		return tuple(filter(partial(formulaBounded吗, lookupSolutions), unique(boxOfParameters)))

def makeIdentifier_f(f: str | None) -> str:
	"""Make the formula selector's contribution to a pytest parameter ID.

	(AI generated docstring)

	Parameters
	----------
	f : str | None
		Formula selector. `None` and empty text use `'default'`.

	Returns
	-------
	identifier : str
		Selector text with each run of non-word characters replaced by an underscore.
	"""
	return regex.sub(r'\W+', '_', f or 'default')

def relationTriangle吗(relation: 形Relation) -> bool:
	"""Check whether a symbolic relation is an equality containing a registered triangle.

	(AI generated docstring)

	Parameters
	----------
	relation : 形Relation
		Symbolic relation and its index domain.

	Returns
	-------
	triangleEquality : bool
		Whether the relation is a SymPy `Equality` and contains a registered triangle function.
	"""
	equation, _domain = relation
	return isinstance(equation, Equality) and formulaTriangle吗(equation)

def identifyRelations(f: str, boxOfRelationsSequences: list[形Relation]) -> Iterator[tuple[str, 形Relation]]:
	"""Give each relation of the same sequences a numbered identifier.

	(AI generated docstring)

	Parameters
	----------
	f : str
		Description of the shared sequence dependencies, as produced by `make_f`.
	boxOfRelationsSequences : list[形Relation]
		Relations of those sequences, in the order used for numbering.

	Returns
	-------
	boxOfRelationsIdentified : Iterator[tuple[str, 形Relation]]
		Each relation paired with the normalized `f`, an underscore, and its ordinal from one.
		Adding a relation to a different sequence group does not change these identifiers.
	"""
	return zip(map('{}_{}'.format, repeat(makeIdentifier_f(f)), count(1)), boxOfRelationsSequences, strict=False)

def makeParameterRelation(identifierRelation: str, instance: tuple[int, Expr, Expr]) -> 形ParameterRelation:
	"""Make a relation test parameter from an instance of the relation.

	(AI generated docstring)

	Parameters
	----------
	identifierRelation : str
		Identifier shared by the test parameters for the relation.
	instance : tuple[int, Expr, Expr]
		Index, left side, and right side of the instantiated relation.

	Returns
	-------
	parameter : 形ParameterRelation
		Relation identifier, index, right side as the actual value, and left side as the expected value.
	"""
	n, lhs, rhs = instance
	return (identifierRelation, n, rhs, lhs)

def instantiateRelation(identifierRelation: str, relation: 形Relation) -> Iterator[形ParameterRelation]:
	"""Instantiate a relation where every required sequence value is stored.

	(AI generated docstring)

	Parameters
	----------
	identifierRelation : str
		Identifier shared by the test parameters for this relation.
	relation : 形Relation
		Symbolic relation and its index domain. Triangle calls determine candidate indices;
		every sequence call must have a stored value after substitution and evaluation.

	Returns
	-------
	boxOfParameters : Iterator[形ParameterRelation]
		Relation identifier, index, instantiated right side, and instantiated left side, ordered
		by increasing index. A relation without two `Expr` sides of an `Equality` produces no
		parameters. Concrete triangle cells use b-file indices.

	See Also
	--------
	`mapFolding.oeis.makeInstancesRelation`
		Instantiate both sides of an equation at each index whose values are stored.
	"""
	return map(partial(makeParameterRelation, identifierRelation), makeInstancesRelation(relation))

def makeParametersRelation() -> tuple[形ParameterRelation, ...]:
	"""Instantiate each triangle relation in `boxOfRelations` at every index whose sequence values are stored.

	(AI generated docstring)

	Each parameter holds the identifier of the relation, `n`, and the right and left sides of the instantiated relation, with each
	triangle cell represented by its b-file index. The identifier joins the sequences of the relation, as `make_f` describes them,
	with the ordinal of the relation among the relations of those sequences, so that adding a relation of other sequences changes
	no identifier.
	"""
	lookupRelations: dict[str, list[形Relation]] = toolz_groupby(compose_left(first, make_f), filter(relationTriangle吗, boxOfRelations))
	boxOfRelationsIdentified: Iterator[tuple[str, 形Relation]] = chain.from_iterable(starmap(identifyRelations, lookupRelations.items()))
	message: str = 'I am instantiating triangle relations'
	with tqdm(boxOfRelationsIdentified, total=sum(map(len, lookupRelations.values())), desc=message, leave=False, unit='relation') as statusBar:
		return tuple(chain.from_iterable(starmap(instantiateRelation, statusBar)))

def getReference(call: AppliedUndef) -> 形Reference:
	"""Obtain the sequence ID and integer index from a symbolic sequence call.

	(AI generated docstring)

	Parameters
	----------
	call : AppliedUndef
		Call to a registered sequence function with exactly one SymPy `Integer` argument.
		Triangle cells must already be represented by their b-file indices.

	Returns
	-------
	reference : 形Reference
		Sequence ID and Python integer index identifying the required stored value.
	"""
	reference: 形Reference | None = None
	match call.args:
		case (Integer(p=index),):
			reference = (getOEISid(call), index)
		case _:
			pass
	return raiseIfNone(reference)

def makeReferencesRelation(parameter: 形ParameterRelation) -> Iterator[形Reference]:
	"""Collect the stored sequence references needed by both sides of a relation test.

	(AI generated docstring)

	Parameters
	----------
	parameter : 形ParameterRelation
		Relation identifier, index, actual expression, and expected expression. Each sequence
		call must use exactly one concrete integer index, including flattened triangle cells.

	Returns
	-------
	boxOfReferences : Iterator[形Reference]
		Sequence IDs and indices from the distinct calls occurring on either side. Order is
		unspecified; a call shared by both sides contributes one reference.
	"""
	_identifierRelation, _n, actual, expected = parameter
	return map(getReference, actual.atoms(AppliedUndef).union(expected.atoms(AppliedUndef)))

def makeReferences(boxOfParametersFormula: tuple[形ParameterFormula, ...], boxOfParametersRelation: tuple[形ParameterRelation, ...]
	) -> Iterator[形Reference]:
	"""Collect the stored sequence references required by the generated tests.

	(AI generated docstring)

	Parameters
	----------
	boxOfParametersFormula : tuple[形ParameterFormula, ...]
		Sequence IDs, indices, and selectors for formula tests.
	boxOfParametersRelation : tuple[形ParameterRelation, ...]
		Identifiers, indices, and both instantiated sides for relation tests.

	Returns
	-------
	boxOfReferences : Iterator[形Reference]
		Formula tests' expected-value references, followed by references from both sides of
		each relation test. References repeated across test cases are retained.
	"""
	return chain(map(itemgetter(0, 1), boxOfParametersFormula), chain.from_iterable(map(makeReferencesRelation, boxOfParametersRelation)))
