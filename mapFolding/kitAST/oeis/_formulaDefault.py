"""Select the formulas that compute a sequence when no selector applies.

(AI generated docstring)

The functions in `mapFolding.oeis.byFormula` call each other without a selector, so the formulas that they use by
default must not depend on each other in a cycle. A sequence with a counting algorithm ends a chain of dependencies:
another sequence reads its values from `mapFolding.oeis.oeisIDfor_n`. The stored cells of a triangle also end a chain.

Contents
--------
Functions
	coverIndices
		Keep the solutions that apply at an index where no earlier solution applies.
	formulaApplies吗
		Check whether a formula's condition holds at an index.
	formulaTriangle吗
		Check whether a symbolic expression contains a registered triangle.
	getIndicesUncovered
		Find the stored indices at which no solution applies.
	makeLookupDefault
		Select the default solutions of each sequence.
	rankDefault
		Rank the default solutions of a sequence against alternatives.
	selectDefault
		Select the default solutions of one sequence from the sequences that it may read.
"""
from __future__ import annotations

from functools import cache, partial
from humpy_cytoolz import compose_left
from itertools import chain, filterfalse, repeat
from mapFolding.oeis import boxOfOEISidTriangle, getOEISid, getValuesKnown, settingsOEIS
from operator import itemgetter
from sympy import Integer, true
from sympy.core.function import AppliedUndef
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator
	from mapFolding.kitAST.oeis._byFormula import 形Solution
	from mapFolding.oeis import OEISid
	from sympy import Basic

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

@cache
def _getIndicesSolution(oeisID: OEISid, solution: 形Solution) -> frozenset[int]:
	return frozenset(filter(partial(formulaApplies吗, solution=solution), getValuesKnown(oeisID)))

def _getOEISidFormula(solution: 形Solution) -> frozenset[OEISid]:
	_f, formula, _condition = solution
	return frozenset(map(getOEISid, formula.atoms(AppliedUndef)))

def getIndicesUncovered(oeisID: OEISid, boxOfSolutions: Iterable[形Solution]) -> frozenset[int]:
	"""Find the stored indices of a sequence at which no solution applies.

	(AI generated docstring)

	Parameters
	----------
	oeisID : OEISid
		Sequence whose stored values supply the indices.
	boxOfSolutions : Iterable[形Solution]
		Solutions of `oeisID`.

	Returns
	-------
	boxOfIndices : frozenset[int]
		Stored indices that satisfy none of the conditions.
	"""
	return frozenset(getValuesKnown(oeisID)).difference(*map(partial(_getIndicesSolution, oeisID), boxOfSolutions))

def coverIndices(oeisID: OEISid, boxOfSolutions: Iterable[形Solution]) -> tuple[形Solution, ...]:
	"""Keep the solutions that apply at a stored index where no earlier solution applies.

	(AI generated docstring)

	Parameters
	----------
	oeisID : OEISid
		Sequence whose stored values supply the indices.
	boxOfSolutions : Iterable[形Solution]
		Solutions of `oeisID` in order of precedence.

	Returns
	-------
	boxOfCovering : tuple[形Solution, ...]
		The necessary solutions, in the order of `boxOfSolutions`.
	"""
	boxOfRemaining: Iterator[形Solution] = iter(boxOfSolutions)
	boxOfCovering: tuple[形Solution, ...] = ()
	boxOfIndices: frozenset[int] = getIndicesUncovered(oeisID, boxOfCovering)
	while boxOfIndices and (solution := next(boxOfRemaining, None)) is not None:
		if not boxOfIndices.isdisjoint(_getIndicesSolution(oeisID, solution)):
			boxOfCovering = (*boxOfCovering, solution)
			boxOfIndices = getIndicesUncovered(oeisID, boxOfCovering)
	return boxOfCovering

def rankDefault(default: tuple[OEISid, tuple[形Solution, ...]]) -> tuple[int, bool, bool, bool, bool, int]:
	"""Rank the default solutions of a sequence; the least rank is the best.

	(AI generated docstring)

	Parameters
	----------
	default : tuple[OEISid, tuple[形Solution, ...]]
		Sequence ID and its solutions in order of precedence.

	Returns
	-------
	rank : tuple[int, bool, bool, bool, bool, int]
		In order of importance: the count of stored indices without a formula; whether a formula reads a sequence that
		`mapFolding.basecamp.countFolds` counts, which is the slowest counter; whether a formula reads a triangle,
		which has only its stored cells; whether a formula reads earlier values of its own sequence; whether the first
		formula reads another sequence; and the count of formulas.
	"""
	oeisID, boxOfSolutions = default
	boxOfOEISid: frozenset[OEISid] = frozenset().union(*map(_getOEISidFormula, boxOfSolutions))
	return (len(getIndicesUncovered(oeisID, boxOfSolutions))
		, not boxOfOEISid.isdisjoint(settingsOEIS.boxOfIDsMapFolding)
		, not boxOfOEISid.isdisjoint(boxOfOEISidTriangle)
		, oeisID in boxOfOEISid
		, any(map(itemgetter(0), boxOfSolutions[:1]))
		, len(boxOfSolutions))

def selectDefault(lookupSolutions: dict[OEISid, tuple[形Solution, ...]], boxOfOEISidReadable: frozenset[OEISid], oeisID: OEISid
	) -> tuple[OEISid, tuple[形Solution, ...]]:
	"""Select the default solutions of a sequence from the formulas that read only the permitted sequences.

	(AI generated docstring)

	Parameters
	----------
	lookupSolutions : dict[OEISid, tuple[形Solution, ...]]
		The identified solutions of each sequence.
	boxOfOEISidReadable : frozenset[OEISid]
		Sequences that a formula may read. A formula may also read earlier values of `oeisID`.
	oeisID : OEISid
		Sequence to compute.

	Returns
	-------
	default : tuple[OEISid, tuple[形Solution, ...]]
		`oeisID` and its best solutions according to `rankDefault`. After the first solution, the formulas without
		sequence dependencies precede the others.
	"""
	boxOfPermitted: tuple[形Solution, ...] = tuple(filter(
		compose_left(_getOEISidFormula, boxOfOEISidReadable.union((oeisID,)).issuperset), lookupSolutions[oeisID]))
	boxOfClosed: tuple[形Solution, ...] = tuple(filterfalse(itemgetter(0), boxOfPermitted))
	#=SIN= `sorted`: the order of the relations does not say which formula is the best alternative.
	boxOfSelector: tuple[形Solution, ...] = tuple(chain.from_iterable(map(itemgetter(1), sorted(
		zip(repeat(oeisID), zip(filter(itemgetter(0), boxOfPermitted), strict=True), strict=False), key=rankDefault))))
	boxOfOrders: Iterator[tuple[形Solution, ...]] = zip(boxOfSelector
		, *map(repeat, (*boxOfClosed, *boxOfSelector)), strict=False)
	boxOfDefaults: Iterator[tuple[形Solution, ...]] = map(coverIndices, repeat(oeisID), chain((boxOfClosed,), boxOfOrders))
	return min(zip(repeat(oeisID), boxOfDefaults, strict=False), key=rankDefault)

def makeLookupDefault(lookupSolutions: dict[OEISid, tuple[形Solution, ...]]) -> dict[OEISid, tuple[形Solution, ...]]:
	"""Select the default solutions of each sequence so that the default formulas have no cycle.

	(AI generated docstring)

	Parameters
	----------
	lookupSolutions : dict[OEISid, tuple[形Solution, ...]]
		The identified solutions of each sequence, as from `mapFolding.kitAST.oeis._byFormula.makeLookupSolutions`.

	Returns
	-------
	lookupDefault : dict[OEISid, tuple[形Solution, ...]]
		Default solutions of each sequence in order of precedence. Each formula reads only triangles, sequences with a
		counting algorithm, its own earlier values, and sequences that precede its sequence in `lookupDefault`.
	"""
	lookupDefault: dict[OEISid, tuple[形Solution, ...]] = {}
	boxOfOEISidReadable: frozenset[OEISid] = frozenset((*boxOfOEISidTriangle, *settingsOEIS.boxOfIDsCounting))
	while len(lookupDefault) < len(lookupSolutions):
		oeisID, boxOfSolutions = min(map(partial(selectDefault, lookupSolutions, boxOfOEISidReadable)
			, filterfalse(lookupDefault.__contains__, lookupSolutions)), key=rankDefault)
		lookupDefault[oeisID] = boxOfSolutions
		boxOfOEISidReadable = boxOfOEISidReadable.union((oeisID,))
	return lookupDefault
