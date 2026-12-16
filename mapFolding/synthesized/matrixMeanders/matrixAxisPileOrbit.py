from __future__ import annotations

from functools import cache
from itertools import filterfalse
from mapFolding.dataBaskets import StateMeanders
from operator import add, mul, neg
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Iterator, Sequence
	from mapFolding.dataBaskets import StateMeandersAxis
'Count meanders with a dictionary of packed arch states and their multiplicities.\n\n(AI generated docstring)\n\nYou can advance a prepared `mapFolding.dataBaskets.StateMeanders` through its remaining\ncrossings. Each transfer combines counts for identical arch states in `state.lookupMeanders`.\n\nContents\n--------\nFunctions\n\tcount\n\t\tAdvance the transfer until no boundary crossings remain.\n\tdoTheNeedful\n\t\tRun the dictionary transfer for a prepared meander state.\n\twalkDyckPath\n\t\tLocate the endpoint bit needed to join two arches.\n'

@cache
def walkDyckPath(intWithExtra_0b1: int) -> int:
	"""Locate the first Dyck-balance failure bit in `intWithExtra_0b1`.

	(AI generated docstring)

	You can use `walkDyckPath` to find the bit that must be toggled when an arc-joining transition in
	the meander transfer matrix closes a mismatched pair [1]. The `intWithExtra_0b1` value stores one
	side of the packed boundary state with parity bits at even positions.

	Parameters
	----------
	intWithExtra_0b1 : int
		Packed bit pattern for one half of the current meander boundary state.

	Returns
	-------
	flipExtra_0b1_Here : int
		Bit mask `2^(2k)` at the first even-bit position where the prefix balance becomes negative.

	Bit Search
	----------
	The scan advances by shifting `flipExtra_0b1_Here` left by `2` each step. The scan adds `1` when
	the bit is `0` and subtracts `1` when the bit is `1`. The function returns immediately at the
	first index where the running balance is negative in the Dyck-prefix sense.

	Mathematics
	-----------
	first negative prefix : equation
		```text
		Let  x ≜ `intWithExtra_0b1`,  bᵢ ≜ bit(x, 2i),  sₖ ≜ ∑ᵢ₌₀ᵏ (1 if bᵢ = 0 else −1)

		k* ≜ min { k ∈ ℕ : sₖ < 0 }
		`flipExtra_0b1_Here` = 2^(2k*)
		```

	References
	----------
	[1] Jensen, I. (2000). A transfer matrix approach to the enumeration of plane meanders.
		Journal of Physics A: Mathematical and General, 33(34), 5953-5963.
		https://dx.doi.org/10.1088/0305-4470/33/34/301
	"""
	findTheExtra_0b1: int = 0
	flipExtra_0b1_Here: int = 1
	while 0 <= findTheExtra_0b1:
		flipExtra_0b1_Here <<= 2
		if intWithExtra_0b1 & flipExtra_0b1_Here == 0:
			findTheExtra_0b1 += 1
		else:
			findTheExtra_0b1 += neg(1)
	return flipExtra_0b1_Here

def count[形StateMeanders: StateMeanders](state: 形StateMeanders) -> 形StateMeanders:
	"""Advance one meander transfer-matrix computation until `state.boundary` reaches zero.

	(AI generated docstring)

	You can use `count` to apply all transition rules for each boundary layer in `state` and update
	`state.lookupMeanders` in place. The transition set includes new-arc insertion, left-right
	crossing moves, and Dyck-path-based arc joining through `walkDyckPath`.

	Parameters
	----------
	state : StateMeanders
		The algorithm state.

	Returns
	-------
	state : StateMeanders
		The same `state` instance after all boundary layers have been processed.

	Transfer Steps
	--------------
	The function decrements `state.boundary`, consumes each previous `arcCode`, and accumulates the
	next boundary dictionary. The transition for joining arches conditionally flips one Dyck-matched
	endpoint bit before packing the next `arcCode`.

	"""
	while 0 < state.boundary:

		def analyzeArcCode(arcCode: int, meanders: int, state: StateMeanders = state) -> None:
			"""Accumulate the allowed successors of one packed meander arch state.

			(AI generated docstring)

			Input Mutation
			--------------
			`state.lookupMeanders` receives `meanders` for each allowed successor below
			`state.arcCodeMaximum`. Existing successor counts increase by that amount.

			Parameters
			----------
			arcCode : int
				Packed arch state before the transfer step.
			meanders : int
				Number of partial meanders represented by `arcCode`.
			state : StateMeanders
				Enclosing transfer state by default, with the boundary already reduced.
			"""
			bitsAlfa: int = arcCode & state.bitsLocator
			bitsAlfaHasArcs: bool = 1 < bitsAlfa
			bitsAlfaIsEven: int = bitsAlfa & 1 ^ 1
			bitsZulu: int = arcCode >> 1 & state.bitsLocator
			bitsZuluHasArcs: bool = 1 < bitsZulu
			bitsZuluIsEven: int = bitsZulu & 1 ^ 1
			arcCodeAnalysis: int = (bitsZulu << 1 | bitsAlfa) << 2 | 3
			if arcCodeAnalysis < state.arcCodeMaximum:
				arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePile(arcCodeAnalysis))
				state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
			if bitsAlfaHasArcs:
				arcCodeAnalysis = bitsAlfaIsEven << 1 | bitsAlfa >> 2 | bitsZulu << 3
				if arcCodeAnalysis < state.arcCodeMaximum:
					arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePile(arcCodeAnalysis))
					state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
			if bitsZuluHasArcs:
				arcCodeAnalysis = bitsZuluIsEven | bitsAlfa << 2 | bitsZulu >> 1
				if arcCodeAnalysis < state.arcCodeMaximum:
					arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePile(arcCodeAnalysis))
					state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
			if bitsAlfaHasArcs and bitsZuluHasArcs and (bitsAlfaIsEven or bitsZuluIsEven):
				if bitsAlfaIsEven and (not bitsZuluIsEven):
					bitsAlfa ^= walkDyckPath(bitsAlfa)
				elif bitsZuluIsEven and (not bitsAlfaIsEven):
					bitsZulu ^= walkDyckPath(bitsZulu)
				arcCodeAnalysis = (bitsZulu >> 2 << 3 | bitsAlfa) >> 2
				if arcCodeAnalysis < state.arcCodeMaximum:
					arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePile(arcCodeAnalysis))
					state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders

		state.reduceBoundary()
		lookupArcCodeMeanders: dict[int, int] = state.lookupMeanders.copy()
		state.lookupMeanders = {}
		tuple(map(analyzeArcCode, lookupArcCodeMeanders.keys(), lookupArcCodeMeanders.values(), strict=True))
	return state

def getBitsLocator(arcCode: int) -> int:
	return (1 << (arcCode.bit_length() | 1) + 1) // 3

def reflectArcCodePile(arcCode: int) -> int:
	bitsLocator: int = getBitsLocator(arcCode)
	return (arcCode & bitsLocator) << 1 | arcCode >> 1 & bitsLocator

def pairTerminals(bitsSide: int, boxOfTerminals: Iterator[int], lookupPartner: list[int]) -> list[int]:
	boxOfOpen: list[int] = []
	boxOfCross: list[int] = []
	while 1 < bitsSide:
		terminal: int = next(boxOfTerminals)
		if bitsSide & 1 == 0:
			boxOfOpen.append(terminal)
		elif boxOfOpen:
			lookupPartner[terminal] = boxOfOpen.pop()
			lookupPartner[lookupPartner[terminal]] = terminal
		else:
			boxOfCross.append(terminal)
		bitsSide >>= 2
	return boxOfCross

def makeLookupPartner(arcCode: int, *terminalUnpaired: int) -> list[int]:
	bitsLocator: int = getBitsLocator(arcCode)
	bitsAlfa: int = arcCode & bitsLocator
	bitsZulu: int = arcCode >> 1 & bitsLocator
	lookupPartner: list[int] = list(range((bitsAlfa.bit_length() + bitsZulu.bit_length()) // 2 - 1 + len(terminalUnpaired)))
	boxOfCrossAlfa: list[int] = pairTerminals(
		bitsAlfa, filterfalse(terminalUnpaired.__contains__, range(len(lookupPartner))), lookupPartner
	)
	boxOfCrossZulu: list[int] = pairTerminals(
		bitsZulu, filterfalse(terminalUnpaired.__contains__, reversed(range(len(lookupPartner)))), lookupPartner
	)
	tuple(map(lookupPartner.__setitem__, boxOfCrossAlfa, boxOfCrossZulu, strict=True))
	tuple(map(lookupPartner.__setitem__, boxOfCrossZulu, boxOfCrossAlfa, strict=True))
	return lookupPartner

def isJoined吗(lookupPartner: Sequence[int]) -> bool:
	terminal: int = lookupPartner[0]
	strands: int = 1
	while lookupPartner[terminal] != terminal and terminal << 1 != len(lookupPartner):
		terminal = lookupPartner[len(lookupPartner) - terminal]
		strands += 1
	return strands == len(lookupPartner) + 1 >> 1

def isHalfJoinedPile吗(arcCode: int) -> bool:
	bitsLocator: int = getBitsLocator(arcCode)
	return (arcCode >> 1 & bitsLocator).bit_length() <= (arcCode & bitsLocator).bit_length() <= (
		arcCode >> 1 & bitsLocator
	).bit_length() + 4 and isJoined吗(makeLookupPartner(arcCode))

def doTheNeedful(state: StateMeandersAxis) -> StateMeandersAxis:
	state = count(state)
	state.countAddend += (
		sum(
			map(
				mul,
				state.lookupMeanders.values(),
				map(
					add,
					map(isHalfJoinedPile吗, state.lookupMeanders.keys()),
					map(isHalfJoinedPile吗, map(reflectArcCodePile, state.lookupMeanders.keys())),
					strict=True,
				),
				strict=True,
			)
		)
		// 2
	)
	state.lookupMeanders = {}
	return state
