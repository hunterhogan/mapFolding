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
	"""Make a mask that selects the terminals of one side of the road in a pile arch code.

	(AI generated docstring)

	You can extract side alfa of a pile arch code with `arcCode & bitsLocator` and side zulu with
	`arcCode >> 1 & bitsLocator`. `reflectArcCodePile` describes the pile arch code. The mask reaches
	at least the highest bit of `arcCode`, so each extracted side keeps all of its terminals.

	Parameters
	----------
	arcCode : int
		Nonnegative pile arch code.

	Returns
	-------
	bitsLocator : int
		Mask with a bit 1 at positions 0, 2, 4, and so on.
	"""
	return (1 << (arcCode.bit_length() | 1) + 1) // 3

def reflectArcCodePile(arcCode: int) -> int:
	"""Reflect a pile arch code across the road.

	(AI generated docstring)

	You can exchange side alfa and side zulu so that a counter can check the half in its other
	orientation. A pile arch code describes the terminals on the two sides of the road, side alfa and
	side zulu. Bit `2 * k` holds terminal `k` of side alfa, and bit `2 * k + 1` holds terminal `k` of
	side zulu. Each side numbers its terminals from the road outward, so terminal 0 is nearest the
	road. On each side, a terminal bit 0 is the inner end of an arch. A terminal bit 1 is the outer
	end of the most recent arch on that side that still lacks an outer end. When no such arch exists,
	the terminal bit 1 is the end of an arch that crosses the road. On each side, a bit 1 in the
	position after the last terminal marks the end of the side.

	Parameters
	----------
	arcCode : int
		Nonnegative pile arch code.

	Returns
	-------
	arcCodeReflected : int
		Pile arch code whose side alfa is side zulu of `arcCode` and whose side zulu is side alfa of
		`arcCode`.
	"""
	bitsLocator: int = getBitsLocator(arcCode)
	return (arcCode & bitsLocator) << 1 | arcCode >> 1 & bitsLocator

def pairTerminals(bitsSide: int, boxOfTerminals: Iterator[int], lookupPartner: list[int]) -> list[int]:
	"""Pair the terminals of one side of the road, and collect the ends of arches that cross it.

	(AI generated docstring)

	You can record the arches of one side in `lookupPartner`. Each terminal of the side takes the next
	circle position from `boxOfTerminals`. The outer end of an arch pairs with the most recent inner
	end that still lacks an outer end, and each of the two positions goes into the entry of the other.
	A terminal bit 1 with no such inner end is the end of an arch that crosses the road, so the
	function returns its position for the caller to pair.

	Parameters
	----------
	bitsSide : int
		Terminals of one side, as `arcCode & bitsLocator` or `arcCode >> 1 & bitsLocator` extracts
		them from a pile arch code.
	boxOfTerminals : Iterator[int]
		Circle position of each terminal of the side, from the road outward.
	lookupPartner : list[int]
		Partner of each circle position.

	Returns
	-------
	boxOfCross : list[int]
		Circle positions of the terminals of the side whose arches cross the road, from the road
		outward.
	"""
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
	"""Pair each terminal of a pile arch code with the other end of its arch, in circle order.

	(AI generated docstring)

	You can make the pairing that `isJoined吗` follows. The circle order lists the terminals of side
	alfa from the road outward and then the terminals of side zulu from the outside back to the road,
	so circle position 0 is terminal 0 of side alfa. Each position in `terminalUnpaired` belongs to an
	extra terminal, such as the start of the strand, that has no partner in `arcCode`. The terminals
	of `arcCode` skip that position, and the extra terminal is its own partner. The arches on one side
	pair as `pairTerminals` matches them. The k-th terminal of side alfa whose arch crosses the road
	pairs with the k-th such terminal of side zulu.

	Parameters
	----------
	arcCode : int
		Nonnegative pile arch code, as `reflectArcCodePile` describes.
	*terminalUnpaired : int
		Circle positions of extra terminals without partners.

	Returns
	-------
	lookupPartner : list[int]
		Partner of each circle position.
	"""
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
	"""Check whether a half and its half-turn image form one strand through every arch.

	(AI generated docstring)

	You can follow the strand that starts at the center terminal, circle position 0. The symmetry axis
	identifies circle position `i` with circle position `N - i`, where `N` is
	`len(lookupPartner)`. The walk alternates between an arch of the half, from a position to its
	partner, and the identification at the axis. The walk ends at circle position `N / 2` or at a
	terminal that is its own partner. In a dead-end counter, the terminal that is its own partner is
	the start of the strand of leaf 1. The half joins its half-turn image when the walk uses every
	arch of the half before the walk ends.

	Parameters
	----------
	lookupPartner : Sequence[int]
		Partner of each circle position. A terminal without a partner is its own partner.

	Returns
	-------
	joined : bool
		`True` when the half and its half-turn image form one strand.
	"""
	terminal: int = lookupPartner[0]
	strands: int = 1
	while lookupPartner[terminal] != terminal and terminal << 1 != len(lookupPartner):
		terminal = lookupPartner[len(lookupPartner) - terminal]
		strands += 1
	return strands == len(lookupPartner) + 1 >> 1

def isHalfJoinedPile吗(arcCode: int) -> bool:
	"""Check whether the half that a pile arch code describes joins its half-turn image.

	(AI generated docstring)

	You can decide whether a half of a pile counter completes a symmetric meander. The test takes the
	center terminal on side alfa. Side alfa must have at least as many terminals as side zulu and at
	most two more, and `isJoined吗` must accept the pairing of the terminals.

	Parameters
	----------
	arcCode : int
		Nonnegative pile arch code, as `reflectArcCodePile` describes.

	Returns
	-------
	halfJoined : bool
		`True` when the half and its half-turn image form one strand.
	"""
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
