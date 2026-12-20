from __future__ import annotations

from operator import add, mul, neg
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Sequence
	from mapFolding.dataBaskets import StateMeandersAxis

def walkDyckPathAlfa(intWithExtra_0b1: int) -> int:
	findTheExtra_0b1: int = 0
	flipExtra_0b1_Here: int = 1
	while 0 <= findTheExtra_0b1:
		flipExtra_0b1_Here <<= 1
		if intWithExtra_0b1 & flipExtra_0b1_Here == 0:
			findTheExtra_0b1 += 1
		else:
			findTheExtra_0b1 += neg(1)
	return flipExtra_0b1_Here

def walkDyckPathZulu(intWithExtra_0b1: int) -> int:
	findTheExtra_0b1: int = 0
	flipExtra_0b1_Here: int = 1 << intWithExtra_0b1.bit_length() - 2
	while 0 <= findTheExtra_0b1:
		flipExtra_0b1_Here >>= 1
		if intWithExtra_0b1 & flipExtra_0b1_Here == 0:
			findTheExtra_0b1 += neg(1)
		else:
			findTheExtra_0b1 += 1
	return flipExtra_0b1_Here

def reflectArcCodeStrip(arcCode: int) -> int:
	"""Reflect a strip arch code across the strip.

	(AI generated docstring)

	You can reflect the half of a strip counter so that a counter can check the half in its other
	orientation. A strip arch code lists the `N` terminals on the cut in circle order. Bit `k` holds
	the terminal at circle position `k`. A terminal bit 0 opens an arch, and a terminal bit 1 closes
	the most recent open arch. A bit 1 at position `N` marks the end of the list. Reflection reverses
	the circle order and exchanges the opening and closing terminals, so terminal `N - 1` becomes
	circle position 0.

	Parameters
	----------
	arcCode : int
		Strip arch code.

	Returns
	-------
	arcCodeReflected : int
		Strip arch code of the reflected half, with the same bit length as `arcCode`.
	"""
	return int(format(arcCode, 'b')[:0:-1], 2) ^ (1 << arcCode.bit_length()) - 1

def count[形StateMeanders: StateMeandersAxis](state: 形StateMeanders) -> 形StateMeanders:
	while 0 < state.boundary:

		def analyzeArcCode(arcCode: int, meanders: int, state: StateMeandersAxis = state) -> None:
			bitGap: int = arcCode & (1 << (arcCode.bit_length() >> 1)) - 1
			arcCode >>= arcCode.bit_length() >> 1
			terminals: int = arcCode.bit_length() - 1
			arcCodeAnalysis: int = arcCode << 1 | 1 << terminals + 2
			arcCodeAnalysis = arcCodeAnalysis << arcCodeAnalysis.bit_length() | bitGap << 1
			if arcCodeAnalysis < state.arcCodeMaximum:
				arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodeStripGap(arcCodeAnalysis))
				state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
			flipAlfa: int = walkDyckPathAlfa(arcCode)
			if 1 < bitGap:
				arcCodeAnalysis = (arcCode ^ flipAlfa | 1 << terminals + 1) >> 1
				arcCodeAnalysis = arcCodeAnalysis << arcCodeAnalysis.bit_length() | bitGap >> 1
				if arcCodeAnalysis < state.arcCodeMaximum:
					arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodeStripGap(arcCodeAnalysis))
					state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
			flipZulu: int = walkDyckPathZulu(arcCode)
			if bitGap < 1 << terminals:
				arcCodeAnalysis = (arcCode ^ flipZulu ^ 1 << terminals) << 1
				arcCodeAnalysis = arcCodeAnalysis << arcCodeAnalysis.bit_length() | bitGap << 1
				if arcCodeAnalysis < state.arcCodeMaximum:
					arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodeStripGap(arcCodeAnalysis))
					state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
			if 1 < flipZulu and 1 < bitGap < 1 << terminals:
				arcCodeAnalysis = (arcCode ^ flipAlfa ^ flipZulu) >> 1 ^ 1 << terminals - 1
				arcCodeAnalysis = arcCodeAnalysis << arcCodeAnalysis.bit_length() | bitGap >> 1
				if arcCodeAnalysis < state.arcCodeMaximum:
					arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodeStripGap(arcCodeAnalysis))
					state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders

		state.reduceBoundary()
		lookupArcCodeMeanders: dict[int, int] = state.lookupMeanders.copy()
		state.lookupMeanders = {}
		tuple(map(analyzeArcCode, lookupArcCodeMeanders.keys(), lookupArcCodeMeanders.values(), strict=True))
	return state

def makeLookupPartnerStrip(arcCode: int) -> list[int]:
	"""Pair each terminal of a strip arch code with the other end of its arch.

	(AI generated docstring)

	You can make the pairing that `isJoined吗` follows. Each closing terminal pairs with the most
	recent opening terminal that is still unpaired.

	Parameters
	----------
	arcCode : int
		Strip arch code, as `reflectArcCodeStrip` describes.

	Returns
	-------
	lookupPartner : list[int]
		Partner of each circle position.
	"""
	lookupPartner: list[int] = list(range(arcCode.bit_length() - 1))
	boxOfOpen: list[int] = []
	terminal: int = 0
	while terminal < len(lookupPartner):
		if arcCode >> terminal & 1:
			lookupPartner[terminal] = boxOfOpen.pop()
			lookupPartner[lookupPartner[terminal]] = terminal
		else:
			boxOfOpen.append(terminal)
		terminal += 1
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

def isHalfJoinedStrip吗(arcCode: int) -> bool:
	"""Check whether the half that a strip arch code describes joins its half-turn image.

	(AI generated docstring)

	You can decide whether a half of a strip counter completes a symmetric meander. The half joins
	when `isJoined吗` accepts the pairing of its terminals.

	Parameters
	----------
	arcCode : int
		Strip arch code, as `reflectArcCodeStrip` describes.

	Returns
	-------
	halfJoined : bool
		`True` when the half and its half-turn image form one strand.
	"""
	return isJoined吗(makeLookupPartnerStrip(arcCode))

def reflectArcCodeStripGap(arcCode: int) -> int:
	"""Reflect a strip-gap arch code across the strip.

	(AI generated docstring)

	You can reflect the half of a strip-gap counter. A strip-gap arch code adds a gap mark to a strip
	arch code. A gap is a place before, between, or after the `N` terminals on the cut. Gap `g` lies
	just before terminal `g`, so the cut has `N + 1` gaps. The gap mark records the gap through which
	the road leaves toward infinity. The strip-gap arch code equals
	`arcCodeStrip << (N + 1) | bitGap`. In that packed value, `arcCodeStrip` is a strip arch code, as
	`reflectArcCodeStrip` describes, and `bitGap` equals `1 << g`. Reflection reflects `arcCodeStrip`
	and moves the gap mark from gap `g` to gap `N - g`.

	Parameters
	----------
	arcCode : int
		Strip-gap arch code.

	Returns
	-------
	arcCodeReflected : int
		Strip-gap arch code of the reflected half.
	"""
	bitGap: int = arcCode & (1 << (arcCode.bit_length() >> 1)) - 1
	arcCode >>= arcCode.bit_length() >> 1
	return reflectArcCodeStrip(arcCode) << arcCode.bit_length() | (1 << arcCode.bit_length() - 1) // bitGap

def isHalfJoinedStripGap吗(arcCode: int) -> bool:
	"""Check whether the half that a strip-gap arch code describes joins its half-turn image.

	(AI generated docstring)

	You can decide whether a half of a strip-gap counter completes a symmetric meander. For `N`
	terminals on the cut, the gap mark must be at gap `N // 2` or gap `N // 2 + 1`, and
	`isHalfJoinedStrip吗` must accept the strip arch code.

	Parameters
	----------
	arcCode : int
		Strip-gap arch code, as `reflectArcCodeStripGap` describes.

	Returns
	-------
	halfJoined : bool
		`True` when the gap mark is in the middle of the cut and the half and its half-turn image form
		one strand.
	"""
	bitGap: int = arcCode & (1 << (arcCode.bit_length() >> 1)) - 1
	arcCode >>= arcCode.bit_length() >> 1
	return 0 < bitGap & 3 << (arcCode.bit_length() - 1 >> 1) and isHalfJoinedStrip吗(arcCode)

def doTheNeedful(state: StateMeandersAxis) -> StateMeandersAxis:
	state = count(state)
	state.countAddend += (
		sum(
			map(
				mul,
				state.lookupMeanders.values(),
				map(
					add,
					map(isHalfJoinedStripGap吗, state.lookupMeanders.keys()),
					map(isHalfJoinedStripGap吗, map(reflectArcCodeStripGap, state.lookupMeanders.keys())),
					strict=True,
				),
				strict=True,
			)
		)
		// 2
	)
	state.lookupMeanders = {}
	return state
