from __future__ import annotations

from itertools import filterfalse
from mapFolding.algorithms.matrixMeanders import walkDyckPath
from operator import add, mul
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Iterator, Sequence
	from mapFolding.dataBaskets import StateMeandersAxis

def getBitsLocator(arcCode: int) -> int:
	return (1 << (arcCode.bit_length() | 1) + 1) // 3

def reflectArcCodePile(arcCode: int) -> int:
	bitsLocator: int = getBitsLocator(arcCode)
	return (arcCode & bitsLocator) << 1 | arcCode >> 1 & bitsLocator

def reflectArcCodePileDeadEnd(arcCode: int) -> int:
	if 0 <= arcCode:
		return reflectArcCodePile(arcCode)
	arcCode = ~arcCode
	bitStart: int = arcCode & (1 << (arcCode.bit_length() >> 1)) - 1
	arcCode = reflectArcCodePile(arcCode >> (arcCode.bit_length() >> 1))
	return ~(arcCode << arcCode.bit_length() | reflectArcCodePile(bitStart))

def endStrandAtDeadEnd(bitsAlfa: int, bitsZulu: int) -> int:
	if bitsAlfa & 1 == 0:
		bitStart: int = walkDyckPath(bitsAlfa) >> 2
		bitsAlfa >>= 2
		bitsAlfa = bitsAlfa & bitStart - 1 | bitsAlfa >> 2 & -bitStart
	else:
		bitStart = walkDyckPath(bitsZulu << 2) >> 2
		bitsAlfa >>= 2
		bitsZulu = bitsZulu & bitStart - 1 | bitsZulu >> 2 & -bitStart
		bitStart <<= 1
	arcCode: int = bitsZulu << 1 | bitsAlfa
	return ~(arcCode << arcCode.bit_length() | bitStart)

def count[形StateMeanders: StateMeandersAxis](state: 形StateMeanders) -> 形StateMeanders:
	while 0 < state.boundary:

		def analyzeArcCode(arcCode: int, meanders: int, state: StateMeandersAxis = state) -> None:
			if 0 <= arcCode:
				bitsAlfa: int = arcCode & state.bitsLocator
				bitsAlfaHasArcs: bool = 1 < bitsAlfa
				bitsAlfaIsEven: int = bitsAlfa & 1 ^ 1
				bitsZulu: int = arcCode >> 1 & state.bitsLocator
				bitsZuluHasArcs: bool = 1 < bitsZulu
				bitsZuluIsEven: int = bitsZulu & 1 ^ 1
				arcCodeAnalysis: int = (bitsZulu << 1 | bitsAlfa) << 2 | 3
				if arcCodeAnalysis < state.arcCodeMaximum:
					arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
					state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
				if bitsAlfaHasArcs:
					arcCodeAnalysis = bitsAlfaIsEven << 1 | bitsAlfa >> 2 | bitsZulu << 3
					if arcCodeAnalysis < state.arcCodeMaximum:
						arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
						state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
				if bitsZuluHasArcs:
					arcCodeAnalysis = bitsZuluIsEven | bitsAlfa << 2 | bitsZulu >> 1
					if arcCodeAnalysis < state.arcCodeMaximum:
						arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
						state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
				if not bitsZuluHasArcs or state.kind == 'pileDeadEnd':
					arcCodeAnalysis = ~(arcCode << arcCode.bit_length() | 1)
					if arcCodeAnalysis < state.arcCodeMaximum:
						arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
						state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
					if bitsAlfaHasArcs:
						arcCodeAnalysis = endStrandAtDeadEnd(bitsAlfa, bitsZulu)
						if arcCodeAnalysis < state.arcCodeMaximum:
							arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
							state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
				if not bitsAlfaHasArcs or state.kind == 'pileDeadEnd':
					arcCodeAnalysis = ~(arcCode << arcCode.bit_length() | 2)
					if arcCodeAnalysis < state.arcCodeMaximum:
						arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
						state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
					if bitsZuluHasArcs:
						arcCodeAnalysis = reflectArcCodePileDeadEnd(endStrandAtDeadEnd(bitsZulu, bitsAlfa))
						if arcCodeAnalysis < state.arcCodeMaximum:
							arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
							state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
				if bitsAlfaHasArcs and bitsZuluHasArcs and (bitsAlfaIsEven or bitsZuluIsEven):
					if bitsAlfaIsEven and (not bitsZuluIsEven):
						bitsAlfa ^= walkDyckPath(bitsAlfa)
					elif bitsZuluIsEven and (not bitsAlfaIsEven):
						bitsZulu ^= walkDyckPath(bitsZulu)
					arcCodeAnalysis = (bitsZulu >> 2 << 3 | bitsAlfa) >> 2
					if arcCodeAnalysis < state.arcCodeMaximum:
						arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
						state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
			else:
				arcCode = ~arcCode
				bitStart: int = arcCode & (1 << (arcCode.bit_length() >> 1)) - 1
				arcCode >>= arcCode.bit_length() >> 1
				bitsAlfa: int = arcCode & state.bitsLocator
				bitStartAlfa: int = bitStart & state.bitsLocator
				bitsAlfaHasArcs: bool = 1 < bitsAlfa
				bitsAlfaIsEven: int = bitsAlfa & 1 ^ 1
				bitsZulu: int = arcCode >> 1 & state.bitsLocator
				bitStartZulu: int = bitStart >> 1 & state.bitsLocator
				bitsZuluHasArcs: bool = 1 < bitsZulu
				bitsZuluIsEven: int = bitsZulu & 1 ^ 1
				arcCodeAnalysis: int = (bitsZulu << 1 | bitsAlfa) << 2 | 3
				arcCodeAnalysis = ~(arcCodeAnalysis << arcCodeAnalysis.bit_length() | (bitStartZulu << 1 | bitStartAlfa) << 2)
				if arcCodeAnalysis < state.arcCodeMaximum:
					arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
					state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
				if bitStart == 1:
					arcCodeAnalysis = ~(arcCode << arcCode.bit_length() | 2)
					if arcCodeAnalysis < state.arcCodeMaximum:
						arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
						state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
				elif bitsAlfaHasArcs:
					arcCodeAnalysis = bitsAlfaIsEven << 1 | bitsAlfa >> 2 | bitsZulu << 3
					arcCodeAnalysis = ~(arcCodeAnalysis << arcCodeAnalysis.bit_length() | (bitStartAlfa >> 2 | bitStartZulu << 3))
					if arcCodeAnalysis < state.arcCodeMaximum:
						arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
						state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
				if bitStart == 2:
					arcCodeAnalysis = ~(arcCode << arcCode.bit_length() | 1)
					if arcCodeAnalysis < state.arcCodeMaximum:
						arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
						state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
				elif bitsZuluHasArcs:
					arcCodeAnalysis = bitsZuluIsEven | bitsAlfa << 2 | bitsZulu >> 1
					arcCodeAnalysis = ~(arcCodeAnalysis << arcCodeAnalysis.bit_length() | (bitStartAlfa << 2 | bitStartZulu >> 1))
					if arcCodeAnalysis < state.arcCodeMaximum:
						arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
						state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
				if bitStart == 1 and bitsZuluHasArcs:
					arcCodeAnalysis = reflectArcCodePileDeadEnd(endStrandAtDeadEnd(bitsZulu, bitsAlfa))
					if arcCodeAnalysis < state.arcCodeMaximum:
						arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
						state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
				elif bitStart == 2 and bitsAlfaHasArcs:
					arcCodeAnalysis = endStrandAtDeadEnd(bitsAlfa, bitsZulu)
					if arcCodeAnalysis < state.arcCodeMaximum:
						arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
						state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders
				elif bitsAlfaHasArcs and bitsZuluHasArcs and (bitsAlfaIsEven or bitsZuluIsEven):
					if bitsAlfaIsEven and (not bitsZuluIsEven):
						bitsAlfa ^= walkDyckPath(bitsAlfa)
					elif bitsZuluIsEven and (not bitsAlfaIsEven):
						bitsZulu ^= walkDyckPath(bitsZulu)
					arcCodeAnalysis = (bitsZulu >> 2 << 3 | bitsAlfa) >> 2
					arcCodeAnalysis = ~(arcCodeAnalysis << arcCodeAnalysis.bit_length() | (bitStartZulu >> 2 << 3 | bitStartAlfa) >> 2)
					if arcCodeAnalysis < state.arcCodeMaximum:
						arcCodeAnalysis = min(arcCodeAnalysis, reflectArcCodePileDeadEnd(arcCodeAnalysis))
						state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders

		state.reduceBoundary()
		lookupArcCodeMeanders: dict[int, int] = state.lookupMeanders.copy()
		state.lookupMeanders = {}
		tuple(map(analyzeArcCode, lookupArcCodeMeanders.keys(), lookupArcCodeMeanders.values(), strict=True))
	return state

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

def isHalfJoinedPileDeadEnd吗(arcCode: int) -> bool:
	if 0 <= arcCode:
		return False
	arcCode = ~arcCode
	bitStart: int = arcCode & (1 << (arcCode.bit_length() >> 1)) - 1
	arcCode >>= arcCode.bit_length() >> 1
	bitsLocator: int = getBitsLocator(arcCode)
	terminalsAlfa: int = (arcCode & bitsLocator).bit_length() >> 1
	terminalsZulu: int = (arcCode >> 1 & bitsLocator).bit_length() >> 1
	terminal: int = bitStart.bit_length() >> 1
	if bitStart & bitsLocator:
		terminalsAlfa += 1
	else:
		terminalsZulu += 1
		terminal = terminalsAlfa + terminalsZulu - terminal
	return terminalsAlfa == terminalsZulu + 1 and isJoined吗(makeLookupPartner(arcCode, terminal))

def doTheNeedful(state: StateMeandersAxis) -> StateMeandersAxis:
	state = count(state)
	state.countAddend += (
		sum(
			map(
				mul,
				state.lookupMeanders.values(),
				map(
					add,
					map(isHalfJoinedPileDeadEnd吗, state.lookupMeanders.keys()),
					map(isHalfJoinedPileDeadEnd吗, map(reflectArcCodePileDeadEnd, state.lookupMeanders.keys())),
					strict=True,
				),
				strict=True,
			)
		)
		// 2
	)
	state.lookupMeanders = {}
	return state
