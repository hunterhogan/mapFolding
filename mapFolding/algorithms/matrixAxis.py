from __future__ import annotations

from itertools import filterfalse
from mapFolding.algorithms.matrixMeanders import walkDyckPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Iterator, Sequence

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

def reflectArcCodeStrip(arcCode: int) -> int:
	return int(format(arcCode, 'b')[:0:-1], 2) ^ (1 << arcCode.bit_length()) - 1

def reflectArcCodeStripGap(arcCode: int) -> int:
	bitGap: int = arcCode & (1 << (arcCode.bit_length() >> 1)) - 1
	arcCode >>= arcCode.bit_length() >> 1
	return reflectArcCodeStrip(arcCode) << arcCode.bit_length() | (1 << arcCode.bit_length() - 1) // bitGap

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
	boxOfCrossAlfa: list[int] = pairTerminals(bitsAlfa, filterfalse(terminalUnpaired.__contains__, range(len(lookupPartner))), lookupPartner)
	boxOfCrossZulu: list[int] = pairTerminals(bitsZulu, filterfalse(terminalUnpaired.__contains__, reversed(range(len(lookupPartner)))), lookupPartner)
	tuple(map(lookupPartner.__setitem__, boxOfCrossAlfa, boxOfCrossZulu, strict=True))
	tuple(map(lookupPartner.__setitem__, boxOfCrossZulu, boxOfCrossAlfa, strict=True))
	return lookupPartner

def makeLookupPartnerStrip(arcCode: int) -> list[int]:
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
	terminal: int = lookupPartner[0]
	strands: int = 1
	while lookupPartner[terminal] != terminal and terminal << 1 != len(lookupPartner):
		terminal = lookupPartner[len(lookupPartner) - terminal]
		strands += 1
	return strands == len(lookupPartner) + 1 >> 1

def isHalfJoinedPile吗(arcCode: int) -> bool:
	bitsLocator: int = getBitsLocator(arcCode)
	return ((arcCode >> 1 & bitsLocator).bit_length() <= (arcCode & bitsLocator).bit_length() <= (arcCode >> 1 & bitsLocator).bit_length() + 4
		and isJoined吗(makeLookupPartner(arcCode)))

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

def isHalfJoinedStrip吗(arcCode: int) -> bool:
	return isJoined吗(makeLookupPartnerStrip(arcCode))

def isHalfJoinedStripGap吗(arcCode: int) -> bool:
	bitGap: int = arcCode & (1 << (arcCode.bit_length() >> 1)) - 1
	arcCode >>= arcCode.bit_length() >> 1
	return 0 < bitGap & 0b11 << (arcCode.bit_length() - 1 >> 1) and isHalfJoinedStrip吗(arcCode)
