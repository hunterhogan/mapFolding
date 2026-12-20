"""Reflect the arch codes of half meanders and check whether each half joins its half-turn image.

(AI generated docstring)

You can use these functions to finish a count of symmetric meanders. The axis-meander counters in
`mapFolding.synthesized.matrixMeanders` cut each symmetric meander at its symmetry axis and count
one half. A pile counter cuts along the road, and a strip counter cuts across the strip. At the cut,
each arch code in `state.lookupMeanders` describes the terminals, which are the places where the
arches of one half end at the cut. An `isHalfJoined…` function decides whether a half and its
half-turn image join into one strand. A `reflectArcCode…` function reflects an arch code so that a
counter can check the half in its other orientation. Each kind of arch code has its own pair of
functions, and the `reflectArcCode…` function of each kind describes the layout of that kind.
`mapFolding.kitAST.matrixMeanders.makeModulesAxis.makeModulesAxis` copies these functions into the
synthesized modules.

Contents
--------
Functions
	endStrandAtDeadEnd
		End the innermost strand of side alfa at the dead end, and mark the start of the strand.
	getBitsLocator
		Make a mask that selects the terminals of one side of the road in a pile arch code.
	isHalfJoinedPileDeadEnd吗
		Check whether the half that a dead-end arch code describes joins its half-turn image.
	isHalfJoinedPile吗
		Check whether the half that a pile arch code describes joins its half-turn image.
	isHalfJoinedStripGap吗
		Check whether the half that a strip-gap arch code describes joins its half-turn image.
	isHalfJoinedStrip吗
		Check whether the half that a strip arch code describes joins its half-turn image.
	isJoined吗
		Check whether a half and its half-turn image form one strand through every arch.
	makeLookupPartner
		Pair each terminal of a pile arch code with the other end of its arch, in circle order.
	makeLookupPartnerStrip
		Pair each terminal of a strip arch code with the other end of its arch.
	pairTerminals
		Pair the terminals of one side of the road, and collect the ends of arches that cross it.
	reflectArcCodePile
		Reflect a pile arch code across the road.
	reflectArcCodePileDeadEnd
		Reflect a pile arch code across the road, with or without the start of the strand.
	reflectArcCodeStrip
		Reflect a strip arch code across the strip.
	reflectArcCodeStripGap
		Reflect a strip-gap arch code across the strip.
"""
from __future__ import annotations

from itertools import filterfalse
from mapFolding.algorithms.matrixMeanders import walkDyckPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Iterator, Sequence

def endStrandAtDeadEnd(bitsAlfa: int, bitsZulu: int) -> int:
	"""End the innermost strand of side alfa at the dead end, and mark the start of the strand.

	(AI generated docstring)

	You can make the arch code that results when the strand at terminal 0 of side alfa ends at the
	dead end. Terminal 0 of side alfa and its partner, the terminal at the other end of its arch,
	leave the arch code. The place of the partner becomes the start of the strand. When terminal 0 of
	side alfa is the inner end of an arch, the partner is on side alfa. Otherwise, the arch crosses
	the road, and the partner is on side zulu. To end the strand at terminal 0 of side zulu, swap the
	arguments and reflect the result with `reflectArcCodePileDeadEnd`.

	Parameters
	----------
	bitsAlfa : int
		Terminals of side alfa, as `arcCode & bitsLocator` extracts them from a pile arch code. Side
		alfa must have at least one terminal.
	bitsZulu : int
		Terminals of side zulu, as `arcCode >> 1 & bitsLocator` extracts them from a pile arch code.

	Returns
	-------
	arcCodeDeadEnd : int
		Negative arch code that holds the start of the strand, as `reflectArcCodePileDeadEnd`
		describes.
	"""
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

def isHalfJoinedPileDeadEnd吗(arcCode: int) -> bool:
	"""Check whether the half that a dead-end arch code describes joins its half-turn image.

	(AI generated docstring)

	You can decide whether a half of a dead-end counter completes a symmetric meander. The test takes
	the center terminal on side alfa. A half without the start of the strand never joins. With the
	start counted as a terminal of its side, side alfa must have one more terminal than side zulu, and
	`isJoined吗` must accept the pairing of the terminals, in which the start has no partner.

	Parameters
	----------
	arcCode : int
		Pile arch code with or without the start of the strand, as `reflectArcCodePileDeadEnd`
		describes.

	Returns
	-------
	halfJoined : bool
		`True` when the half holds the start of the strand and the half and its half-turn image form
		one strand.
	"""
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
	return ((arcCode >> 1 & bitsLocator).bit_length() <= (arcCode & bitsLocator).bit_length() <= (arcCode >> 1 & bitsLocator).bit_length() + 4
		and isJoined吗(makeLookupPartner(arcCode)))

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
	return 0 < bitGap & 0b11 << (arcCode.bit_length() - 1 >> 1) and isHalfJoinedStrip吗(arcCode)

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
	boxOfCrossAlfa: list[int] = pairTerminals(bitsAlfa, filterfalse(terminalUnpaired.__contains__, range(len(lookupPartner))), lookupPartner)
	boxOfCrossZulu: list[int] = pairTerminals(bitsZulu, filterfalse(terminalUnpaired.__contains__, reversed(range(len(lookupPartner)))), lookupPartner)
	tuple(map(lookupPartner.__setitem__, boxOfCrossAlfa, boxOfCrossZulu, strict=True))
	tuple(map(lookupPartner.__setitem__, boxOfCrossZulu, boxOfCrossAlfa, strict=True))
	return lookupPartner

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

def reflectArcCodePileDeadEnd(arcCode: int) -> int:
	"""Reflect a pile arch code across the road, with or without the start of the strand.

	(AI generated docstring)

	You can reflect the half of a dead-end counter. In a dead-end counter, the strand of leaf 1
	starts at a dead end, and the start of the strand can lie among the terminals. A nonnegative arch
	code is a pile arch code without the start, as `reflectArcCodePile` describes. A negative arch
	code holds the start, and its complement `~arcCode` equals
	`arcCodePile << arcCodePile.bit_length() | bitStart`. In that packed value, `arcCodePile` is the
	pile arch code of the other terminals, and `bitStart` has a single bit 1 at the position of the
	start in the layout of `arcCodePile`. The position of `bitStart` therefore names the side of the
	start and the place of the start among the terminals of that side. Reflection exchanges side alfa
	and side zulu in both `arcCodePile` and `bitStart`.

	Parameters
	----------
	arcCode : int
		Pile arch code with or without the start of the strand.

	Returns
	-------
	arcCodeReflected : int
		Arch code of the reflected half. The arch code holds the start of the strand when `arcCode`
		holds the start.
	"""
	if 0 <= arcCode:
		return reflectArcCodePile(arcCode)
	arcCode = ~arcCode
	bitStart: int = arcCode & (1 << (arcCode.bit_length() >> 1)) - 1
	arcCode = reflectArcCodePile(arcCode >> (arcCode.bit_length() >> 1))
	return ~(arcCode << arcCode.bit_length() | reflectArcCodePile(bitStart))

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
