from __future__ import annotations

from itertools import filterfalse
from mapFolding.algorithms.matrixMeanders import count
from operator import add, mul
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Iterator, Sequence
	from mapFolding.dataBaskets import StateMeandersAxis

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
