"""Reflections of the arch codes of half meanders, the pairing of their terminals, and whether a half joins its half-turn image."""
from __future__ import annotations

from mapFolding.algorithms.matrixAxis import (
	endStrandAtDeadEnd, getBitsLocator, isHalfJoinedDeadEnd吗, isHalfJoinedStripGap吗, isHalfJoinedStrip吗, isHalfJoined吗, isJoined吗,
	makeLookupPartner, makeLookupPartnerStrip, pairTerminals, reflectArcCode, reflectArcCodeDeadEnd, reflectArcCodeStrip,
	reflectArcCodeStripGap)
from mapFolding.dataBaskets import StateMeandersAxis
from mapFolding.synthesized.matrixMeanders import matrixAxisStripOrbit, matrixAxisStripOrbitNumba
from mapFolding.tests import assertEqualTo
from typing import TYPE_CHECKING
import pytest

if TYPE_CHECKING:
	from hunterMakesPy import CallableFunction

@pytest.mark.parametrize('bitsAlfa, bitsZulu, expected', (
	pytest.param(20, 1, -14, id='archAlfa'),
	pytest.param(5, 5, -15, id='archCrossing'),
	pytest.param(81, 84, -3873, id='archCrossingArchesBeside'),
	pytest.param(84, 81, -42754, id='archAlfaArchCrossing'),
))
def test_endStrandAtDeadEnd(bitsAlfa: int, bitsZulu: int, expected: int) -> None:
	assertEqualTo(endStrandAtDeadEnd(bitsAlfa, bitsZulu), expected, endStrandAtDeadEnd.__name__, bitsAlfa, bitsZulu)

@pytest.mark.parametrize('arcCode, expected', ((15, 21), (22, 21), (249, 341)))
def test_getBitsLocator(arcCode: int, expected: int) -> None:
	assertEqualTo(getBitsLocator(arcCode), expected, getBitsLocator.__name__, arcCode)

@pytest.mark.parametrize('arcCode, expected', (
	pytest.param(22, False, id='startAbsent'),
	pytest.param(-14, True, id='startOnly'),
	pytest.param(-15, False, id='startZuluOnly'),
	pytest.param(-3873, False, id='startZulu'),
	pytest.param(-3857, True, id='startAlfa'),
	pytest.param(-42754, False, id='startAlfaTerminalsZuluMore'),
))
def test_isHalfJoinedDeadEnd吗(arcCode: int, expected: bool) -> None:
	assert isHalfJoinedDeadEnd吗(arcCode) is expected, f"`{isHalfJoinedDeadEnd吗.__name__}({arcCode})` is not `{expected}`."

@pytest.mark.parametrize('arcCode, expected', (
	pytest.param(49, False, id='strip6gap0'),
	pytest.param(50, True, id='strip6gap1'),
	pytest.param(52, True, id='strip6gap2'),
	pytest.param(13832, False, id='strip108gap3'),
	pytest.param(14600, True, id='strip114gap3'),
	pytest.param(14608, True, id='strip114gap4'),
))
def test_isHalfJoinedStripGap吗(arcCode: int, expected: bool) -> None:
	assert isHalfJoinedStripGap吗(arcCode) is expected, f"`{isHalfJoinedStripGap吗.__name__}({arcCode})` is not `{expected}`."

@pytest.mark.parametrize('arcCode, expected', ((6, True), (26, True), (28, True), (108, False), (114, True)))
def test_isHalfJoinedStrip吗(arcCode: int, expected: bool) -> None:
	assert isHalfJoinedStrip吗(arcCode) is expected, f"`{isHalfJoinedStrip吗.__name__}({arcCode})` is not `{expected}`."

@pytest.mark.parametrize('arcCode, expected', (
	pytest.param(15, True, id='archCrossing'),
	pytest.param(63, True, id='archesCrossing'),
	pytest.param(22, True, id='archAlfa'),
	pytest.param(41, False, id='archZulu'),
	pytest.param(249, False, id='archCrossingToCenter'),
	pytest.param(246, True, id='archesThroughCenter'),
))
def test_isHalfJoined吗(arcCode: int, expected: bool) -> None:
	assert isHalfJoined吗(arcCode) is expected, f"`{isHalfJoined吗.__name__}({arcCode})` is not `{expected}`."

@pytest.mark.parametrize('lookupPartner, expected', (
	pytest.param((0,), True, id='startOnly'),
	pytest.param((1, 0), True, id='arch'),
	pytest.param((1, 0, 3, 2), True, id='archesBeside'),
	pytest.param((3, 2, 1, 0), True, id='archesNested'),
	pytest.param((3, 2, 1, 0, 5, 4), False, id='archToCenter'),
	pytest.param((1, 0, 5, 4, 3, 2), True, id='archesThroughCenter'),
	pytest.param((1, 0, 2, 4, 3), True, id='archesToStart'),
	pytest.param((4, 1, 3, 2, 0), False, id='archToStart'),
))
def test_isJoined吗(lookupPartner: tuple[int, ...], expected: bool) -> None:
	assert isJoined吗(lookupPartner) is expected, f"`{isJoined吗.__name__}({lookupPartner})` is not `{expected}`."

@pytest.mark.parametrize('arcCode, terminalUnpaired, expected', (
	pytest.param(15, (), [1, 0], id='archCrossing'),
	pytest.param(63, (), [3, 2, 1, 0], id='archesCrossing'),
	pytest.param(22, (), [1, 0], id='archAlfa'),
	pytest.param(249, (), [3, 2, 1, 0, 5, 4], id='archCrossingToCenter'),
	pytest.param(246, (), [1, 0, 5, 4, 3, 2], id='archesThroughCenter'),
	pytest.param(3, (0,), [0], id='startOnly'),
	pytest.param(60, (2,), [1, 0, 2, 4, 3], id='startBetweenArches'),
))
def test_makeLookupPartner(arcCode: int, terminalUnpaired: tuple[int, ...], expected: list[int]) -> None:
	assertEqualTo(makeLookupPartner(arcCode, *terminalUnpaired), expected, makeLookupPartner.__name__, arcCode, *terminalUnpaired)

@pytest.mark.parametrize('arcCode, expected', (
	(6, [1, 0]), (26, [1, 0, 3, 2]), (28, [3, 2, 1, 0]), (108, [3, 2, 1, 0, 5, 4]), (114, [1, 0, 5, 4, 3, 2])))
def test_makeLookupPartnerStrip(arcCode: int, expected: list[int]) -> None:
	assertEqualTo(makeLookupPartnerStrip(arcCode), expected, makeLookupPartnerStrip.__name__, arcCode)

@pytest.mark.parametrize('bitsSide, boxOfTerminals, expected', (
	pytest.param(81, (0, 1, 2), ([0], [0, 2, 1, 3, 4, 5]), id='archCrossingArch'),
	pytest.param(84, (5, 4, 3), ([3], [0, 1, 2, 3, 5, 4]), id='archArchCrossing'),
	pytest.param(1, (), ([], [0, 1, 2, 3, 4, 5]), id='terminalsNone'),
))
def test_pairTerminals(bitsSide: int, boxOfTerminals: tuple[int, ...], expected: tuple[list[int], list[int]]) -> None:
	"""The function returns the terminals whose arches cross the road, and `lookupPartner` holds the pairs of the other terminals.

	(AI generated docstring)
	"""
	lookupPartner: list[int] = [0, 1, 2, 3, 4, 5]
	assertEqualTo((pairTerminals(bitsSide, iter(boxOfTerminals), lookupPartner), lookupPartner), expected, pairTerminals.__name__, bitsSide
		, boxOfTerminals)

@pytest.mark.parametrize('arcCode, expected', ((15, 15), (22, 41), (41, 22), (63, 63), (249, 246), (246, 249)))
def test_reflectArcCode(arcCode: int, expected: int) -> None:
	assertEqualTo(reflectArcCode(arcCode), expected, reflectArcCode.__name__, arcCode)

@pytest.mark.parametrize('arcCode, expected', (
	pytest.param(22, 41, id='startAbsent'),
	pytest.param(-14, -15, id='startAlfaOnly'),
	pytest.param(-15, -14, id='startZuluOnly'),
	pytest.param(-3873, -3857, id='startZulu'),
	pytest.param(-3857, -3873, id='startAlfa'),
))
def test_reflectArcCodeDeadEnd(arcCode: int, expected: int) -> None:
	assertEqualTo(reflectArcCodeDeadEnd(arcCode), expected, reflectArcCodeDeadEnd.__name__, arcCode)

@pytest.mark.parametrize('reflect', (pytest.param(reflectArcCodeStrip, id='Python'), pytest.param(matrixAxisStripOrbitNumba.reflectArcCode, id='Numba')))
@pytest.mark.parametrize('arcCode, expected', ((6, 6), (26, 26), (28, 28), (108, 114), (114, 108)
	, pytest.param((1 << 63) - (1 << 32) + 2, (3 << 61) + (1 << 60) - (1 << 30), id='bitWidth63')))
def test_reflectArcCodeStrip(reflect: CallableFunction[[int], int], arcCode: int, expected: int) -> None:
	assertEqualTo(reflect(arcCode), expected, reflect.__name__, arcCode)

@pytest.mark.parametrize('arcCode, expected', (
	pytest.param(49, 52, id='strip6gap0'),
	pytest.param(50, 50, id='strip6gap1'),
	pytest.param(52, 49, id='strip6gap2'),
	pytest.param(13832, 14600, id='strip108gap3'),
	pytest.param(14600, 13832, id='strip114gap3'),
	pytest.param(14608, 13828, id='strip114gap4'),
))
def test_reflectArcCodeStripGap(arcCode: int, expected: int) -> None:
	assertEqualTo(reflectArcCodeStripGap(arcCode), expected, reflectArcCodeStripGap.__name__, arcCode)

@pytest.mark.parametrize('count', (pytest.param(matrixAxisStripOrbit.doTheNeedful, id='Python'), pytest.param(matrixAxisStripOrbitNumba.doTheNeedful, id='Numba')))
@pytest.mark.parametrize('boundary, lookupMeanders, expected', (
	pytest.param(3, {6: 1}, 28, id='narrow'),
	pytest.param(3, {(1 << 63) - (1 << 32) + 2: 2}, 83, id='wide'),
	pytest.param(3, {6: 5, (1 << 63) - (1 << 32) + 2: 3}, 264, id='narrowAndWide'),
))
def test_matrixAxisStripOrbitWide(count: CallableFunction[[StateMeandersAxis], StateMeandersAxis], boundary: int, lookupMeanders: dict[int, int]
		, expected: int) -> None:
	"""An arch code that could outgrow 63 bits continues with Python integers, so both counters give the same total.

	(AI generated docstring)

	Three transfers of the first arch code, 6, count 28 meanders, which is A007822(5).
	"""
	assertEqualTo(count(StateMeandersAxis(40, 'strip', boundary, lookupMeanders)).totalMeanders, expected, count.__module__, boundary, lookupMeanders)
