"""OEIS sequence values, the command line, triangle layouts, and local b-file updates, `mapFolding.oeis`."""
from __future__ import annotations

from itertools import chain, product as CartesianProduct
from mapFolding.kitFilesystem import readText, writeText
from mapFolding.oeis import (
	configureStorage, format_bFile, getMetadata, getOEISids, getTotalFoldsKnown, getTriangle, getTriangleCells, getTriangleDiagonal,
	getValuesKnown, OEIS_for_n, oeisIDfor_n, settingsOEIS, updateTriangle, updateValuesKnown)
from mapFolding.oeis._beDRY import formatOEISid, makeValuesKnown, parse_bFile, parseEntry, parseOffset
from mapFolding.oeis._kitFilesystem import (
	makePathFilename_bFile, makePathFilenameEntry, readTerms, readValuesPublished, removeTermsPublished, updateTerms)
from mapFolding.tests import assertEqualTo, messageTestFailure
from mapFolding.tests.dataSamples.triangles import sequenceHalf, triangleHalf
from mapFolding.theSSOT import settingsPackage
from pathlib import Path
from typing import TYPE_CHECKING
import pytest
import re as regex
import sys

if TYPE_CHECKING:
	from _pytest.capture import CaptureResult
	from collections.abc import Mapping
	from mapFolding.oeis import OEISid
	from mapFolding.theTypes import 形Triangle
	from typing import LiteralString

@pytest.mark.parametrize('oeisID, n, f', tuple(chain(
	CartesianProduct(('A000136',), (1, 3), ('A000560', 'A001011 and A001010', 'A223094 and A000682', 'A223095, A077014, and A000682',
	'A227167', 'A000682'))
	, CartesianProduct(('A000560',), (2, 3), ('A000136', 'A000682'))
	, CartesianProduct(('A000682',), (1, 3), ('A000560', 'A001010', 'A223094', 'A259689', 'A301620', 'A337581', 'A077460, A005316, and A223093'
		, 'A223093 and A005316', 'A223093 and A077014', 'A000136, A077014, and A223095', 'A223094 and A000682', 'A259702 and A000682'
		, 'A333971 and A000682', 'A334615 and A000682', 'A060206 and A000560', 'A000136'))
	, CartesianProduct(('A001010',), (1, 3), ('A001011 and A000682', 'A007822 and A000682'))
	, CartesianProduct(('A001011',), (1, 3), ('A001010 and A000682',))
	, CartesianProduct(('A005315',), (0, 3), ('A077460, A005316, and A060206', 'A078591', 'A085973 and A077054', 'A208357', 'A005316'))
	, CartesianProduct(('A005316',), (0, 3), ('A077014', 'A077054 and A005315', 'A077460, A005315, and A060206', 'A078592 and A005315'
		, 'A227167, A217310, and A217318', 'A000682 and A223093'))
	, CartesianProduct(('A005316',), range(2, 47, 2), ('A005316 and A077055',))
	, CartesianProduct(('A007822',), (1, 3), ('A001010',))
	, CartesianProduct(('A060206',), (0, 3), ('A077460, A005315, and A005316', 'A000682'))
	, CartesianProduct(('A077014',), (0, 3), ('A000682 and A223093', 'A223095 and A000682', 'A005316'))
	, CartesianProduct(('A077054',), (0, 3), ('A085973 and A005315', 'A005316'))
	, CartesianProduct(('A077055',), (1, 2, 3, 4, 7, 42, 43, 44, 45, 46), ('A078592', 'A005316', 'A005316 and A223096', None))
	, CartesianProduct(('A223096',), (0, 1, 3, 7), ('A005316 and A077055',))
	, CartesianProduct(('A223096',), (0, 1, 3, 7), (None,))
	, CartesianProduct(('A077460',), (0, 3), ('A005315, A005316, and A060206', 'A000682 and A005316'))
	, CartesianProduct(('A078591',), (0, 3), ('A005316', 'A005315'))
	, CartesianProduct(('A078592',), (0, 3), ('A005316',))
	, CartesianProduct(('A085973',), (0, 3), ('A077054 and A005315', 'A005316'))
	, CartesianProduct(('A208357',), (1, 3), ('A005315', 'A005316'))
	, CartesianProduct(('A217310',), (1, 3), ('A223093', 'A227167, A217318, and A005316', 'A000682 and A005316'))
	, CartesianProduct(('A217318',), (1, 3), ('A223095', 'A227167, A217310, and A005316', 'A005316 and A000682'))
	, CartesianProduct(('A223093',), (1, 3), ('A217310', 'A223094 and A223095', 'A000682 and A077014', 'A000682 and A005316'))
	, CartesianProduct(('A223094',), (1, 3), ('A223094 and A000682', 'A223093 and A223095', 'A000682'))
	, CartesianProduct(('A223095',), (1, 3), ('A077014, and A000682', 'A223094 and A223093', 'A217318', 'A000682 and A005316'))
	, CartesianProduct(('A227167',), (1, 3), ('A217310, A217318, and A005316', 'A000136'))
	, CartesianProduct(('A259689',), (2, 3), ('A000682',))
	, CartesianProduct(('A259702',), (2, 3), ('A301620', 'A000682'))
	, CartesianProduct(('A301620',), (1, 3), ('A334615, A301620, and A000682', 'A259689', 'A259702', 'A000682'))
	, CartesianProduct(('A333971',), (2, 3), ('A000682',))
	, CartesianProduct(('A334615',), (2, 3), ('A000560', 'A001010', 'A259702', 'A337581', 'A227167', 'A223094', 'A301620', 'A005316 and A223093'
		, 'A005316 and A217310', 'A000682'))
	, CartesianProduct(('A337581',), (2, 3), ('A000682',))
	, CartesianProduct(('A000108', 'A001246', 'A001263', 'A001405', 'A002057', 'A002415', 'A002694', 'A006659', 'A007746', 'A008828', 'A014137', 'A014140', 'A060972', 'A401693')
		, (7,), (None,))
	, CartesianProduct(('A053121', 'A259974', 'A380369'), (10,), (None,))
	, CartesianProduct(('A004148',), (0, 1, 3, 7), (None,))
	, CartesianProduct(('A068253',), (1, 3, 7), ('A078099',))
	, CartesianProduct(('A204352',), (0, 3, 7), ('A380367',))
	, CartesianProduct(('A078099',), (1, 4, 6, 7), (None,))
	, CartesianProduct(('A380367',), (0, 1, 4, 7, 8, 9), ('A005316 and A076876 and A204352',))
	, CartesianProduct(('A400632',), (8, 9, 31), (None,))
	, CartesianProduct(('A400633',), (10, 13, 14, 129), (None,))
	, CartesianProduct(('A400638',), (20, 21, 24), ('A400429',))
	, CartesianProduct(('A401694',), (1, 2, 3, 7), ('A014140', 'A014137 and A401693', None))
)))
def test_oeisIDfor_n(oeisID: OEISid, n: int, f: LiteralString | None, expected: int) -> None:
	"""Each sequence meets its offset and n = 3."""
	assertEqualTo(oeisIDfor_n(oeisID, n, f), expected, oeisIDfor_n.__name__, oeisID, n, f)

@pytest.mark.parametrize('oeisID, n, flow', tuple(chain(
	CartesianProduct(('A000136',), (1, 3)
		, (boxOfFlowsMapFolding := ('daoOfMapFolding', 'daoOfMapFoldingNumba', 'numba', 'theorem2', 'theorem2Numba')))
	, CartesianProduct(('A001415', 'A001416'), (0, 3), boxOfFlowsMapFolding)
	, CartesianProduct(('A001417', 'A195646'), (0,), boxOfFlowsMapFolding)
	, CartesianProduct(('A001418',), (1,), boxOfFlowsMapFolding)
	, CartesianProduct(('A000682',), (1, 3)
		, (boxOfFlowsMeanders := ('matrixMeanders', 'matrixNumPy', 'matrixPandas', 'matrixPolars', 'prune', 'pruneNumPy', 'prunePandas')))
	, CartesianProduct(('A005316',), (0, 3), boxOfFlowsMeanders)
	, CartesianProduct(('A007822',), (1, 3), (
		'algorithm', 'algorithmNumba', 'asynchronous', 'matrixAxisPileDeadEnd', 'matrixAxisPileDeadEndOrbit', 'matrixAxisStrip'
		, 'matrixAxisStripOrbit', 'matrixAxisStripOrbitNumba', 'prune', 'pruneTheorem2', 'pruneTheorem2Numba', 'theorem2', 'theorem2Numba'))
	, CartesianProduct(('A223096',), (0, 3), ('matrixAxisPile', 'matrixAxisPileNumPy', 'matrixAxisPileOrbit'))
	, CartesianProduct(('A223096',), (0, 3), ('matrixAxisPileDeadEnd', 'matrixAxisPileDeadEndOrbit'))
	, CartesianProduct(('A223096',), (0, 3), ('matrixAxisStripGap', 'matrixAxisStripGapOrbit'))
)))
def test_oeisIDfor_nFlow(oeisID: OEISid, n: int, flow: LiteralString, expected: int) -> None:
	assertEqualTo(oeisIDfor_n(oeisID, n, flow=flow), expected, oeisIDfor_n.__name__, oeisID, n, flow=flow)

@pytest.mark.parametrize('oeisID, n, expected, match', (
	pytest.param('A000136', -5, ValueError, 'need a non-negative integer', id='negative')
	, pytest.param('A000136', 'NE', ValueError, "allegedInt = 'NE'", id='stringNE')
	, pytest.param('A000136', 1.5, ValueError, 'allegedInt = 1\\.5', id='fraction')
	, pytest.param('A001418', 0, ArithmeticError, 'not defined for values below `offset = 1`', id='belowOffset')
	, pytest.param('A077055', 0, ArithmeticError, 'not defined for values below `offset = 1`', id='A077055BelowOffset')
	, pytest.param('A999999', 3, KeyError, "'A999999'", id='unregistered')
	, pytest.param('A343358', 4, ValueError, "couldn't find a formula", id='noFormula')
))
def test_oeisIDfor_nError(oeisID: OEISid, n: int, expected: type[Exception], match: str) -> None:
	with pytest.raises(expected, match=match):
		oeisIDfor_n(oeisID, n)

@pytest.mark.parametrize('oeisID, expected', (
	pytest.param('A001415', 'A001415', id='uppercase')
	, pytest.param('a001415', 'A001415', id='lowercase')
	, pytest.param(' A001415 ', 'A001415', id='spaces')
	, pytest.param('\ta001415\n', 'A001415', id='whitespace')
))
def test_formatOEISid(oeisID: OEISid, expected: OEISid) -> None:
	assertEqualTo(formatOEISid(oeisID), expected, formatOEISid.__name__, oeisID)

@pytest.mark.parametrize('mapShape, expected', (
	pytest.param((1, 3), 6, id='p1x3')
	, pytest.param((2, 3), 60, id='p2x3')
	, pytest.param((3, 3), 1368, id='p3x3')
	, pytest.param((999, 999), None, id='p999x999')
))
def test_getTotalFoldsKnown(mapShape: tuple[int, ...], expected: int | None) -> None:
	assertEqualTo(getTotalFoldsKnown(mapShape), expected, getTotalFoldsKnown.__name__, mapShape)

@pytest.mark.parametrize('oeisID', (
	'A000108', 'A000136', 'A000560', 'A000682', 'A001010', 'A001011', 'A001246', 'A001263', 'A001405', 'A001415', 'A001416', 'A001417', 'A001418'
	, 'A002057', 'A002415', 'A002694', 'A005315', 'A005316', 'A006657', 'A006658', 'A006659', 'A006660', 'A006661', 'A006662', 'A007746', 'A007822', 'A008828'
	, 'A014137', 'A014140', 'A045445', 'A053121', 'A060206', 'A060972', 'A076876', 'A077014', 'A077054'
	, 'A077055', 'A077056', 'A077460'
	, 'A078591', 'A078592', 'A085973', 'A086441', 'A107321', 'A195646', 'A204352', 'A208357', 'A217310', 'A217318', 'A223093', 'A223094', 'A223095', 'A223096', 'A227167'
	, 'A259689', 'A259698', 'A259700', 'A259701', 'A259702', 'A259703', 'A259974', 'A260785', 'A276051', 'A287548', 'A301620', 'A322507', 'A331499'
	, 'A333971', 'A334615', 'A337581', 'A339179', 'A346757', 'A354387', 'A380367', 'A380369', 'A385239', 'A395719', 'A400429', 'A400630', 'A400631', 'A400632', 'A400633', 'A400634'
	, 'A400635', 'A400636', 'A400637', 'A401693'
))
def test_getOEISids(capsys: pytest.CaptureFixture[str], oeisID: OEISid) -> None:
	"""Standard output names each registered sequence with its description, and the usage examples."""
	getOEISids()
	printed: CaptureResult[str] = capsys.readouterr()
	assertEqualTo(printed.err, '', getOEISids.__name__)
	assertEqualTo(oeisID in printed.out, True, getOEISids.__name__, oeisID)
	assertEqualTo(getMetadata(oeisID)['description'] in printed.out, True, getOEISids.__name__, oeisID)
	assertEqualTo(tuple(map(printed.out.__contains__, ('Available OEIS sequences:', 'Usage examples:', 'OEIS_for_n A001415 6', "oeisIDfor_n('A001415', 6)")))
		, (True, True, True, True), getOEISids.__name__)

@pytest.mark.parametrize('argv, expected', (
	pytest.param(('OEIS_for_n', 'A000136', '3'), 6, id='A000136-3')
	, pytest.param(('OEIS_for_n', 'A001415', '3'), 60, id='A001415-3')
	, pytest.param(('OEIS_for_n', 'A001415', '6'), 10512, id='A001415-6')
	, pytest.param(('OEIS_for_n', 'A000560', '3'), 2, id='A000560-3')
	, pytest.param(('OEIS_for_n', 'A001418', '1'), 1, id='A001418-1')
))
def test_OEIS_for_n(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...], expected: int) -> None:
	monkeypatch.setattr(sys, 'argv', list(argv))
	OEIS_for_n()
	printed: CaptureResult[str] = capsys.readouterr()
	assertEqualTo(printed.err, '', OEIS_for_n.__name__, argv)
	assert regex.fullmatch(rf'{expected} distinct folding patterns\.\nTime elapsed: \d+\.\d{{3}} seconds\n', printed.out), messageTestFailure(printed.out, expected, OEIS_for_n.__name__, argv)

@pytest.mark.parametrize('argv, exitCode, patternOut, patternErr', (
	pytest.param(('OEIS_for_n',), 2, '', r'(?s).*the following arguments are required.*', id='noArguments')
	, pytest.param(('OEIS_for_n', 'A001415'), 2, '', r'(?s).*the following arguments are required.*', id='nMissing')
	, pytest.param(('OEIS_for_n', 'A999999', '3'), 1, '', "Error: 'A999999'\n", id='unregistered')
	, pytest.param(('OEIS_for_n', 'A001415', '-5'), 1, '', r'(?s)Error: .*non-negative integer.*', id='negative')
	, pytest.param(('OEIS_for_n', 'A001415', 'NE'), 2, '', r'(?s).*invalid int value.*', id='stringNE')
	, pytest.param(('OEIS_for_n', 'A001418', '0'), 1, '', r'(?s)Error: .*not defined.*offset.*', id='belowOffset')
	, pytest.param(('OEIS_for_n', '--help'), 0, r'(?s).*Available OEIS sequences:.*Usage examples:.*', '', id='help')
))
def test_OEIS_for_nError(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...], exitCode: int, patternOut: str
	, patternErr: str) -> None:
	monkeypatch.setattr(sys, 'argv', list(argv))
	with pytest.raises(SystemExit) as exitInformation:
		OEIS_for_n()
	printed: CaptureResult[str] = capsys.readouterr()
	assertEqualTo(exitInformation.value.code, exitCode, OEIS_for_n.__name__, argv)
	assert regex.fullmatch(patternOut, printed.out), messageTestFailure(printed.out, patternOut, OEIS_for_n.__name__, argv)
	assert regex.fullmatch(patternErr, printed.err), messageTestFailure(printed.err, patternErr, OEIS_for_n.__name__, argv)

@pytest.mark.parametrize('contents, expected', (
	pytest.param('', {}, id='empty')
	, pytest.param('# A400429\n\n  # primes\n', {}, id='commentsOnly')
	, pytest.param('2 11\n3\t13\n  5   -17  \n', {2: 11, 3: 13, 5: -17}, id='whitespace')
	, pytest.param('-1 0 # origin\n0 19\n', {-1: 0, 0: 19}, id='commentInline')
	, pytest.param(f'2 {2 ** 100}\n', {2: 2 ** 100}, id='valueBeyondInt64')
))
def test_parse_bFile(contents: str, expected: dict[int, int]) -> None:
	assertEqualTo(parse_bFile(contents), expected, parse_bFile.__name__, contents)

@pytest.mark.parametrize('contents', (
	pytest.param('2 11\n3\n', id='valueAbsent')
	, pytest.param('2 11 13\n', id='valueExtra')
	, pytest.param('<!DOCTYPE html>\n', id='notIntegers')
))
def test_parse_bFileError(contents: str) -> None:
	with pytest.raises(ValueError, match='invalid literal for int'):
		parse_bFile(contents)

@pytest.mark.parametrize('sequence, expected', (
	pytest.param({}, '', id='empty')
	, pytest.param({3: 13, -1: 0, 2: -11}, '-1 0\n2 -11\n3 13\n', id='unordered')
))
def test_format_bFile(sequence: Mapping[int, int], expected: str) -> None:
	"""Write one record for each term, in the order of the indices."""
	assertEqualTo(format_bFile(sequence), expected, format_bFile.__name__, sequence)

@pytest.mark.parametrize('entry, tags, expected', (
	pytest.param('%S A400429 11,13,\n%T A400429 17\n%C A400429 %S\n', 'ST', ['11,13,', '17'], id='tags2')
	, pytest.param('%I A400429 #7\n%N A400429 A %N 2.\n', 'N', ['A %N 2.'], id='tagInContent')
	, pytest.param('%S A400429 11,13\n', 'U', [], id='tagAbsent')
))
def test_parseEntry(entry: str, tags: str, expected: list[str]) -> None:
	"""Return the content of each line with one of the tags."""
	assertEqualTo(parseEntry(entry, tags), expected, parseEntry.__name__, entry, tags)

@pytest.mark.parametrize('entry, expected', (
	pytest.param('%S A400429 11,13\n%O A400429 2,1\n', {2: 11, 3: 13}, id='tagS')
	, pytest.param('%S A400429 11,\n%T A400429 -13,\n%U A400429 0\n%O A400429 -1,2\n', {-1: 11, 0: -13, 1: 0}, id='tagsSTU')
))
def test_makeValuesKnown(entry: str, expected: dict[int, int]) -> None:
	"""Join the terms of the lines, numbered from the first offset."""
	assertEqualTo(parseOffset(entry), min(expected), parseOffset.__name__, entry)
	assertEqualTo(makeValuesKnown(entry), expected, makeValuesKnown.__name__, entry)

def test_makePathFilename_bFile() -> None:
	"""Use the layout of the oeisdata repository."""
	assertEqualTo(makePathFilename_bFile('A400429', Path('oeisdata')), Path('oeisdata', 'files', 'A400', 'b400429.txt')
		, makePathFilename_bFile.__name__, 'A400429')

@pytest.mark.parametrize('oeisID', ('', 'A45', 'a400429', '../../A400429'), ids=['empty', 'digits2', 'lowercase', 'pathRelative'])
def test_makePathFilename_bFileError(oeisID: OEISid) -> None:
	with pytest.raises(ValueError, match='OEIS ID'):
		makePathFilename_bFile(oeisID, Path('oeisdata'))

@pytest.mark.parametrize('oeisID', ('A400429',))
@pytest.mark.parametrize('pathTerms, entry, expected', (
	pytest.param(None, '%S A400429 11,13\n%O A400429 2,1\n', {2: 11, 3: 13}, id='bFileAbsent')
	, pytest.param('2 11\n3 13\n4 17\n', '%S A400429 11,13\n%O A400429 2,1\n', {2: 11, 3: 13, 4: 17}, id='bFileLonger')
), indirect=['pathTerms'])
def test_readValuesPublished(pathTerms: Path, oeisID: OEISid, entry: str, expected: dict[int, int]) -> None:
	"""The entry supplies the terms only if the b-file is absent."""
	pathFilename: Path = makePathFilenameEntry(oeisID, pathTerms)
	writeText(entry, pathFilename)
	assertEqualTo(pathFilename.relative_to(pathTerms), Path('seq', 'A400', 'A400429.seq'), makePathFilenameEntry.__name__, oeisID)
	assertEqualTo(readValuesPublished(oeisID, pathTerms), expected, readValuesPublished.__name__, oeisID, pathTerms)

@pytest.mark.parametrize('oeisID', ('A400429',))
@pytest.mark.parametrize('entry', ('%S A400429 11,13\n%O A400429 2,1\n',), ids=['primes'])
@pytest.mark.parametrize('pathTerms, expected', (
	pytest.param('# primes\n2 11\n4 17\n', '# primes\n4 17\n', id='termPublished')
	, pytest.param('2 11\n3 719\n', '3 719\n', id='valueDifferent')
	, pytest.param('4 17\n', '4 17\n', id='nothingPublished')
), indirect=['pathTerms'])
def test_removeTermsPublished(pathTerms: Path, oeisID: OEISid, entry: str, expected: str) -> None:
	"""Remove a stored term if its index and value are published."""
	writeText(entry, makePathFilenameEntry(oeisID, pathTerms / 'oeisdata'))
	pathFilename: Path = removeTermsPublished(oeisID, pathTerms / 'oeisdata', pathTerms)
	assertEqualTo(pathFilename, makePathFilename_bFile(oeisID, pathTerms), removeTermsPublished.__name__, oeisID, pathTerms)
	assertEqualTo(readText(pathFilename), expected, removeTermsPublished.__name__, oeisID, pathTerms)

@pytest.mark.parametrize('oeisID', ('A400429',))
@pytest.mark.parametrize('pathTerms', (None, '2 11\n'), indirect=True, ids=['absent', 'published'])
def test_removeTermsPublishedAll(pathTerms: Path, oeisID: OEISid) -> None:
	"""No file remains if every stored term is published."""
	writeText('%S A400429 11,13\n%O A400429 2,1\n', makePathFilenameEntry(oeisID, pathTerms / 'oeisdata'))
	pathFilename: Path = removeTermsPublished(oeisID, pathTerms / 'oeisdata', pathTerms)
	assertEqualTo((*pathTerms.rglob(pathFilename.name),), (), removeTermsPublished.__name__, oeisID, pathTerms)

@pytest.mark.parametrize('oeisID', ('A400429',))
@pytest.mark.parametrize('pathTerms, expected', (
	pytest.param(None, {}, id='absent')
	, pytest.param('# primes\n2 11\n', {2: 11}, id='present')
), indirect=['pathTerms'])
def test_readTerms(pathTerms: Path, oeisID: OEISid, expected: dict[int, int]) -> None:
	assertEqualTo(readTerms(oeisID, pathTerms), expected, readTerms.__name__, oeisID, pathTerms)

@pytest.mark.parametrize('oeisID', ('A400429',))
@pytest.mark.parametrize('pathTerms, sequence, expected', (
	pytest.param(None, {3: 13, 2: 11}, '2 11\n3 13\n', id='absent')
	, pytest.param('# primes\n2 701\n5 709\n', {2: 719, 4: 727}, '# primes\n2 701\n4 727\n5 709\n', id='termRetained')
	, pytest.param('5 709\n\n# primes\n2 701\n', {2: 719}, '5 709\n\n# primes\n2 701\n', id='noAddition')
), indirect=['pathTerms'])
def test_updateTerms(pathTerms: Path, oeisID: OEISid, sequence: Mapping[int, int], expected: str) -> None:
	"""Keep each stored term, and write only if a term is new."""
	pathFilename: Path = updateTerms(oeisID, sequence, pathTerms)
	assertEqualTo(pathFilename, makePathFilename_bFile(oeisID, pathTerms), updateTerms.__name__, oeisID, sequence, pathTerms)
	assertEqualTo(readText(pathFilename), expected, updateTerms.__name__, oeisID, sequence, pathTerms)

@pytest.mark.parametrize('oeisID', ('A400429',))
@pytest.mark.parametrize('pathTerms', (None,), indirect=True, ids=['absent'])
def test_updateTermsEmpty(pathTerms: Path, oeisID: OEISid) -> None:
	"""No file is created for no terms."""
	updateTerms(oeisID, {}, pathTerms)
	assertEqualTo((*pathTerms.iterdir(),), (), updateTerms.__name__, oeisID, {}, pathTerms)

@pytest.mark.parametrize('oeisID', ('A400429', pytest.param(' a400429 ', id='a400429Padded')))
@pytest.mark.parametrize('pathTerms, valuesKnown, sequence, expected', (
	pytest.param(None, {}, {2: 11}, '2 11\n', id='absent')
	, pytest.param(None, {2: 11}, {2: 37, 3: 13}, '3 13\n', id='knownValueRetained')
	, pytest.param('  # primes\n2 11\n', {2: 11}, {3: 13}, '  # primes\n2 11\n3 13\n', id='indentedComment')
	, pytest.param('', {}, {2: 11}, '2 11\n', id='empty')
	, pytest.param('# prime observations\n', {}, {2: 11}, '# prime observations\n2 11\n', id='commentsOnly')
	, pytest.param((contents_bFile := '# prime observations\n2 701\n3 709\n'), {2: 701, 3: 709}, {2: 719, 4: 727}
		, '# prime observations\n2 701\n3 709\n4 727\n', id='fileValueRetained')
	, pytest.param(contents_bFile, {2: 701, 3: 709}, {2: 733}, contents_bFile, id='noAddition')
), indirect=['pathTerms', 'valuesKnown'])
def test_updateValuesKnown(pathTerms: Path, valuesKnown: dict[int, int], oeisID: OEISid, sequence: Mapping[int, int], expected: str) -> None:
	"""The b-file holds the expected terms, and the shared known values, updated in place, set the first unknown index."""
	pathFilename: Path = updateValuesKnown(oeisID, sequence, pathTerms)
	assertEqualTo(pathFilename.relative_to(pathTerms), Path('files', 'A400', 'b400429.txt'), updateValuesKnown.__name__, oeisID, sequence)
	assertEqualTo(readText(pathFilename), expected, updateValuesKnown.__name__, oeisID, sequence)
	assert valuesKnown is getMetadata(oeisID)['valuesKnown'], messageTestFailure(getMetadata(oeisID)['valuesKnown'], 'the same dictionary', updateValuesKnown.__name__, oeisID, sequence)
	assertEqualTo(getMetadata(oeisID)['valueUnknown'], max(valuesKnown) + 1, updateValuesKnown.__name__, oeisID, sequence)

@pytest.mark.usefixtures('storageTerms')
@pytest.mark.parametrize('pathTerms', ('2 13\n99999 1597\n',), indirect=True, ids=['published2Computed99999'])
@pytest.mark.parametrize('oeisID', ('A000136', 'A259701', 'A287548'))
def test_configureStorage(pathTerms: Path, oeisID: OEISid) -> None:
	"""The package has computed terms of each `oeisID`, and they remain. OEIS has a value at index 2, and that value takes precedence."""
	valuesKnown: dict[int, int] = getValuesKnown(oeisID)
	valuesKnownPrior: dict[int, int] = dict(valuesKnown)
	configureStorage(pathTerms)
	assertEqualTo(settingsPackage.pathTermsComputed, pathTerms, configureStorage.__name__, pathTerms)
	assertEqualTo(valuesKnown, valuesKnownPrior | {99999: 1597}, configureStorage.__name__, pathTerms)
	assertEqualTo(getMetadata(oeisID)['valueUnknown'], 100000, configureStorage.__name__, pathTerms)
	assert getValuesKnown(oeisID) is valuesKnown

@pytest.mark.usefixtures('storageTerms')
@pytest.mark.parametrize('pathTerms', ('99999 1597\n',), indirect=True, ids=['computed99999'])
@pytest.mark.parametrize('oeisID', ('A000136', 'A259701', 'A287548'))
def test_configureStorageReconfigured(pathTerms: Path, oeisID: OEISid) -> None:
	valuesKnownPrior: dict[int, int] = dict(getValuesKnown(oeisID))
	configureStorage(pathTerms)
	configureStorage(pathTerms / 'absent')
	assertEqualTo(getValuesKnown(oeisID), valuesKnownPrior, configureStorage.__name__, pathTerms / 'absent')

@pytest.mark.usefixtures('storageTerms')
@pytest.mark.parametrize('pathTerms', ('99999 1597\n100000 4181\n',), indirect=True, ids=['computed99999And100000'])
@pytest.mark.parametrize('oeisID', ('A000136', 'A259701', 'A287548'))
def test_configureStorageSources(pathTerms: Path, oeisID: OEISid) -> None:
	"""The first additional source takes precedence over the second, and both take precedence over the destination. No other source remains."""
	boxOfPathsTerms: tuple[Path, Path] = (pathTerms / 'first', pathTerms / 'second')
	writeText('99998 34\n', makePathFilename_bFile(oeisID, boxOfPathsTerms[0]))
	writeText('99998 55\n99999 2584\n', makePathFilename_bFile(oeisID, boxOfPathsTerms[1]))
	configureStorage(pathTerms, boxOfPathsTerms=boxOfPathsTerms)
	assertEqualTo(getValuesKnown(oeisID), readValuesPublished(oeisID, settingsOEIS.path_oeisdata) | {99998: 34, 99999: 2584, 100000: 4181}
		, configureStorage.__name__, pathTerms, boxOfPathsTerms=boxOfPathsTerms)

@pytest.mark.usefixtures('storageTerms')
@pytest.mark.parametrize('pathTerms', ('99999 1597\n',), indirect=True, ids=['computed99999'])
@pytest.mark.parametrize('oeisID', ('A000136', 'A259701', 'A287548'))
def test_configureStorageSourcesNone(pathTerms: Path, oeisID: OEISid) -> None:
	"""An empty `boxOfPathsTerms` removes the additional sources, so only the terms from OEIS and from the destination remain."""
	configureStorage(pathTerms, boxOfPathsTerms=())
	assertEqualTo(getValuesKnown(oeisID), readValuesPublished(oeisID, settingsOEIS.path_oeisdata) | {99999: 1597}
		, configureStorage.__name__, pathTerms, boxOfPathsTerms=())

@pytest.mark.usefixtures('storageTerms')
@pytest.mark.parametrize('pathTerms', (None,), indirect=True, ids=['absent'])
@pytest.mark.parametrize('oeisID', ('A000136',))
def test_updateValuesKnownDestination(pathTerms: Path, oeisID: OEISid) -> None:
	"""Without `pathTerms`, the writer uses the destination at the time of the call."""
	configureStorage(pathTerms)
	pathFilename: Path = updateValuesKnown(oeisID, {99999: 1597})
	assertEqualTo(pathFilename, makePathFilename_bFile(oeisID, pathTerms), updateValuesKnown.__name__, oeisID, {99999: 1597})
	assertEqualTo(readTerms(oeisID, pathTerms), {99999: 1597}, updateValuesKnown.__name__, oeisID, {99999: 1597})

@pytest.mark.parametrize('oeisID', ('A400429',))
@pytest.mark.parametrize('pathTerms, valuesKnown', ((None, {}),), indirect=True, ids=['empty'])
@pytest.mark.parametrize('triangle, expected', (pytest.param(triangleHalf, {2: 503, 3: 509, 4: 521, 5: 523, 6: 541}, id='triangleHalf'),))
def test_updateTriangle(pathTerms: Path, valuesKnown: dict[int, int], oeisID: OEISid, triangle: 形Triangle, expected: dict[int, int]) -> None:
	pathFilename: Path = updateTriangle(oeisID, triangle, pathTerms)
	assertEqualTo(pathFilename.relative_to(pathTerms), Path('files', 'A400', 'b400429.txt'), updateTriangle.__name__, oeisID, triangle)
	assertEqualTo(valuesKnown, expected, updateTriangle.__name__, oeisID, triangle)

@pytest.mark.parametrize('oeisID', ('A400429',))
@pytest.mark.parametrize('valuesKnown, expected', (
	pytest.param(sequenceHalf, {2: [601], 3: [607], 4: [613, 617], 5: [619]}, id='sequenceHalf')
	, pytest.param({2: 11, 5: 19}, {2: [11]}, id='gapAfterFirst')
	, pytest.param({5: 19}, {}, id='gapAtOffset')
), indirect=['valuesKnown'])
def test_getTriangle(valuesKnown: dict[int, int], oeisID: OEISid, expected: 形Triangle) -> None:
	"""Fill rows from A400429's offset through the first gap.

	(AI generated docstring)

	Row n has floor(n/2) cells and the first row is n = 2. The last
	row retains any terms available before the first missing index.
	"""
	assertEqualTo(getTriangle(oeisID), expected, getTriangle.__name__, oeisID)

@pytest.mark.parametrize('oeisID', ('A400429',))
@pytest.mark.parametrize('valuesKnown', (sequenceHalf,), indirect=True, ids=['sequenceHalf'])
@pytest.mark.parametrize('次diagonal, expected', (pytest.param(1, {2: 601, 3: 607, 4: 617}, id='1'), pytest.param(2, {4: 613, 5: 619}, id='2')))
def test_getTriangleDiagonal(valuesKnown: dict[int, int], oeisID: OEISid, 次diagonal: int, expected: dict[int, int]) -> None:
	"""Select A400429's diagonal j from the known cells.

	(AI generated docstring)

	The one-based column is floor(n/2) - j + 1. Row 5 has only column 1,
	which belongs to diagonal 2.
	"""
	assertEqualTo(getTriangleDiagonal(oeisID, 次diagonal), expected, getTriangleDiagonal.__name__, oeisID, 次diagonal)

@pytest.mark.parametrize('oeisID', ('A400429',))
@pytest.mark.parametrize('valuesKnown, expected', (
	pytest.param(sequenceHalf, {(2, 1): 601, (3, 1): 607, (4, 1): 613, (4, 2): 617, (5, 1): 619}, id='sequenceHalf')
	, pytest.param({2: 11, 5: 19}, {(2, 1): 11, (4, 2): 19}, id='gapAfterFirst')
	, pytest.param({5: 19}, {(4, 2): 19}, id='gapAtOffset')
), indirect=['valuesKnown'])
def test_getTriangleCells(valuesKnown: dict[int, int], oeisID: OEISid, expected: dict[tuple[int, int], int]) -> None:
	"""Keep cell coordinates across missing b-file indices.

	(AI generated docstring)

	A400429 starts at index 2 and column 1. Its row lengths are
	1, 1, 2, 2, so index 5 is row 4, column 2 even with missing terms.
	"""
	assertEqualTo(getTriangleCells(oeisID), expected, getTriangleCells.__name__, oeisID)

def test_getTriangleUnknown() -> None:
	"""Report the unregistered triangle ID in a KeyError.

	(AI generated docstring)
	"""
	with pytest.raises(KeyError, match=r"^'A000045'$"):
		getTriangle('A000045')
