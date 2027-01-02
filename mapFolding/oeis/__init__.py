from __future__ import annotations

from mapFolding.oeis._beDRY import format_bFile as format_bFile
from mapFolding.oeis._dataBaskets import MetadataOEISid as MetadataOEISid
from mapFolding.oeis._theSSOT import settingsOEIS as settingsOEIS
from mapFolding.oeis._theTypes import OEISid as OEISid

# isort: split
from mapFolding.oeis._metadata import (
	boxOfOEISidTriangle as boxOfOEISidTriangle, configureStorage as configureStorage, getMetadata as getMetadata, getTriangle as getTriangle,
	getTriangleCells as getTriangleCells, getTriangleDiagonal as getTriangleDiagonal, getValuesKnown as getValuesKnown, oeisName as oeisName,
	updateTriangle as updateTriangle, updateValuesKnown as updateValuesKnown)

# isort: split
from mapFolding.oeis._benchmark import printEasyRunBenchmark as printEasyRunBenchmark, printEasyRunTriangle as printEasyRunTriangle
from mapFolding.oeis._mapShape import getTotalFoldsKnown as getTotalFoldsKnown, makeMapShape as makeMapShape
from mapFolding.oeis._symbolicRelations import boxOfRelations as boxOfRelations, 形Relation as 形Relation

# isort: split
from mapFolding.oeis._byID import oeisIDfor_n as oeisIDfor_n
from mapFolding.oeis._symbolic import (
	callStored吗 as callStored吗, getOEISid as getOEISid, makeIndicesCall as makeIndicesCall, makeInstancesRelation as makeInstancesRelation,
	makeSolutionsSymbolic as makeSolutionsSymbolic, makeTermLast as makeTermLast, substituteValuesKnown as substituteValuesKnown,
	updateValuesSolved as updateValuesSolved)
from mapFolding.oeis.A400429 import (
	A005315of0 as A005315of0, A005315of1 as A005315of1, A005315of2 as A005315of2, A005315of3 as A005315of3, A005315of4 as A005315of4,
	A005315of5 as A005315of5, A005315of6 as A005315of6, A005315of7 as A005315of7, A005315of8 as A005315of8, A005315of9 as A005315of9,
	A005315of10 as A005315of10, A005315of11 as A005315of11, boxOfA005315of as boxOfA005315of, boxOfDiagonals as boxOfDiagonals,
	diagonal1 as diagonal1, diagonal2 as diagonal2, diagonal3 as diagonal3, diagonal4 as diagonal4, diagonal5 as diagonal5,
	diagonal6 as diagonal6, diagonal7 as diagonal7, diagonal8 as diagonal8, diagonal9 as diagonal9, diagonal10 as diagonal10,
	diagonal11 as diagonal11)

# isort: split
from mapFolding.oeis._oeisdata import update_oeisdata as update_oeisdata

# isort: split
from mapFolding.oeis._commandLine import getOEISids as getOEISids, OEIS_for_n as OEIS_for_n
