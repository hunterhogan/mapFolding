"""Access shared identifier mappings and estimated counts for source generation.

(AI generated docstring)

You can use this module to inspect package roots, source and generated module identifiers,
state names, and selected progress estimates. The specialized mappings are independent
copies of the base mapping, while each mapping remains mutable.

Contents
--------
Variables
	default
		Access the base identifier and filesystem defaults for module generation.
	defaultMapFolding
		Access identifier and output defaults for multidimensional folding modules.
	defaultMapFoldingNxN
		Access identifier and output defaults for the modules that count the foldings of n × n maps.
	defaultMapFoldingSymmetric
		Access identifier and output defaults for symmetric folding modules.
	defaultMatrixAxis
		Access identifier and output defaults for axis-meander modules.
	defaultMatrixMeanders
		Access identifier and output defaults for matrix-meander modules.
	defaultOEIS
		Access identifier and output defaults for the OEIS formula module and its tests and samples.
	lookupMapFoldingEstimates
		Look up selected estimates of `totalFolds` for expensive map shapes.
"""
from __future__ import annotations

from copy import deepcopy
from mapFolding.kitFilesystem import getPathRootJobDEFAULT
from mapFolding.theSSOT import settingsPackage
from mapFolding.theTypes import Default
from pathlib import PurePosixPath
from typing import Final

default = Default(
	filesystem={
		'jobModule': PurePosixPath(getPathRootJobDEFAULT())
		, 'pathRoot': PurePosixPath(settingsPackage.pathPackage)
		, 'sourcePackage': PurePosixPath(settingsPackage.pathPackage)
	}
	, function={
		'counting': 'count'
		, 'dispatcher': 'doTheNeedful'
		, 'numbaDecorator': 'jit'
		, 'numbaModule': 'jit_module'
		, 'numbaVectorize': 'vectorize'
	}
	, logicalPath={
		'algorithm': 'algorithms'
		, 'default': ''
		, 'synthetic': 'synthesized'
		, 'numba': 'numba'
	}
	, module={
		'dataBasket': 'dataBaskets'
		, 'algorithmNumba': 'algorithmNumba'
		, 'default': ''
		, 'package': settingsPackage.identifierPackage
		, 'initializeState': 'initializeState'
	}
	, variable={
		'counting': 'groupsOfFolds'
		, 'numbaProgressBar': 'ProgressBarGroupsOfFolds'
		, 'stateInstance': 'state'
	}
)
"""Access the base identifier and filesystem defaults for module generation.

(AI generated docstring)

This mapping supplies package roots, source and generated logical paths, state names,
and base counting and dispatcher names. The specialized defaults copy this mapping.
"""

defaultMapFolding: Default = deepcopy(default)
"""Access identifier and output defaults for multidimensional folding modules.

(AI generated docstring)

This mapping extends the base defaults with state initialization, Theorem 2 variants,
compilation variants, and the source algorithm identifiers.
"""
defaultMapFolding['function'].update({
	'initializeState': 'transitionOnGroupsOfFolds'
})
defaultMapFolding['module'].update({
	'algorithm': 'daoOfMapFolding'
	, 'algorithmNumba': 'daoOfMapFoldingNumba'
	, 'countParallelNumba': 'countParallelNumba'
	, 'inlineNumba': 'inlineNumba'
	, 'theorem2': 'theorem2'
	, 'theorem2Numba': 'theorem2Numba'
	, 'theorem2Trimmed': 'theorem2Trimmed'
})
defaultMapFolding['variable'].update({
	'counting': 'groupsOfFolds'
	, 'stateDataclass': 'StateMapFolding'
	, 'stateDataclassParallel': 'StateMapFoldingParallel'
})
defaultMapFolding['logicalPath']['default'] = defaultMapFolding['logicalPath']['algorithm']
defaultMapFolding['module']['default'] = defaultMapFolding['module']['algorithm']

defaultMapFoldingNxN: Default = deepcopy(default)
"""Access identifier and output defaults for the modules that count the foldings of n × n maps.

(AI generated docstring)

This mapping extends the base defaults with the functions of `mapFolding.algorithms.pNxN` and the
identifiers of that module and of its Numba variant.
"""
defaultMapFoldingNxN['function'].update({
	'countBits': 'countBits'
	, 'getGaps': 'getGaps'
	, 'generateFolds': 'generateFolds'
})
defaultMapFoldingNxN['module'].update({
	'algorithm': 'pNxN'
	, 'algorithmNumba': 'pNxNNumba'
})
defaultMapFoldingNxN['logicalPath']['default'] = defaultMapFoldingNxN['logicalPath']['algorithm']
defaultMapFoldingNxN['module']['default'] = defaultMapFoldingNxN['module']['algorithm']

defaultMapFoldingSymmetric: Default = deepcopy(defaultMapFolding)
"""Access identifier and output defaults for symmetric folding modules.

(AI generated docstring)

This mapping extends the map-folding defaults with symmetric state, filtering, worker
management, and synchronous and asynchronous generation identifiers.
"""
defaultMapFoldingSymmetric['function'].update({
	'_processCompletedFutures': '_processCompletedFutures'
	, 'activeLeafGreaterThan0': 'activeLeafGreaterThan0'
	, 'filterAsymmetricFolds': 'filterAsymmetricFolds'
	, 'getSymmetricTotalFolds': 'getSymmetricTotalFolds'
	, 'initializeConcurrencyManager': 'initializeConcurrencyManager'
	, 'initializeState': defaultMapFolding['function']['initializeState']
})
defaultMapFoldingSymmetric['logicalPath']['synthetic'] += '.mapFoldingSymmetric'
defaultMapFoldingSymmetric['logicalPath'].update({'assembly': 'kitAST.mapFoldingSymmetric'})
defaultMapFoldingSymmetric['module'].update({
	'algorithm': 'algorithm'
	, 'algorithmNumba': 'algorithmNumba'
	, 'algorithmSource': 'foldsSymmetric'
	, 'asynchronous': 'asynchronous'
	, 'asynchronousAnnex': '_asynchronousAnnex'
})
defaultMapFoldingSymmetric['variable'].update({
	'counting': 'symmetricFolds'
	, 'indices': 'indices'
	, 'maxWorkers': 'maxWorkers'
	, 'stateDataclass': 'StateMapFoldingSymmetric'
})
defaultMapFoldingSymmetric['logicalPath']['default'] = defaultMapFoldingSymmetric['logicalPath']['synthetic']
defaultMapFoldingSymmetric['module']['default'] = defaultMapFoldingSymmetric['module']['algorithm']

defaultMatrixMeanders: Default = deepcopy(default)
"""Access identifier and output defaults for matrix-meander modules.

(AI generated docstring)

This mapping extends the base defaults with shared counting, width tests, pruning
variants, data containers, and generated matrix-meander paths.
"""
defaultMatrixMeanders['function'].update({
	'bigInt': 'countBigInt'
	, 'bigIntTest': 'integersWide吗'
	, 'bigIntTestNumPy': 'integersWideNumPy吗'
	, 'bigIntTestPandas': 'integersWidePandas吗'
	, 'Dyck': 'walkDyckPath'
	, 'flipDyckEndpoint': 'flipDyckEndpoint'
	, 'aggregateArcCodes': 'aggregateArcCodes'
	, 'prune': 'prune'
	, 'pruneArray': 'pruneArray'
	, 'pruneDataFrame': 'pruneDataFrame'
})
defaultMatrixMeanders['logicalPath']['synthetic'] += '.matrixMeanders'
defaultMatrixMeanders['module'].update({
	'algorithm': 'matrixMeanders'
	, 'bigInt': 'matrixMeandersShare'
	, 'chop': 'chop'
	, 'prune': 'prune'
	, 'pruneNumPy': 'pruneNumPy'
	, 'prunePandas': 'prunePandas'
	, 'numpy': 'matrixMeandersNumPy'
	, 'pandas': 'matrixMeandersPandas'
	, 'common': 'matrixMeandersShare'
	, 'share': 'matrixMeandersShare'
})
defaultMatrixMeanders['variable'].update({
	'arrayMeanders': 'arrayMeanders'
	, 'dataframeAnalyzed': 'dataframeAnalyzed'
	, 'intWithExtra_0b1': 'intWithExtra_0b1'
	, 'tqdmBoundary': 'tqdmBoundary'
})
defaultMatrixMeanders['logicalPath']['default'] = defaultMatrixMeanders['logicalPath']['algorithm']
defaultMatrixMeanders['module']['default'] = defaultMatrixMeanders['module']['algorithm']

defaultMatrixAxis: Default = deepcopy(defaultMatrixMeanders)
"""Access identifier and output defaults for axis-meander modules.

(AI generated docstring)

This mapping extends the matrix-meander defaults with the functions, modules, and variables of
the axis-meander counters that `mapFolding.kitAST.matrixMeanders.makeModulesAxis` generates.
"""
defaultMatrixAxis['function'].update({
	'bitsLocator': 'getBitsLocator'
	, 'DyckAlfa': 'walkDyckPathAlfa'
	, 'DyckZulu': 'walkDyckPathZulu'
	, 'endStrand': 'endStrandAtDeadEnd'
	, 'isHalfJoined': 'isHalfJoined吗'
	, 'isHalfJoinedDeadEnd': 'isHalfJoinedDeadEnd吗'
	, 'isHalfJoinedStrip': 'isHalfJoinedStrip吗'
	, 'isHalfJoinedStripGap': 'isHalfJoinedStripGap吗'
	, 'isJoined': 'isJoined吗'
	, 'lookupPartner': 'makeLookupPartner'
	, 'lookupPartnerStrip': 'makeLookupPartnerStrip'
	, 'pairTerminals': 'pairTerminals'
	, 'reflect': 'reflectArcCode'
	, 'reflectDeadEnd': 'reflectArcCodeDeadEnd'
	, 'reflectStrip': 'reflectArcCodeStrip'
	, 'reflectStripGap': 'reflectArcCodeStripGap'
})
defaultMatrixAxis['module'].update({
	'axisPile': 'matrixAxisPile'
	, 'axisPileNumPy': 'matrixAxisPileNumPy'
	, 'axisPileOrbit': 'matrixAxisPileOrbit'
	, 'axisPileDeadEnd': 'matrixAxisPileDeadEnd'
	, 'axisPileDeadEndOrbit': 'matrixAxisPileDeadEndOrbit'
	, 'axisSource': 'matrixAxis'
	, 'axisStrip': 'matrixAxisStrip'
	, 'axisStripOrbit': 'matrixAxisStripOrbit'
	, 'axisStripGap': 'matrixAxisStripGap'
	, 'axisStripGapOrbit': 'matrixAxisStripGapOrbit'
})
defaultMatrixAxis['variable'].update({
	'arcCode': 'arcCode'
	, 'arcCodeAnalysis': 'arcCodeAnalysis'
	, 'bitGap': 'bitGap'
	, 'bitsAlfa': 'bitsAlfa'
	, 'bitsAlfaHasArcs': 'bitsAlfaHasArcs'
	, 'bitStart': 'bitStart'
	, 'bitStartAlfa': 'bitStartAlfa'
	, 'bitStartZulu': 'bitStartZulu'
	, 'bitsZulu': 'bitsZulu'
	, 'bitsZuluHasArcs': 'bitsZuluHasArcs'
	, 'flipAlfa': 'flipAlfa'
	, 'flipZulu': 'flipZulu'
	, 'kindPileDeadEnd': 'pileDeadEnd'
	, 'stateDataclass': 'StateMeanders'
	, 'stateDataclassAxis': 'StateMeandersAxis'
	, 'terminals': 'terminals'
})

defaultOEIS: Default = deepcopy(default)
"""Access identifier and output defaults for the OEIS formula module and its tests and samples.

(AI generated docstring)

The label `byFormula` names the formula module, `samples` the module and variable of the stored
values that the tests read, `testsByFormula` the tests of the formulas, and `testsTriangle` the
tests of the triangle relations. The label `export` names the package that receives the exported
triangle functions, `triangles` their module, and `exportTests` the module of their tests. Each
logical path whose label begins with `source` names a module that the export parses, and
`exportBFile` names the class of the receiving package that reads a b-file.
"""
defaultOEIS['function'].update({
	'formatOEISid': 'formatOEISid'
	, 'getMetadataTriangle': 'getMetadataTriangle'
	, 'getTriangle': 'getTriangle'
	, 'getTriangleCells': 'getTriangleCells'
	, 'getTriangleDiagonal': 'getTriangleDiagonal'
	, 'halfRoundedUp': '_halfRoundedUp'
	, 'makeCoordinatesRow': '_makeCoordinatesRow'
	, 'makeLookupDiagonal': 'makeLookupDiagonal'
	, 'makeMetadataTriangle': '_makeMetadataOEISidTriangle'
	, 'makeTriangle': 'makeTriangle'
	, 'testsByFormula': 'test_byFormula'
	, 'testsTriangle': 'test_relationsTriangle'
})
defaultOEIS['logicalPath'].update({
	'byFormula': 'oeis'
	, 'export': 'oeis_tools'
	, 'samples': 'tests.dataSamples'
	, 'sourceBeDRY': 'oeis._beDRY'
	, 'sourceConftest': 'tests.conftest'
	, 'sourceDataBaskets': 'oeis._dataBaskets'
	, 'sourceDataStructures': 'dataStructures'
	, 'sourceMetadata': 'oeis._metadata'
	, 'sourceOEIS': 'oeis'
	, 'sourceSamplesTriangles': 'tests.dataSamples.triangles'
	, 'sourceTestsDataStructures': 'tests.test_dataStructures'
	, 'sourceTestsOEIS': 'tests.test_oeis'
	, 'sourceTypes': 'theTypes'
	, 'tests': 'tests'
})
defaultOEIS['module'].update({
	'byFormula': 'byFormula'
	, 'exportTests': 'test_triangles'
	, 'triangles': 'triangles'
	, 'samples': 'oeis'
	, 'testsByFormula': 'test_byFormula'
	, 'testsTriangle': 'test_relationsTriangle'
})
defaultOEIS['variable'].update({
	'bFile': 'bFile'
	, 'dictionaryTriangle': 'dictionaryTriangle'
	, 'exportBFile': 'BFile'
	, 'metadata': 'metadata'
	, 'offset': 'offset'
	, 'samples': 'lookupValues'
	, 'valuesKnown': 'valuesKnown'
})

lookupMapFoldingEstimates: Final[dict[tuple[int, ...], int]] = {
	(2, 2, 2, 2, 2, 2, 2, 2): 798148657152000
	, (2, 21): 776374224866624
	, (2, 22): 4037141814510720
	, (3, 15): 824761667826225
	, (3, 3, 3, 3): 85109616000000000000000000000000
	, (8, 8): 791274195985524900  # Two tests, months apart, estimated 300,000 hours to compute.
}
"""Look up selected estimates of `totalFolds` for expensive map shapes."""
