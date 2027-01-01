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
	defaultPermutations
		Access identifier and output defaults for the modules that enumerate permutations.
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
		, 'dataclass': f"{settingsPackage.identifierPackage}.dataBaskets"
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
})
defaultMapFolding['variable'].update({
	'counting': 'groupsOfFolds'
	, 'stateDataclass': 'StateMapFolding'
	, 'stateDataclassParallel': 'StateMapFoldingParallel'
})
defaultMapFolding['logicalPath']['default'] = defaultMapFolding['logicalPath']['algorithm']
defaultMapFolding['module']['default'] = defaultMapFolding['module']['algorithm']

defaultMapFoldingNxN: Default = deepcopy(defaultMapFolding)
"""Access identifier and output defaults for the modules that count the foldings of n × n maps.

(AI generated docstring)

This mapping extends the map-folding defaults with the functions that `mapFolding.algorithms.pNxN`
adds to the search, the state of that search, and the identifiers of the synthesized modules.
"""
defaultMapFoldingNxN['function'].update({
	'activeLeafGreaterThan0': 'activeLeafGreaterThan0'
	, 'activeLeafGreaterThanTotalLeaves': 'activeLeafGreaterThanTotalLeaves'
	, 'activeLeafIsTheFirstLeaf': 'activeLeafIsTheFirstLeaf'
	, 'activeLeafIsUnconstrained': 'activeLeafIsUnconstrainedInAllDimensions'
	, 'coreIsFolded': 'coreIsFolded吗'
	, 'countExtensions': 'countExtensions'
	, 'gapAvailable': 'gapAvailable'
	, 'weighOrbit': 'weighOrbit'
})
defaultMapFoldingNxN['module'].update({
	'algorithm': 'pNxN'
	, 'algorithmSource': 'pNxN'
	, 'countParallelNumba': 'pNxNNumba'
})
defaultMapFoldingNxN['variable'].update({
	'multiplicity': 'multiplicity'
	, 'stateDataclass': 'StateMapFoldingNxN'
	, 'stateDataclassParallel': 'StateMapFoldingNxN'
})
defaultMapFoldingNxN['logicalPath']['default'] = defaultMapFoldingNxN['logicalPath']['synthetic']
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
	, 'findNeighbors': 'findNeighbors'
	, 'getSymmetricTotalFolds': 'getSymmetricTotalFolds'
	, 'initializeConcurrencyManager': 'initializeConcurrencyManager'
	, 'initializeState': defaultMapFolding['function']['initializeState']
	, 'neighborsAreSymmetric': 'neighborsAreSymmetric吗'
})
defaultMapFoldingSymmetric['logicalPath']['synthetic'] += '.mapFoldingSymmetric'
defaultMapFoldingSymmetric['logicalPath'].update({'assembly': 'kitAST.mapFoldingSymmetric'})
defaultMapFoldingSymmetric['module'].update({
	'algorithm': 'algorithm'
	, 'algorithmNumba': 'algorithmNumba'
	, 'algorithmSource': 'foldsSymmetric'
	, 'asynchronous': 'asynchronous'
	, 'asynchronousAnnex': '_asynchronousAnnex'
	, 'prune': 'prune'
	, 'pruneTheorem2': 'pruneTheorem2'
	, 'pruneTheorem2Numba': 'pruneTheorem2Numba'
})
defaultMapFoldingSymmetric['variable'].update({
	'counting': 'symmetricFolds'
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
	'bitLength': 'getBitLength'
	, 'bitsLocator': 'getBitsLocator'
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
	, 'axisStripOrbitNumba': 'matrixAxisStripOrbitNumba'
	, 'axisStripOrbitNumbaAnnex': 'matrixAxisNumba'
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
tests of the triangle relations.
"""
defaultOEIS['function'].update({
	'testsByFormula': 'test_byFormula'
	, 'testsTriangle': 'test_relationsTriangle'
})
defaultOEIS['logicalPath'].update({
	'byFormula': 'oeis'
	, 'samples': 'tests.dataSamples'
	, 'tests': 'tests'
})
defaultOEIS['module'].update({
	'byFormula': 'byFormula'
	, 'samples': 'oeis'
	, 'testsByFormula': 'test_byFormula'
	, 'testsTriangle': 'test_relationsTriangle'
})
defaultOEIS['variable'].update({
	'samples': 'lookupValues'
})

defaultPermutations: Default = deepcopy(default)
"""Access identifier and output defaults for the modules that enumerate permutations.

(AI generated docstring)

This mapping extends the base defaults with the functions, types, and variables of
`mapFolding.algorithms.permutationsMeanders` and the identifiers of the modules derived from it.
"""
defaultPermutations['function'].update({
	'canonical': 'foldingsCanonical吗'
	, 'crossings': 'enumerateCrossings'
	, 'foldings': 'enumerateFoldings'
})
defaultPermutations['logicalPath']['synthetic'] += '.permutations'
defaultPermutations['module'].update({
	'algorithm': 'permutationsMeanders'
	, 'semi': 'permutationsSemi'
	, 'stamps': 'permutationsStamps'
	, 'types': 'theTypes'
})
defaultPermutations['variable'].update({
	'crossingToDo': 'CrossingToDo'
	, 'equivalenceClasses': 'equivalenceClasses'
	, 'interval': 'Interval'
	, 'milepost': 'Milepost'
	, 'symmetric': 'symmetric'
	, 'wind': 'wind'
	, 'windStop': 'windStop'
	, 'windStopProximal': 'windStopProximal'
})
defaultPermutations['logicalPath']['default'] = defaultPermutations['logicalPath']['algorithm']
defaultPermutations['module']['default'] = defaultPermutations['module']['algorithm']

lookupMapFoldingEstimates: Final[dict[tuple[int, ...], int]] = {
	(2,) * 10: 17606645494439359639697
	, (2, 21): 776374224866624
	, (2, 22): 4037141814510720
	, (3, 15): 824761667826225
	, (3, 3, 3, 3): 85109616000000000000000000000000
	, (10, 10): 461193130238104983199601
}
"""Look up selected estimates of `totalFolds` for expensive map shapes."""
