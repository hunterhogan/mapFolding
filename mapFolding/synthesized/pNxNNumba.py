from __future__ import annotations

from concurrent.futures import Future as ConcurrentFuture, ProcessPoolExecutor
from copy import deepcopy
from mapFolding.dataBaskets import (
	StateMapFoldingNxN, 形ArrayMaximumGaps1D, 形ArrayTotalLeaves1D, 形ArrayTotalLeaves2D, 形ArrayTotalLeaves3D, 形MaximumGaps, 形TotalFolds,
	形TotalLeaves)
from multiprocessing import set_start_method as multiprocessing_set_start_method
from numba import jit

if __name__ == '__main__':
	multiprocessing_set_start_method('spawn')

@jit(boundscheck=False, cache=True, error_model='numpy', forceinline=True, inline='always', nopython=True, parallel=False)
def count(
	groupsOfFolds: 形TotalFolds,
	gap1ndex: 形MaximumGaps,
	gap1ndexCeiling: 形MaximumGaps,
	次Dimension: 形TotalLeaves,
	次Leaf: 形TotalLeaves,
	次MiniGap: 形MaximumGaps,
	leaf1ndex: 形TotalLeaves,
	leafConnectee: 形TotalLeaves,
	dimensionsUnconstrained: 形TotalLeaves,
	countDimensionsGapped: 形ArrayTotalLeaves1D,
	gapRangeStart: 形ArrayMaximumGaps1D,
	gapsWhere: 形ArrayTotalLeaves1D,
	leafAbove: 形ArrayTotalLeaves1D,
	leafBelow: 形ArrayTotalLeaves1D,
	connectionGraph: 形ArrayTotalLeaves3D,
	totalDimensions: 形TotalLeaves,
	totalLeaves: 形TotalLeaves,
	taskDivisions: 形TotalLeaves,
	task次: 形TotalLeaves,
	multiplicity: 形TotalFolds,
	coreLeaves: 形TotalLeaves,
	coreSymmetries: 形ArrayTotalLeaves2D,
) -> tuple[
	形TotalFolds,
	形MaximumGaps,
	形MaximumGaps,
	形TotalLeaves,
	形TotalLeaves,
	形MaximumGaps,
	形TotalLeaves,
	形TotalLeaves,
	形TotalLeaves,
	形ArrayTotalLeaves1D,
	形ArrayMaximumGaps1D,
	形ArrayTotalLeaves1D,
	形ArrayTotalLeaves1D,
	形ArrayTotalLeaves1D,
	形ArrayTotalLeaves3D,
	形TotalLeaves,
	形TotalLeaves,
	形TotalLeaves,
	形TotalLeaves,
	形TotalFolds,
	形TotalLeaves,
	形ArrayTotalLeaves2D,
]:
	"""Count the groups of foldings by inserting and removing leaves.

	(AI generated docstring)

	You can count the foldings of the map that `connectionGraph` describes. Each leaf goes into each
	gap that every constraining dimension admits. When every leaf is in the folding, `groupsOfFolds`
	increases by 1. Each group contains `totalLeaves` foldings. The generators in `mapFolding.kitAST`
	replace the `StateMapFolding` parameter of this function with its fields, so this description
	names the fields directly.
	"""
	while leaf1ndex > 0:
		if leaf1ndex <= 1 or leafBelow[0] == 1:
			if leaf1ndex > coreLeaves:
				symmetriesFixed: int = 0
				次Symmetry: int = 0
				leaf: int = 0
				leafImage: int = 1
				while leaf < leafImage and 次Symmetry < 2 * len(coreSymmetries):
					leafPreimage: int = 1
					while coreSymmetries[次Symmetry // 2, leafPreimage] != 1:
						leafPreimage += 1
					leaf = 1
					leafImage = 1
					while leaf == leafImage:
						leaf = leafBelow[leaf]
						if 次Symmetry % 2:
							leafPreimage = leafAbove[leafPreimage] or leafAbove[0]
						else:
							leafPreimage = leafBelow[leafPreimage] or leafBelow[0]
						leafImage = coreSymmetries[次Symmetry // 2, leafPreimage]
					symmetriesFixed += leaf == 0
					次Symmetry += 1
				multiplicity = 0
				if leaf < leafImage:
					multiplicity = 次Symmetry // symmetriesFixed
				if multiplicity:
					while leaf1ndex > coreLeaves:
						if leafBelow[0] == 1:
							if leaf1ndex > totalLeaves:
								groupsOfFolds += multiplicity
							else:
								dimensionsUnconstrained = totalDimensions
								gap1ndexCeiling = gapRangeStart[leaf1ndex - 1]
								次Dimension = 0
								while 次Dimension < totalDimensions:
									leafConnectee = connectionGraph[次Dimension, leaf1ndex, leaf1ndex]
									if leafConnectee == leaf1ndex:
										dimensionsUnconstrained -= 1
									else:
										while leafConnectee != leaf1ndex:
											if leaf1ndex != taskDivisions or leafConnectee % taskDivisions == task次:
												gapsWhere[gap1ndexCeiling] = leafConnectee
												if countDimensionsGapped[leafConnectee] == 0:
													gap1ndexCeiling += 1
												countDimensionsGapped[leafConnectee] += 1
											leafConnectee = connectionGraph[次Dimension, leaf1ndex, leafBelow[leafConnectee]]
									次Dimension += 1
								次MiniGap = gap1ndex
								while 次MiniGap < gap1ndexCeiling:
									gapsWhere[gap1ndex] = gapsWhere[次MiniGap]
									if countDimensionsGapped[gapsWhere[次MiniGap]] == dimensionsUnconstrained:
										gap1ndex += 1
									countDimensionsGapped[gapsWhere[次MiniGap]] = 0
									次MiniGap += 1
						while leaf1ndex > 0 and gap1ndex == gapRangeStart[leaf1ndex - 1]:
							leaf1ndex -= 1
							leafBelow[leafAbove[leaf1ndex]] = leafBelow[leaf1ndex]
							leafAbove[leafBelow[leaf1ndex]] = leafAbove[leaf1ndex]
						if leaf1ndex > coreLeaves:
							gap1ndex -= 1
							leafAbove[leaf1ndex] = gapsWhere[gap1ndex]
							leafBelow[leaf1ndex] = leafBelow[leafAbove[leaf1ndex]]
							leafBelow[leafAbove[leaf1ndex]] = leaf1ndex
							leafAbove[leafBelow[leaf1ndex]] = leaf1ndex
							gapRangeStart[leaf1ndex] = gap1ndex
							leaf1ndex += 1
			else:
				dimensionsUnconstrained = totalDimensions
				gap1ndexCeiling = gapRangeStart[leaf1ndex - 1]
				次Dimension = 0
				while 次Dimension < totalDimensions:
					leafConnectee = connectionGraph[次Dimension, leaf1ndex, leaf1ndex]
					if leafConnectee == leaf1ndex:
						dimensionsUnconstrained -= 1
					else:
						while leafConnectee != leaf1ndex:
							if leaf1ndex != taskDivisions or leafConnectee % taskDivisions == task次:
								gapsWhere[gap1ndexCeiling] = leafConnectee
								if countDimensionsGapped[leafConnectee] == 0:
									gap1ndexCeiling += 1
								countDimensionsGapped[leafConnectee] += 1
							leafConnectee = connectionGraph[次Dimension, leaf1ndex, leafBelow[leafConnectee]]
					次Dimension += 1
				if not dimensionsUnconstrained:
					次Leaf = 0
					while 次Leaf < leaf1ndex:
						gapsWhere[gap1ndexCeiling] = 次Leaf
						gap1ndexCeiling += 1
						次Leaf += 1
				次MiniGap = gap1ndex
				while 次MiniGap < gap1ndexCeiling:
					gapsWhere[gap1ndex] = gapsWhere[次MiniGap]
					if countDimensionsGapped[gapsWhere[次MiniGap]] == dimensionsUnconstrained:
						gap1ndex += 1
					countDimensionsGapped[gapsWhere[次MiniGap]] = 0
					次MiniGap += 1
		while leaf1ndex > 0 and gap1ndex == gapRangeStart[leaf1ndex - 1]:
			leaf1ndex -= 1
			leafBelow[leafAbove[leaf1ndex]] = leafBelow[leaf1ndex]
			leafAbove[leafBelow[leaf1ndex]] = leafAbove[leaf1ndex]
		if leaf1ndex > 0:
			gap1ndex -= 1
			leafAbove[leaf1ndex] = gapsWhere[gap1ndex]
			leafBelow[leaf1ndex] = leafBelow[leafAbove[leaf1ndex]]
			leafBelow[leafAbove[leaf1ndex]] = leaf1ndex
			leafAbove[leafBelow[leaf1ndex]] = leaf1ndex
			gapRangeStart[leaf1ndex] = gap1ndex
			leaf1ndex += 1
	return (
		groupsOfFolds,
		gap1ndex,
		gap1ndexCeiling,
		次Dimension,
		次Leaf,
		次MiniGap,
		leaf1ndex,
		leafConnectee,
		dimensionsUnconstrained,
		countDimensionsGapped,
		gapRangeStart,
		gapsWhere,
		leafAbove,
		leafBelow,
		connectionGraph,
		totalDimensions,
		totalLeaves,
		taskDivisions,
		task次,
		multiplicity,
		coreLeaves,
		coreSymmetries,
	)

def unRepackStateMapFoldingNxN(state: StateMapFoldingNxN) -> StateMapFoldingNxN:
	"""Count the groups of foldings of the map in `state`.

	(AI generated docstring)

	Parameters
	----------
	state : StateMapFolding
		An initialized insertion search.

	Returns
	-------
	state : StateMapFolding
		The same insertion search with `groupsOfFolds` complete.
	"""
	mapShape: tuple[形TotalLeaves, ...] = state.mapShape
	groupsOfFolds: 形TotalFolds = state.groupsOfFolds
	gap1ndex: 形MaximumGaps = state.gap1ndex
	gap1ndexCeiling: 形MaximumGaps = state.gap1ndexCeiling
	次Dimension: 形TotalLeaves = state.次Dimension
	次Leaf: 形TotalLeaves = state.次Leaf
	次MiniGap: 形MaximumGaps = state.次MiniGap
	leaf1ndex: 形TotalLeaves = state.leaf1ndex
	leafConnectee: 形TotalLeaves = state.leafConnectee
	dimensionsUnconstrained: 形TotalLeaves = state.dimensionsUnconstrained
	countDimensionsGapped: 形ArrayTotalLeaves1D = state.countDimensionsGapped
	gapRangeStart: 形ArrayMaximumGaps1D = state.gapRangeStart
	gapsWhere: 形ArrayTotalLeaves1D = state.gapsWhere
	leafAbove: 形ArrayTotalLeaves1D = state.leafAbove
	leafBelow: 形ArrayTotalLeaves1D = state.leafBelow
	connectionGraph: 形ArrayTotalLeaves3D = state.connectionGraph
	totalDimensions: 形TotalLeaves = state.totalDimensions
	totalLeaves: 形TotalLeaves = state.totalLeaves
	taskDivisions: 形TotalLeaves = state.taskDivisions
	task次: 形TotalLeaves = state.task次
	multiplicity: 形TotalFolds = state.multiplicity
	coreLeaves: 形TotalLeaves = state.coreLeaves
	coreSymmetries: 形ArrayTotalLeaves2D = state.coreSymmetries
	(
		groupsOfFolds,
		gap1ndex,
		gap1ndexCeiling,
		次Dimension,
		次Leaf,
		次MiniGap,
		leaf1ndex,
		leafConnectee,
		dimensionsUnconstrained,
		countDimensionsGapped,
		gapRangeStart,
		gapsWhere,
		leafAbove,
		leafBelow,
		connectionGraph,
		totalDimensions,
		totalLeaves,
		taskDivisions,
		task次,
		multiplicity,
		coreLeaves,
		coreSymmetries,
	) = count(
		groupsOfFolds,
		gap1ndex,
		gap1ndexCeiling,
		次Dimension,
		次Leaf,
		次MiniGap,
		leaf1ndex,
		leafConnectee,
		dimensionsUnconstrained,
		countDimensionsGapped,
		gapRangeStart,
		gapsWhere,
		leafAbove,
		leafBelow,
		connectionGraph,
		totalDimensions,
		totalLeaves,
		taskDivisions,
		task次,
		multiplicity,
		coreLeaves,
		coreSymmetries,
	)
	state = StateMapFoldingNxN(
		mapShape=mapShape,
		groupsOfFolds=groupsOfFolds,
		gap1ndex=gap1ndex,
		gap1ndexCeiling=gap1ndexCeiling,
		次Dimension=次Dimension,
		次Leaf=次Leaf,
		次MiniGap=次MiniGap,
		leaf1ndex=leaf1ndex,
		leafConnectee=leafConnectee,
		dimensionsUnconstrained=dimensionsUnconstrained,
		countDimensionsGapped=countDimensionsGapped,
		gapRangeStart=gapRangeStart,
		gapsWhere=gapsWhere,
		leafAbove=leafAbove,
		leafBelow=leafBelow,
		taskDivisions=taskDivisions,
		task次=task次,
		multiplicity=multiplicity,
	)
	return state

def doTheNeedful(state: StateMapFoldingNxN, concurrencyLimit: int) -> tuple[int, list[StateMapFoldingNxN]]:
	"""Count the foldings of the map in `state` in concurrent processes.

	(AI generated docstring)

	Each of the `state.taskDivisions` tasks counts part of the groups of foldings in its own process.

	Parameters
	----------
	state : StateMapFoldingNxN
		An initialized insertion search.
	concurrencyLimit : int
		Maximum number of worker processes.

	Returns
	-------
	totalFolds : int
		Number of foldings of the map.
	boxOfStatesParallel : list[StateMapFoldingNxN]
		Completed insertion search of each task.
	"""
	stateParallel = deepcopy(state)
	boxOfStatesParallel: list[StateMapFoldingNxN] = [stateParallel] * stateParallel.taskDivisions
	groupsOfTotalFolds: int = 0
	dictionaryConcurrency: dict[int, ConcurrentFuture[StateMapFoldingNxN]] = {}
	with ProcessPoolExecutor(concurrencyLimit) as concurrencyManager:
		for indexSherpa in range(stateParallel.taskDivisions):
			state = deepcopy(stateParallel)
			state.task次 = indexSherpa
			dictionaryConcurrency[indexSherpa] = concurrencyManager.submit(unRepackStateMapFoldingNxN, state)
		for indexSherpa in range(stateParallel.taskDivisions):
			boxOfStatesParallel[indexSherpa] = dictionaryConcurrency[indexSherpa].result()
			groupsOfTotalFolds += boxOfStatesParallel[indexSherpa].groupsOfFolds
	totalFolds: int = groupsOfTotalFolds * stateParallel.totalLeaves
	return (totalFolds, boxOfStatesParallel)
