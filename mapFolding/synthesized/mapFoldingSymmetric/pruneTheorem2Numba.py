from __future__ import annotations

from mapFolding.dataBaskets import (
	StateMapFoldingSymmetric, 形ArrayMaximumGaps1D, 形ArrayTotalLeaves1D, 形ArrayTotalLeaves3D, 形MaximumGaps, 形TotalFolds, 形TotalLeaves)
from mapFolding.synthesized.mapFoldingSymmetric.initializeState import transitionOnGroupsOfFolds
from numba import jit

@jit(boundscheck=False, cache=True, error_model='numpy', forceinline=True, inline='always', nopython=True, parallel=False)
def count(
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
	symmetricFolds: 形TotalFolds,
) -> tuple[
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
	形TotalFolds,
]:
	"""Count the groups of foldings by inserting and removing leaves.

	(AI generated docstring)

	You can count the foldings of the map that `connectionGraph` describes. Each leaf goes into each
	gap that every constraining dimension admits. When every leaf is in the folding, `groupsOfFolds`
	increases by 1. Each group contains `totalLeaves` foldings. The generators in `mapFolding.kitAST`
	replace the `StateMapFolding` parameter of this function with its fields, so this description
	names the fields directly.
	"""
	while leaf1ndex > 4:
		if leafBelow[0] == 1:
			leafConnectee = totalLeaves
			次Leaf = 0
			if totalLeaves + 4 < leaf1ndex + leaf1ndex:
				leafConnectee = leafBelow[leaf1ndex - 1]
				while leafConnectee <= totalLeaves + 1 - leaf1ndex:
					leafConnectee = leafBelow[leafConnectee]
				次Leaf = leafAbove[totalLeaves + 1 - leaf1ndex]
				while 次Leaf <= totalLeaves + 1 - leaf1ndex or 次Leaf == leaf1ndex - 1:
					次Leaf = leafAbove[次Leaf]
			if leafConnectee == totalLeaves - 次Leaf:
				if leaf1ndex > totalLeaves:
					symmetricFolds += 1 + totalLeaves % 2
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
		while gap1ndex == gapRangeStart[leaf1ndex - 1]:
			leaf1ndex -= 1
			leafBelow[leafAbove[leaf1ndex]] = leafBelow[leaf1ndex]
			leafAbove[leafBelow[leaf1ndex]] = leafAbove[leaf1ndex]
		gap1ndex -= 1
		leafAbove[leaf1ndex] = gapsWhere[gap1ndex]
		leafBelow[leaf1ndex] = leafBelow[leafAbove[leaf1ndex]]
		leafBelow[leafAbove[leaf1ndex]] = leaf1ndex
		leafAbove[leafBelow[leaf1ndex]] = leaf1ndex
		gapRangeStart[leaf1ndex] = gap1ndex
		leaf1ndex += 1
	else:
		symmetricFolds *= 2
	symmetricFolds = (symmetricFolds + 1) // 2
	return (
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
		symmetricFolds,
	)

def doTheNeedful(state: StateMapFoldingSymmetric) -> StateMapFoldingSymmetric:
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
	state = transitionOnGroupsOfFolds(state)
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
	symmetricFolds: 形TotalFolds = state.symmetricFolds
	(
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
		symmetricFolds,
	) = count(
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
		symmetricFolds,
	)
	state = StateMapFoldingSymmetric(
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
		symmetricFolds=symmetricFolds,
	)
	return state
