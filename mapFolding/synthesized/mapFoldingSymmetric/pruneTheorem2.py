from __future__ import annotations

from mapFolding.synthesized.mapFoldingSymmetric.initializeState import transitionOnGroupsOfFolds
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.dataBaskets import StateMapFoldingSymmetric

def count(state: StateMapFoldingSymmetric) -> StateMapFoldingSymmetric:
	"""Count the groups of foldings by inserting and removing leaves.

	(AI generated docstring)

	You can count the foldings of the map that `connectionGraph` describes. Each leaf goes into each
	gap that every constraining dimension admits. When every leaf is in the folding,
	`groupsOfFolds` increases by 1. Each group contains `totalLeaves` foldings. The generators in
	`mapFolding.kitAST` replace the `StateMapFolding` parameter of this function with its fields, so
	this description names the fields directly.
	"""
	while state.leaf1ndex > 4:
		if state.leafBelow[0] == 1:
			state.leafConnectee = state.totalLeaves
			state.次Leaf = 0
			if state.totalLeaves + 4 < state.leaf1ndex + state.leaf1ndex:
				state.leafConnectee = state.leafBelow[state.leaf1ndex - 1]
				while state.leafConnectee + state.leaf1ndex <= state.totalLeaves + 1:
					state.leafConnectee = state.leafBelow[state.leafConnectee]
				state.次Leaf = state.leafAbove[state.totalLeaves + 1 - state.leaf1ndex]
				while state.次Leaf + state.leaf1ndex <= state.totalLeaves + 1 or state.次Leaf + 1 == state.leaf1ndex:
					state.次Leaf = state.leafAbove[state.次Leaf]
			if state.leafConnectee + state.次Leaf == state.totalLeaves:
				if state.leaf1ndex > state.totalLeaves:
					state.symmetricFolds += 1 + state.totalLeaves % 2
				else:
					state.dimensionsUnconstrained = state.totalDimensions
					state.gap1ndexCeiling = state.gapRangeStart[state.leaf1ndex - 1]
					state.次Dimension = 0
					while state.次Dimension < state.totalDimensions:
						state.leafConnectee = state.connectionGraph[state.次Dimension, state.leaf1ndex, state.leaf1ndex]
						if state.leafConnectee == state.leaf1ndex:
							state.dimensionsUnconstrained -= 1
						else:
							while state.leafConnectee != state.leaf1ndex:
								state.gapsWhere[state.gap1ndexCeiling] = state.leafConnectee
								if state.countDimensionsGapped[state.leafConnectee] == 0:
									state.gap1ndexCeiling += 1
								state.countDimensionsGapped[state.leafConnectee] += 1
								state.leafConnectee = state.connectionGraph[
									state.次Dimension, state.leaf1ndex, state.leafBelow[state.leafConnectee]
								]
						state.次Dimension += 1
					if not state.dimensionsUnconstrained:
						state.次Leaf = 0
						while state.次Leaf < state.leaf1ndex:
							state.gapsWhere[state.gap1ndexCeiling] = state.次Leaf
							state.gap1ndexCeiling += 1
							state.次Leaf += 1
					state.次MiniGap = state.gap1ndex
					while state.次MiniGap < state.gap1ndexCeiling:
						state.gapsWhere[state.gap1ndex] = state.gapsWhere[state.次MiniGap]
						if state.countDimensionsGapped[state.gapsWhere[state.次MiniGap]] == state.dimensionsUnconstrained:
							state.gap1ndex += 1
						state.countDimensionsGapped[state.gapsWhere[state.次MiniGap]] = 0
						state.次MiniGap += 1
		while state.gap1ndex == state.gapRangeStart[state.leaf1ndex - 1]:
			state.leaf1ndex -= 1
			state.leafBelow[state.leafAbove[state.leaf1ndex]] = state.leafBelow[state.leaf1ndex]
			state.leafAbove[state.leafBelow[state.leaf1ndex]] = state.leafAbove[state.leaf1ndex]
		state.gap1ndex -= 1
		state.leafAbove[state.leaf1ndex] = state.gapsWhere[state.gap1ndex]
		state.leafBelow[state.leaf1ndex] = state.leafBelow[state.leafAbove[state.leaf1ndex]]
		state.leafBelow[state.leafAbove[state.leaf1ndex]] = state.leaf1ndex
		state.leafAbove[state.leafBelow[state.leaf1ndex]] = state.leaf1ndex
		state.gapRangeStart[state.leaf1ndex] = state.gap1ndex
		state.leaf1ndex += 1
	else:
		state.symmetricFolds *= 2
	state.symmetricFolds = (state.symmetricFolds + 1) // 2
	return state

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
	state = count(state)
	return state
