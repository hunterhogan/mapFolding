# https://codegolf.stackexchange.com/questions/276709/count-the-possible-folds-of-an-n%c2%b2-grid
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.dataBaskets import StateMapFoldingNxN

def coreIsFolded吗(state: StateMapFoldingNxN) -> bool:
	return state.leaf1ndex > state.coreLeaves

def weighOrbit(state: StateMapFoldingNxN) -> StateMapFoldingNxN:
	symmetriesFixed: int = 0
	次Symmetry: int = 0
	leaf: int = 0
	leafImage: int = 1
	while leaf < leafImage and 次Symmetry < 2 * len(state.coreSymmetries):
		leafPreimage: int = 1
		while state.coreSymmetries[次Symmetry // 2, leafPreimage] != 1:
			leafPreimage += 1
		leaf = 1
		leafImage = 1
		while leaf == leafImage:
			leaf = state.leafBelow[leaf]
			if 次Symmetry % 2:
				leafPreimage = state.leafAbove[leafPreimage] or state.leafAbove[0]
			else:
				leafPreimage = state.leafBelow[leafPreimage] or state.leafBelow[0]
			leafImage = state.coreSymmetries[次Symmetry // 2, leafPreimage]
		symmetriesFixed += leaf == 0
		次Symmetry += 1
	state.multiplicity = 0
	if leaf < leafImage:
		state.multiplicity = 次Symmetry // symmetriesFixed
	return state
