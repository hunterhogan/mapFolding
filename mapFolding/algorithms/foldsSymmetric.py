"""Count the number of symmetric folds in the group of folds defined by `leafBelow`.

Notes
-----
- About constructing `leafComparison`:
	- The first iteration of the loop is hardcoded to save processing time.
	- I _feel_ there must be a more efficient way to do this.
- Some implementation details are based on Numba compatibility. Incompatible:
	- `numpy.take(..., out=...)`
	- `numpy.all(..., axis=...)`
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.dataBaskets import StateMapFoldingSymmetric

def filterAsymmetricFolds(state: StateMapFoldingSymmetric) -> StateMapFoldingSymmetric:
	"""Add the symmetric foldings in the group of `state.leafBelow` to `state.symmetricFolds`.

	(AI generated docstring)

	`state.leafComparison` receives, for each position in the stack, the difference modulo
	`state.totalLeaves` between successive leaves. Each array of index pairs in `state.indices`
	describes one candidate symmetry, and a folding of the group has that symmetry when every pair of
	`state.leafComparison` entries is equal.

	Parameters
	----------
	state : StateMapFoldingSymmetric
		Insertion search with a complete folding in `state.leafBelow`.

	Returns
	-------
	state : StateMapFoldingSymmetric
		The same state with `state.symmetricFolds` increased by the number of candidate symmetries
		that hold.
	"""
	state.次Leaf = state.totalLeaves
	while state.次Leaf and state.leafBelow[state.totalLeaves - state.leafBelow[state.次Leaf]] == state.totalLeaves - state.次Leaf:
		state.次Leaf -= 1
	if state.次Leaf == 0:
		state.symmetricFolds += 1 + state.totalLeaves % 2

	return state

def findNeighbors(state: StateMapFoldingSymmetric) -> StateMapFoldingSymmetric:
	"""Find the neighbor of the newest leaf and the neighbor of its complement.

	(AI generated docstring)

	You can prepare `neighborsAreSymmetric吗` to test an incomplete folding. The complement of a leaf
	is `state.totalLeaves` minus the leaf, so leaf 0, the sentinel, is the complement of the last
	leaf. A folding is symmetric when the replacement of each leaf by its complement reverses the
	circular order of the leaves. The leaves between the complement of the newest leaf and the newest
	leaf are present in every folding that the search can reach from `state`, so their circular order
	is final. `state.leafConnectee` receives the first of those leaves below the newest leaf, and
	`state.次Leaf` receives the first of those leaves above the complement. When fewer than two of
	those leaves exist, the two fields receive a pair that is symmetric.

	Parameters
	----------
	state : StateMapFoldingSymmetric
		Insertion search in which leaf `state.leaf1ndex - 1` is the newest leaf.

	Returns
	-------
	state : StateMapFoldingSymmetric
		The same state with the two neighbors in `state.leafConnectee` and `state.次Leaf`.
	"""
	state.leafConnectee = state.totalLeaves
	state.次Leaf = 0
	if state.totalLeaves + 4 < state.leaf1ndex + state.leaf1ndex:
		state.leafConnectee = state.leafBelow[state.leaf1ndex - 1]
		while state.leafConnectee + state.leaf1ndex <= state.totalLeaves + 1:
			state.leafConnectee = state.leafBelow[state.leafConnectee]
		state.次Leaf = state.leafAbove[state.totalLeaves + 1 - state.leaf1ndex]
		while state.次Leaf + state.leaf1ndex <= state.totalLeaves + 1 or state.次Leaf + 1 == state.leaf1ndex:
			state.次Leaf = state.leafAbove[state.次Leaf]
	return state

def neighborsAreSymmetric吗(state: StateMapFoldingSymmetric) -> bool:
	"""Test whether the newest leaf and its complement keep the folding symmetric.

	(AI generated docstring)

	You can discard an incomplete folding as soon as it becomes asymmetric. If the folding was
	symmetric before the insertion of the newest leaf, it is still symmetric only if the neighbors
	from `findNeighbors` are complements of each other. When every leaf is in the folding and every
	insertion passed this test, the folding is symmetric.

	Parameters
	----------
	state : StateMapFoldingSymmetric
		Insertion search after `findNeighbors`.

	Returns
	-------
	neighborsAreSymmetric : bool
		`True` when the two neighbors are complements of each other.
	"""
	return state.leafConnectee + state.次Leaf == state.totalLeaves
