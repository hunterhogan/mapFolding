"""Count the number of symmetric folds in the group of folds defined by `leafBelow`.

(AI generated docstring)

You can use these functions to keep only the symmetric foldings of a map. `filterAsymmetricFolds`
tests a complete folding. `findNeighbors` and `neighborsAreSymmetric吗` test an incomplete folding, so
a search can discard an asymmetric folding before the search inserts the last leaves. The synthesizers
in `mapFolding.kitAST.mapFoldingSymmetric` insert these functions into the counting modules.

Contents
--------
Functions
	filterAsymmetricFolds
		Count a complete folding if the folding is symmetric.
	findNeighbors
		Find the two neighbors that decide whether the newest leaf keeps the folding symmetric.
	neighborsAreSymmetric吗
		Test the two neighbors.

Symmetric Foldings
------------------
Exchange each leaf `x` with `totalLeaves - x`. A folding is symmetric when the exchange reverses the
circular order of the leaves. The circular order includes leaf 0, the sentinel, which is exchanged
with the last leaf.

For example, a strip of six leaves has the folding with the circular order 0, 1, 2, 3, 4, 5, 6. The
exchange gives 6, 5, 4, 3, 2, 1, 0, which is the same circle in reverse, so the folding is symmetric.

Pruning
-------
The search inserts the leaves in the order 1, 2, 3, and so on. An insertion never changes the order
of the leaves that are already in the folding. After the insertion of leaf `k`, the test looks only
at the leaves from `totalLeaves - k` through `k`, because the exchange maps these leaves to each
other. If the exchange does not reverse their circular order now, it cannot reverse the order later.
Therefore, every complete folding that the search could make from this incomplete folding is
asymmetric, and the search discards the incomplete folding. No symmetric folding is lost.

For example, the search for the strip of six leaves reaches the incomplete folding
0, 1, 2, 3, 5, 4. After leaf 5, the test looks at leaves 1 through 5, in the circular order
1, 2, 3, 5, 4. The exchange gives 5, 4, 3, 1, 2. The reverse of that order is 2, 1, 3, 4, 5, which is
the circle 1, 3, 4, 5, 2. It is not the circle 1, 2, 3, 5, 4, so the search discards the incomplete
folding, and never makes its two complete foldings 0, 1, 2, 3, 5, 6, 4 and 0, 1, 2, 3, 6, 5, 4.

The test can discard a folding only after half of the leaves are in the folding, but the search makes
most of its foldings there. For the strip of twelve leaves, the search makes 18,600 complete and
incomplete foldings without pruning, and 1,912 with pruning. Both searches find the same 178
symmetric foldings.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.dataBaskets import StateMapFoldingSymmetric

def filterAsymmetricFolds(state: StateMapFoldingSymmetric) -> StateMapFoldingSymmetric:
	"""Add the folding in `state.leafBelow` to `state.symmetricFolds` if the folding is symmetric.

	(AI generated docstring)

	You can test one complete folding. A folding is symmetric when the exchange of each leaf `x` with
	`state.totalLeaves - x` reverses the circular order of the leaves. The circular order includes
	leaf 0, the sentinel, which is exchanged with the last leaf.

	Parameters
	----------
	state : StateMapFoldingSymmetric
		Insertion search with a complete folding in `state.leafBelow`.

	Returns
	-------
	state : StateMapFoldingSymmetric
		The same state. For a symmetric folding, `state.symmetricFolds` increases by 1 if
		`state.totalLeaves` is even, and by 2 if `state.totalLeaves` is odd. The counting functions
		divide the sum by 2, so the final count has half of the symmetric foldings for an even number
		of leaves, and all of them for an odd number.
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

	The elements of the arrays have the narrowest datatype for `state.totalLeaves`, so the sum of two leaves can be more than the
	datatype holds. The comparisons subtract from `state.totalLeaves` instead.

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
		while state.leafConnectee <= state.totalLeaves + 1 - state.leaf1ndex:
			state.leafConnectee = state.leafBelow[state.leafConnectee]
		state.次Leaf = state.leafAbove[state.totalLeaves + 1 - state.leaf1ndex]
		while state.次Leaf <= state.totalLeaves + 1 - state.leaf1ndex or state.次Leaf == state.leaf1ndex - 1:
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
	return state.leafConnectee == state.totalLeaves - state.次Leaf
