"""Compute the width of each datatype from the largest value that it must hold.

(AI generated docstring)

You can use this module to find the narrowest datatype for a map or for a meander transfer. The width is mathematics, not a
setting: a narrower datatype gives wrong counts without an error.

The name of the datatype finds the computation. Every module, also a module that a generator in
`mapFolding.kitAST` made from another module, keeps names such as `形TotalLeaves` in its annotations.
`lookupCeiling` maps each name to the function that computes the largest value.

If you add an algorithm with a new datatype name, add the name to `lookupCeiling`. The largest value
must also cover the results of additions between elements of the array.

Contents
--------
lookupCeiling
	Datatype names mapped to the functions that compute the largest value.
工ceilingArcCode
	Compute an upper bound of the arch codes in the next transfer.
工ceilingArrayArcCode
	Compute an upper bound for an array that has both arch codes and counts.
工ceilingMaximumGaps
	Compute an upper bound of the offsets in a count of the map.
工ceilingMeanders
	Compute an upper bound of the counts in the next transfer.
工ceilingTotalLeaves
	Compute the largest leaf value.
工datatype
	Select the narrowest unsigned datatype.
"""
from __future__ import annotations

from hunterMakesPy import inclusive, oneIndexed
from numpy import min_scalar_type
from typing import TYPE_CHECKING
import numpy

if TYPE_CHECKING:
	from collections.abc import Callable
	from mapFolding.dataBaskets import StateMapFolding, StateMeanders
	from mapFolding.theTypes import 形ArrayInteger, 形ArraySelector1D, 形ArrayTotalLeaves3D
	from numpy import dtype, unsignedinteger
	from typing import Any

def 工ceilingArcCode(state: StateMeanders) -> int:
	"""Compute an upper bound of every `形ArcCode` value in the next transfer, including the intermediate values.

	(AI generated docstring)

	An arch code of `w` bits has a `bitsZulu` that is less than `2^(w - 1)`. The widest intermediate value of the NumPy, pandas,
	and Polars formulas is `bitsZulu << 5`, in "drag an end down", before the last shift to the right. Its lower bits do not
	carry, so it is less than `2^(w + 4)`.
	"""
	return (1 << (state.bitWidthArcCode + 4)) - 1

def 工ceilingArrayArcCode(state: StateMeanders) -> int:
	"""Compute an upper bound for an array that has a column of `形ArcCode` values and a column of `形Meanders` values."""
	return max(工ceilingArcCode(state), 工ceilingMeanders(state))

def 工ceilingMaximumGaps(state: StateMapFolding) -> int:
	"""Compute an upper bound of every `形MaximumGaps` value in a count of the map in `state`.

	(AI generated docstring)

	The bound holds for `gap1ndex`, `gap1ndexCeiling`, `次MiniGap`, and `gapRangeStart`, so a datatype that holds the bound can
	store them.

	Mathematics
	-----------
	The search inserts leaf `l` between the leaves 0 through `l - 1`. In one dimension, `connectionGraph` connects the leaves 0
	through `l` in pairs, except the leaves that it connects to themselves. The connections do not cross, so a connected pair
	separates the positions into two regions. The gaps of leaf `l` are in one region, which has the gap below only one leaf of
	the pair. Let `u(l)` be the number of leaves that are not in a pair. The dimension admits at most `(u(l) + l + 1) / 2` gaps.

	A kept gap is in every dimension that constrains leaf `l`. Therefore, the number of kept gaps is at most `k(l)`, the minimum
	of these limits, or `l` if no dimension constrains the leaf. The insertion uses one kept gap:

		`gapRangeStart[l] <= gapRangeStart[l - 1] + k(l) - 1`

	The candidate gaps of leaf `l` are different leaves less than `l`, and they start at `gapRangeStart[l - 1]`. Therefore,
	`gap1ndexCeiling` is at most `gapRangeStart[l - 1] + l`. The last leaf, `n`, has the largest limit:

		`gap1ndexCeiling <= (k(1) - 1) + (k(2) - 1) + ... + (k(n - 1) - 1) + n = k(1) + k(2) + ... + k(n - 1) + 1`

	`k(l) <= l`, so the bound is never more than `n * (n - 1) / 2 + 1`.

	For example, a 2 × 2 map has four leaves, and `k(1)`, `k(2)`, and `k(3)` are 1, 2, and 3. The
	bound is `1 + 2 + 3 + 1 = 7`.

	Parameters
	----------
	state : StateMapFolding
		Folding state with `connectionGraph`.

	Returns
	-------
	ceilingMaximumGaps : int
		Upper bound of the `形MaximumGaps` values.
	"""
	connectionGraph: 形ArrayTotalLeaves3D = state.connectionGraph
	leaves: 形ArraySelector1D = numpy.arange(connectionGraph.shape[1])
	leavesUnpaired: 形ArrayInteger = numpy.tril(connectionGraph == leaves).sum(axis=2)
	gapsPerLeaf: 形ArraySelector1D = numpy.where(numpy.diagonal(connectionGraph, axis1=1, axis2=2) == leaves
		, leaves, (leavesUnpaired + leaves + inclusive) // 2).min(axis=0)
	return int(gapsPerLeaf[:-1].sum()) + oneIndexed

def 工ceilingMeanders(state: StateMeanders) -> int:
	"""Compute an upper bound of every `形Meanders` value in the next transfer.

	(AI generated docstring)

	Each arch code has at most four successors, so the sum of all counts after the transfer is at most four times the sum before
	it. No count is more than the sum.
	"""
	return 4 * state.meandersActive

def 工ceilingTotalLeaves(state: StateMapFolding) -> int:
	"""Compute the largest leaf value: `leaf1ndex` is `totalLeaves + 1` when every leaf is in the folding."""
	return state.totalLeaves + oneIndexed

lookupCeiling: dict[str, Callable[[Any], int]] = {
	'形ArcCode': 工ceilingArcCode,
	'形ArrayArcCode': 工ceilingArrayArcCode,
	'形ArrayArcCode1D': 工ceilingArrayArcCode,
	'形ArrayMaximumGaps1D': 工ceilingMaximumGaps,
	'形ArrayTotalLeaves1D': 工ceilingTotalLeaves,
	'形ArrayTotalLeaves2D': 工ceilingTotalLeaves,
	'形ArrayTotalLeaves3D': 工ceilingTotalLeaves,
	'形MaximumGaps': 工ceilingMaximumGaps,
	'形Meanders': 工ceilingMeanders,
	'形NumPyMaximumGaps': 工ceilingMaximumGaps,
	'形NumPyTotalLeaves': 工ceilingTotalLeaves,
	'形TotalLeaves': 工ceilingTotalLeaves,
}

def 工datatype(名Type: str, state: StateMapFolding | StateMeanders) -> dtype[unsignedinteger]:
	"""Select the narrowest unsigned datatype that holds every value of `名Type` in the computation in `state`.

	(AI generated docstring)

	You can pass the annotation of a field, such as `'形ArrayMaximumGaps1D'`. The attribute `name` of the
	result, such as `'uint16'`, is also the name of the datatype in Numba and in JAX.

	Parameters
	----------
	名Type : str
		Key of `lookupCeiling`.
	state : StateMapFolding | StateMeanders
		Computation state. The offsets of a folding state need `connectionGraph`. The widths of a meander state are for the next
		transfer, and they need the current `bitWidthArcCode` and `meandersActive`.

	Returns
	-------
	datatype : dtype[unsignedinteger]
		NumPy datatype.
	"""
	return min_scalar_type(lookupCeiling[名Type](state))
