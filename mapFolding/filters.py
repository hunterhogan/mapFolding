"""Test leaf assignments and filter elimination search spaces.

(AI generated docstring)

You can test leaf membership, pinned leaves, and pile positions. Use the type predicates to
distinguish a pinned leaf index from a `ChoicesLeaf` without validating index bounds.

Contents
--------
Boolean antecedents
	beansWithoutCornbread
		Test whether a permutation space pins one leaf of a beans-and-cornbread pair without the other.
	choicesLeaf吗
		Identify a `ChoicesLeaf` and narrow the value's type.
	leafInChoicesLeaf吗
		Test whether a `ChoicesLeaf` contains a leaf index.
	leafPinned吗
		Test whether a leaf is already assigned in a pinned-leaf mapping.
	leaf吗
		Identify a leaf-index value and narrow the value's type.
	makeAgreements
		Make the agreements of each folding with each permutation space.
	moreThanLeaf零吗
		Test whether a numeric leaf-space value exceeds the first non-origin leaf.
	notPileLast
		Test whether a pile differs from the final pile index.
	oddLeaf2上nDimensional吗
		Test the binary digit at a dimension position in a leaf label.
	pileChoicesLeaf吗
		Identify a pile paired with `ChoicesLeaf` and narrow the pair's type.
Filtering functions
	是valid
		Keep permutation spaces whose validity flag is true.
"""
from __future__ import annotations

from gmpy2 import bit_test as isBit1吗
from mapFolding import 一, 零, 首一, 首零一
from mapFolding.theTypes import ChoicesLeaf, DimensionIndex, Leaf, LeafSpace
from operator import attrgetter, methodcaller
from typing import TYPE_CHECKING, TypeIs
from Z0Z_tools import DOTvalues
import numpy

if TYPE_CHECKING:
	from collections.abc import Sequence
	from mapFolding.dataBaskets import PermutationSpace, StateElimination
	from mapFolding.theTypes import Pile, PinnedLeaves
	from numpy.typing import NDArray

#======== Boolean antecedents ================================================

def leafInChoicesLeaf吗(leaf: Leaf, choicesLeaf: ChoicesLeaf) -> bool:
	"""Test whether a `ChoicesLeaf` contains a leaf index.

	(AI generated docstring)

	You can check the bit at `leaf` in `choicesLeaf` with `gmpy2.mpz.bit_test`. Supply a leaf index
	below the sentinel position.

	Parameters
	----------
	leaf : Leaf
		Leaf index to test.
	choicesLeaf : ChoicesLeaf
		`ChoicesLeaf`.

	Returns
	-------
	leafIsPresent : bool
		`True` when the bit for `leaf` is set.

	"""
	return choicesLeaf.bit_test(leaf)

def leafPinned吗(leavesPinned: PinnedLeaves, leaf: Leaf) -> bool:
	"""Test whether a leaf is already assigned in a pinned-leaf mapping.

	(AI generated docstring)

	You can check whether `leaf` occurs among the values in `leavesPinned`.

	Parameters
	----------
	leavesPinned : PinnedLeaves
		Pinned leaf indices keyed by pile.
	leaf : Leaf
		Leaf index to find.

	Returns
	-------
	leafIsPinned : bool
		`True` when `leaf` occurs in `leavesPinned.values()`.
	"""
	return leaf in leavesPinned.values()

def notPileLast(pileLast: Pile, pile: Pile) -> bool:
	"""Test whether a pile differs from the final pile index.

	(AI generated docstring)

	You can compare `pile` with `pileLast` without checking whether `pile` belongs to the map.

	Parameters
	----------
	pileLast : Pile
		Final pile index.
	pile : Pile
		Pile index to compare.

	Returns
	-------
	pileIsNotLast : bool
		`True` when `pile` and `pileLast` differ.

	Examples
	--------
	No invocation outside tests is currently present in the codebase.
	"""
	return pileLast != pile

def leaf吗(leafSpace: LeafSpace | None) -> TypeIs[Leaf]:
	"""Identify a leaf-index value and narrow the value's type.

	(AI generated docstring)

	You can identify the integer type used for pinned leaves and use a positive result for
	`typing.TypeIs` narrowing without validating index bounds. You also accept integer subclasses,
	including `bool`.

	Parameters
	----------
	leafSpace : LeafSpace | None
		Pinned leaf, `ChoicesLeaf`, or `None` to inspect.

	Returns
	-------
	leafSpaceIsLeaf : TypeIs[Leaf]
		`True` for an instance of the leaf-index type.

	See Also
	--------
	`choicesLeaf吗`
		Identify a `ChoicesLeaf` instead of a pinned leaf.
	`mapFolding.dataBaskets.PermutationSpace.pilePinned吗`
		Check the assignment at a pile and normalize the leaf set.

	"""
	return isinstance(leafSpace, Leaf)

def choicesLeaf吗(leafSpace: LeafSpace | None) -> TypeIs[ChoicesLeaf]:
	"""Identify a `ChoicesLeaf` and narrow the value's type.

	(AI generated docstring)

	You can identify the `ChoicesLeaf` type and use a positive result for `typing.TypeIs` narrowing
	without checking the sentinel or leaf count.

	Parameters
	----------
	leafSpace : LeafSpace | None
		Pinned leaf, `ChoicesLeaf`, or `None` to inspect.

	Returns
	-------
	leafSpaceIsChoicesLeaf : TypeIs[ChoicesLeaf]
		`True` for an instance of the `ChoicesLeaf` type.

	See Also
	--------
	`leaf吗`
		Identify a pinned leaf instead of a `ChoicesLeaf`.
	`mapFolding.dataBaskets.PermutationSpace.pileUndetermined吗`
		Check the assignment at a pile and normalize the leaf set.

	"""
	return isinstance(leafSpace, ChoicesLeaf)

def pileChoicesLeaf吗(pileLeafSpace: tuple[Pile, LeafSpace]) -> TypeIs[tuple[Pile, ChoicesLeaf]]:
	"""Identify a pile paired with `ChoicesLeaf` and narrow the pair's type.

	(AI generated docstring)

	You can check that `pileLeafSpace` contains an integer pile index and a `ChoicesLeaf`, then use a positive
	result for `typing.TypeIs` narrowing. Validate index bounds and the sentinel separately.

	Parameters
	----------
	pileLeafSpace : tuple[Pile, LeafSpace]
		Pile index paired with a pinned leaf or `ChoicesLeaf`.

	Returns
	-------
	pileHasChoicesLeaf : TypeIs[tuple[Pile, ChoicesLeaf]]
		`True` when the pile is an integer and the second item is a `ChoicesLeaf`.

	"""
	return isinstance(pileLeafSpace[0], int) and choicesLeaf吗(pileLeafSpace[1])

def beansWithoutCornbread(state: StateElimination, permutationSpace: PermutationSpace) -> bool:
	"""Test whether `permutationSpace` pins one leaf of a beans-and-cornbread pair without the other.

	(AI generated docstring)

	The pairs are leaves `一 + 零` and `一`, and leaves `首一(state.totalDimensions)` and
	`首零一(state.totalDimensions)`. A pinned leaf is a value of `permutationSpace`.

	Parameters
	----------
	state : StateElimination
		Elimination state supplying `totalDimensions` for the head-relative pair.
	permutationSpace : PermutationSpace
		Permutation space whose values are tested.

	Returns
	-------
	beansWithoutCornbread : bool
		`True` when, for at least one pair, exactly one leaf is a value of `permutationSpace`.
	"""
	return any((beans in DOTvalues(permutationSpace)) ^ (cornbread in DOTvalues(permutationSpace))
		for beans, cornbread in ((一 + 零, 一), (首一(state.totalDimensions), 首零一(state.totalDimensions))))

def makeAgreements(boxOfPermutationSpace: Sequence[PermutationSpace], arrayFoldings: NDArray[numpy.uint8]) -> NDArray[numpy.bool_]:
	"""Make the agreements of each folding with each permutation space.

	A folding agrees with a permutation space when the folding has every leaf that the permutation space pins, at the pile
	where the permutation space pins it. A permutation space that pins no leaf agrees with every folding.

	Parameters
	----------
	boxOfPermutationSpace : Sequence[PermutationSpace]
		Permutation spaces whose pinned leaves are compared with each folding.
	arrayFoldings : NDArray[numpy.uint8]
		One row per folding; column `pile` holds the leaf at `pile`.

	Returns
	-------
	agreements : NDArray[numpy.bool_]
		`agreements[folding, permutationSpace]` is `True` when that folding agrees with that permutation space.
	"""
	#=SIN= Import inside a function: `pandas` is optional.
	# ruff: ignore[import-outside-top-level]
	import pandas

	leavesPinned: pandas.DataFrame = (pandas.DataFrame(map(methodcaller('pinnedLeaves'), boxOfPermutationSpace))
		.melt(ignore_index=False, var_name='pile', value_name='leaf').dropna().astype({'leaf': int}).reset_index(names='permutationSpace'))
	foldings: pandas.DataFrame = (pandas.DataFrame(arrayFoldings)
		.melt(ignore_index=False, var_name='pile', value_name='leaf').astype({'leaf': int}).reset_index(names='folding'))
	leavesAgreeing: pandas.DataFrame = leavesPinned.merge(foldings, on=['pile', 'leaf'])
	return (numpy.bincount(leavesAgreeing['folding'].to_numpy() * len(boxOfPermutationSpace) + leavesAgreeing['permutationSpace'].to_numpy()
			, minlength=len(arrayFoldings) * len(boxOfPermutationSpace)).reshape(len(arrayFoldings), len(boxOfPermutationSpace))
		== numpy.bincount(leavesPinned['permutationSpace'].to_numpy(), minlength=len(boxOfPermutationSpace)))

#======== Filtering functions ================================================

def 是valid(boxOfPermutationSpace: list[PermutationSpace]) -> list[PermutationSpace]:
	"""Keep permutation spaces whose validity flag is true.

	(AI generated docstring)

	You can filter `boxOfPermutationSpace` by each object's `valid` attribute. You receive a new list
	containing the original objects without additional validation.

	Parameters
	----------
	boxOfPermutationSpace : list[PermutationSpace]
		Permutation spaces to filter.

	Returns
	-------
	boxOfPermutationSpaceValid : list[PermutationSpace]
		Original permutation-space objects with a true validity flag.
	"""
	return list(filter(attrgetter('valid'), boxOfPermutationSpace))

def moreThanLeaf零吗(leaf: LeafSpace) -> bool:
	"""Test whether `leaf` is greater than the first non-origin leaf.

	(AI generated docstring)

	You can exclude the origin leaf and the leaf numbered `1` from a sequence of leaf indices by
	comparing the numeric value directly with `零`. You do not distinguish a leaf index from an
	encoded domain in this comparison.

	Parameters
	----------
	leaf : LeafSpace
		Numeric leaf-space value to compare with `1`.

	Returns
	-------
	leafIsNotOriginOrZero : bool
		`True` when the numeric value of `leaf` is greater than `1`.

	Examples
	--------
	From `pinByDomain.py`, with the leaf labels already computed.

		```python
		filter(moreThanLeaf零吗, mapShape首ProductsSumsInSubSubHyperplane)
		```

	"""
	return 零 < leaf

def oddLeaf2上nDimensional吗(dimension: DimensionIndex, leaf: Leaf) -> bool:
	"""Test whether the coordinate bit at `dimension` is set in `leaf`.

	(AI generated docstring)

	You can inspect whether `leaf` has coordinate `1` on the axis indexed by
	`dimension`. The bit test uses `gmpy2.bit_test`.

	Parameters
	----------
	dimension : DimensionIndex
		Nonnegative dimension index, counted from the least significant bit.
	leaf : Leaf
		Leaf index whose coordinate is tested.

	Returns
	-------
	isOddLeaf : bool
		`True` when the bit at `dimension` is set in `leaf`.

	"""
	return isBit1吗(leaf, dimension)
