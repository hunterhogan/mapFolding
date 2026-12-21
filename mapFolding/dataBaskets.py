"""Store folding and meander computation state.

(AI generated docstring)

You can use this module to construct mutable state for map-folding and meander algorithms.
State initialization derives map sizes, connection lookups, or arch-code limits from the supplied
problem. `StateMeandersAxis` selects the initial arch code and fixed threshold for axis-meanders.

Contents
--------
Folding state
	StateMapFolding
		Store insertion-search state and count folding groups.
	StateMapFoldingParallel
		Extend insertion-search state with task-division fields.
	StateMapFoldingSymmetric
		Store insertion-search state and symmetric-fold comparison indices.
Meander state
	StateMeanders
		Store transfer counts, boundary position, and integer-width limits.
	StateMeandersAxis
		Store pile-axis or strip-axis transfer counts with a fixed arch-code threshold.
Numba types
	形DataclassNumba
		Re-export the compiled-state adapter from `mapFolding.dataBasketsAnnex`.
	形StateMapFoldingNumba
		Re-export the compiled map-folding state type from `mapFolding.dataBasketsAnnex`.

"""
from __future__ import annotations

from mapFolding.beDRY import getTotalLeaves
from mapFolding.dataStructures import makeConnectionGraph, makeDataContainer
from mapFolding.theTypes import (
	形ArcCode, 形ArrayElephino1D, 形ArrayTotalLeaves1D, 形ArrayTotalLeaves3D, 形BoundaryValues, 形Elephino, 形Meanders, 形TotalFolds, 形TotalLeaves)
from typing import get_args, override, TYPE_CHECKING
import dataclasses
import numpy

if TYPE_CHECKING:
	from mapFolding.theTypes import 形ArraySelector
	from typing import Literal, LiteralString

@dataclasses.dataclass(slots=True)
class StateMapFolding:
	"""Store mutable insertion-search state for a map-folding computation.

	(AI generated docstring)

	You can use this class to carry a folding search between initialization and algorithm execution.
	Construction derives the dimension count, leaf count, and connection graph from the supplied
	dimension lengths. Counting algorithms update the counters, cursors, and leaf-neighbor arrays.

	Array Initialization
	--------------------
	The leaf count is calculated by `mapFolding.beDRY.getTotalLeaves`, and the graph is built by
	`mapFolding.dataStructures.makeConnectionGraph`. Construction does not validate dimension
	signs. Positive dimensions are expected.

	An array whose `shape` tuple is empty is replaced with storage allocated by
	`mapFolding.dataStructures.makeDataContainer`. An ordinary empty array with shape `(0,)` is
	retained because its shape tuple is not empty. Leaf-neighbor and gap-range arrays normally have
	one entry per leaf plus a zero sentinel. The gap workspace normally has the square of the leaf
	count plus one entry. Explicit arrays are retained without shape validation.

	Attributes
	----------
	mapShape : tuple[形TotalLeaves, ...]
		Inspect dimension lengths in their supplied order.
	groupsOfFolds : 形TotalFolds = 形TotalFolds(0)
		Accumulate folding groups, each contributing one folding per leaf.
	gap1ndex : 形Elephino = 形Elephino(0)
		Track the one-based cursor within the gap workspace.
	gap1ndexCeiling : 形Elephino = 形Elephino(0)
		Track the upper bound of the gap-workspace cursor.
	次Dimension : 形TotalLeaves = 形TotalLeaves(0)
		Track the zero-based dimension cursor.
	次Leaf : 形TotalLeaves = 形TotalLeaves(0)
		Track a zero-based leaf cursor within a search loop.
	次MiniGap : 形Elephino = 形Elephino(0)
		Track a zero-based cursor within a candidate gap range.
	leaf1ndex : 形TotalLeaves = 形TotalLeaves(1)
		Track the one-based leaf label currently being inserted.
	leafConnectee : 形TotalLeaves = 形TotalLeaves(0)
		Track the leaf label selected for a connection.
	dimensionsUnconstrained : 形TotalLeaves
		Track the number of unconstrained dimensions. The initial value is zero.
	countDimensionsGapped : 形ArrayTotalLeaves1D
		Track the number of dimensions admitting each candidate gap.
	gapRangeStart : 形ArrayElephino1D
		Track starting offsets of candidate gap ranges.
	gapsWhere : 形ArrayTotalLeaves1D
		Store candidate gap positions in the search workspace.
	leafAbove : 形ArrayTotalLeaves1D
		Map each leaf label to the neighboring leaf above.
	leafBelow : 形ArrayTotalLeaves1D
		Map each leaf label to the neighboring leaf below.
	connectionGraph : 形ArrayTotalLeaves3D
		Inspect the connection lookup derived during initialization.
	totalDimensions : 形TotalLeaves
		Inspect the dimension count derived from `mapShape`.
	totalLeaves : 形TotalLeaves
		Inspect the leaf count derived from `mapShape`.
	totalFolds : 形TotalFolds
		Inspect the computed count obtained by multiplying the group count by the leaf count.

	"""

	mapShape: tuple[形TotalLeaves, ...] = dataclasses.field(init=True)
	"""Dimensions of the map being analyzed for folding patterns."""

	groupsOfFolds: 形TotalFolds = dataclasses.field(default=形TotalFolds(0), metadata={'theCountingIdentifier': True})
	"""Current count of distinct folding pattern groups: each group has `totalLeaves`-many foldings."""

	gap1ndex: 形Elephino = dataclasses.field(default=形Elephino(0))
	"""The current 1-indexed position of the 'gap' during computation: 1-indexed as opposed to 0-indexed."""
	gap1ndexCeiling: 形Elephino = dataclasses.field(default=形Elephino(0))
	"""The upper bound of `gap1ndex`."""
	次Dimension: 形TotalLeaves = dataclasses.field(default=形TotalLeaves(0))
	"""The current 0-indexed position of the dimension during computation."""
	次Leaf: 形TotalLeaves = dataclasses.field(default=形TotalLeaves(0))
	"""The current 0-indexed position of a leaf in a loop during computation: not to be confused with `leaf1ndex`."""
	次MiniGap: 形Elephino = dataclasses.field(default=形Elephino(0))
	"""The current 0-indexed position of a 'gap' in a loop during computation."""
	leaf1ndex: 形TotalLeaves = dataclasses.field(default=形TotalLeaves(1))
	"""The current 1-indexed position of the leaf during computation: 1-indexed as opposed to 0-indexed."""
	leafConnectee: 形TotalLeaves = dataclasses.field(default=形TotalLeaves(0))
	"""Target leaf for connection operations."""
	dimensionsUnconstrained: 形TotalLeaves = dataclasses.field(default=形TotalLeaves(0))
	"""Count of dimensions not subject to folding constraints."""

	countDimensionsGapped: 形ArrayTotalLeaves1D = dataclasses.field(default_factory=lambda: 形ArrayTotalLeaves1D([]), init=True, metadata={'dtype': get_args(get_args(形ArrayTotalLeaves1D)[1])[0]})
	"""Array tracking computed number of dimensions with gaps."""
	gapRangeStart: 形ArrayElephino1D = dataclasses.field(default_factory=lambda: 形ArrayElephino1D([]), init=True, metadata={'dtype': get_args(get_args(形ArrayElephino1D)[1])[0]})
	"""Array tracking computed starting positions of gap ranges."""
	gapsWhere: 形ArrayTotalLeaves1D = dataclasses.field(default_factory=lambda: 形ArrayTotalLeaves1D([]), init=True, metadata={'dtype': get_args(get_args(形ArrayTotalLeaves1D)[1])[0]})
	"""Array indicating locations of gaps in the folding pattern."""
	leafAbove: 形ArrayTotalLeaves1D = dataclasses.field(default_factory=lambda: 形ArrayTotalLeaves1D([]), init=True, metadata={'dtype': get_args(get_args(形ArrayTotalLeaves1D)[1])[0]})
	"""Array tracking the leaves above the current leaf, `leaf1ndex`, during computation."""
	leafBelow: 形ArrayTotalLeaves1D = dataclasses.field(default_factory=lambda: 形ArrayTotalLeaves1D([]), init=True, metadata={'dtype': get_args(get_args(形ArrayTotalLeaves1D)[1])[0]})
	"""Array tracking the leaves below the current leaf, `leaf1ndex`, during computation."""

	connectionGraph: 形ArrayTotalLeaves3D = dataclasses.field(init=False, metadata={'dtype': get_args(get_args(形ArrayTotalLeaves3D)[1])[0]})
	"""Unchanging array representing connections between all leaves."""
	totalDimensions: 形TotalLeaves = dataclasses.field(init=False)
	"""Unchanging total number of dimensions in the map."""
	totalLeaves: 形TotalLeaves = dataclasses.field(init=False)
	"""Unchanging total number of leaves in the map."""

	@property
	def totalFolds(self) -> 形TotalFolds:
		"""Compute the folding count represented by the current group count.

		(AI generated docstring)

		You can use this property to convert the accumulated group count to the number of foldings.
		The property reflects the current search progress and is zero before any group has been counted.

		Returns
		-------
		totalFolds : 形TotalFolds
			Product of `self.totalLeaves` and `self.groupsOfFolds`.
		"""
		return 形TotalFolds(self.totalLeaves) * self.groupsOfFolds

	def __post_init__(self) -> None:
		"""Ensure all fields have a value.

		(AI generated docstring)

		Zero-dimensional array placeholders are replaced with storage sized for the map.
		`gapsWhere` receives `totalLeaves ** 2 + 1` entries; the other search arrays receive
		`totalLeaves + 1` entries. Supplied arrays with one or more dimensions are retained,
		including empty arrays. `totalDimensions`, `totalLeaves`, and `connectionGraph` are derived
		from `mapShape`.
		"""
		self.totalDimensions = 形TotalLeaves(len(self.mapShape))
		self.totalLeaves = 形TotalLeaves(getTotalLeaves(self.mapShape))

		totalLeavesAsInt = int(self.totalLeaves)

		self.connectionGraph = makeConnectionGraph(self.mapShape, totalLeavesAsInt, self.__dataclass_fields__['connectionGraph'].metadata['dtype'])

		if self.gapsWhere.ndim == 0:
			self.gapsWhere = makeDataContainer(totalLeavesAsInt * totalLeavesAsInt + 1, self.__dataclass_fields__['gapsWhere'].metadata['dtype'])
		if self.countDimensionsGapped.ndim == 0:
			self.countDimensionsGapped = makeDataContainer(totalLeavesAsInt + 1, self.__dataclass_fields__['countDimensionsGapped'].metadata['dtype'])
		if self.gapRangeStart.ndim == 0:
			self.gapRangeStart = makeDataContainer(totalLeavesAsInt + 1, self.__dataclass_fields__['gapRangeStart'].metadata['dtype'])
		if self.leafAbove.ndim == 0:
			self.leafAbove = makeDataContainer(totalLeavesAsInt + 1, self.__dataclass_fields__['leafAbove'].metadata['dtype'])
		if self.leafBelow.ndim == 0:
			self.leafBelow = makeDataContainer(totalLeavesAsInt + 1, self.__dataclass_fields__['leafBelow'].metadata['dtype'])

@dataclasses.dataclass(slots=True)
class StateMapFoldingParallel(StateMapFolding):
	"""Extend map-folding state with task-division fields.

	(AI generated docstring)

	You can use this class to construct a task-specific folding search. This class inherits the
	arrays, search cursors, and counting property of `StateMapFolding` and adds task selection.

	Task Preconditions
	------------------
	Use task counts no greater than the leaf count and task indices within the selected count.
	Construction does not validate these constraints. A count greater than the leaf count can
	overcount foldings.

	Attributes
	----------
	taskDivisions : 形TotalLeaves = 形TotalLeaves(0)
		Number of tasks. Initialization replaces zero with the derived leaf count.
	task次 : 形TotalLeaves = 形TotalLeaves(0)
		Zero-based task index selecting this state within the divided computation.

	"""

	taskDivisions: 形TotalLeaves = dataclasses.field(default=形TotalLeaves(0))
	"""Select the number of computation tasks.

	(AI generated docstring)

	Initialization replaces zero with the derived leaf count. Values greater than the leaf count
	can overcount foldings; construction does not validate the upper bound.
	"""

	task次: 形TotalLeaves = dataclasses.field(default=形TotalLeaves(0))
	"""Select the zero-based task represented by this state.

	(AI generated docstring)

	Use an index from zero through one less than the selected task count. Construction does not
	validate the index.
	"""

	def __post_init__(self) -> None:
		"""Initialize parallel-specific state after base initialization.

		(AI generated docstring)

		The inherited arrays and map-derived values are initialized. A zero `taskDivisions` selects
		one task per leaf; a nonzero `taskDivisions` is retained. Task bounds are not validated.
		"""
		super().__post_init__()
		if self.taskDivisions == 0:
			self.taskDivisions = 形TotalLeaves(int(self.totalLeaves))

@dataclasses.dataclass(slots=True)
class StateMapFoldingSymmetric(StateMapFolding):
	"""Store mutable insertion-search state for symmetric map foldings.

	(AI generated docstring)

	Shared fields and array initialization are inherited from `StateMapFolding`.
	You can use this class to carry a folding search between initialization and algorithm execution.
	Construction derives the dimension count, leaf count, and connection graph from the supplied
	dimension lengths. Counting algorithms update the counters, cursors, and leaf-neighbor arrays.

	Array Initialization
	--------------------
	The leaf count is calculated by `mapFolding.beDRY.getTotalLeaves`, and the graph is built by
	`mapFolding.dataStructures.makeConnectionGraph`. Construction does not validate dimension
	signs. Positive dimensions are expected.

	An array whose `shape` tuple is empty is replaced with storage allocated by
	`mapFolding.dataStructures.makeDataContainer`. An ordinary empty array with shape `(0,)` is
	retained because its shape tuple is not empty. Leaf-neighbor and gap-range arrays normally have
	one entry per leaf plus a zero sentinel. The gap workspace normally has the square of the leaf
	count plus one entry. Explicit arrays are retained without shape validation.

	Symmetry Index Layout
	---------------------
	`indices` has shape `(totalLeaves + 1, totalLeaves // 2, 2)`. The last axis stores pairs of
	positions used to compare a leaf sequence with its reversed cyclic alignment.

	Attributes
	----------
	mapShape : tuple[形TotalLeaves, ...]
		Inspect dimension lengths in their supplied order.
	symmetricFolds : 形TotalFolds = 形TotalFolds(0)
		Accumulate foldings that satisfy the symmetry constraint.
	gap1ndex : 形Elephino = 形Elephino(0)
		Track the one-based cursor within the gap workspace.
	gap1ndexCeiling : 形Elephino = 形Elephino(0)
		Track the upper bound of the gap-workspace cursor.
	次Dimension : 形TotalLeaves = 形TotalLeaves(0)
		Track the zero-based dimension cursor.
	次Leaf : 形TotalLeaves = 形TotalLeaves(0)
		Track a zero-based leaf cursor within a search loop.
	次MiniGap : 形Elephino = 形Elephino(0)
		Track a zero-based cursor within a candidate gap range.
	leaf1ndex : 形TotalLeaves = 形TotalLeaves(1)
		Track the one-based leaf label currently being inserted.
	leafConnectee : 形TotalLeaves = 形TotalLeaves(0)
		Track the leaf label selected for a connection.
	dimensionsUnconstrained : 形TotalLeaves
		Track the number of unconstrained dimensions. The initial value is zero.
	countDimensionsGapped : 形ArrayTotalLeaves1D
		Track the number of dimensions admitting each candidate gap.
	gapRangeStart : 形ArrayElephino1D
		Track starting offsets of candidate gap ranges.
	gapsWhere : 形ArrayTotalLeaves1D
		Store candidate gap positions in the search workspace.
	leafAbove : 形ArrayTotalLeaves1D
		Map each leaf label to the neighboring leaf above.
	leafBelow : 形ArrayTotalLeaves1D
		Map each leaf label to the neighboring leaf below.
	connectionGraph : 形ArrayTotalLeaves3D
		Inspect the connection lookup derived during initialization.
	totalDimensions : 形TotalLeaves
		Inspect the dimension count derived from `mapShape`.
	totalLeaves : 形TotalLeaves
		Inspect the leaf count derived from `mapShape`.
	leafComparison : 形ArrayTotalLeaves1D
		Store the leaf sequence used for symmetric-fold comparisons.
	indices : 形ArrayTotalLeaves3D
		Inspect precomputed pairs of positions for symmetric-fold comparisons.

	"""

	symmetricFolds: 形TotalFolds = dataclasses.field(default=形TotalFolds(0), metadata={'theCountingIdentifier': True})
	"""Current count of symmetric folds."""

	leafComparison: 形ArrayTotalLeaves1D = dataclasses.field(default_factory=lambda: 形ArrayTotalLeaves1D([]), init=True, metadata={'dtype': get_args(get_args(形ArrayTotalLeaves1D)[1])[0]})
	"""Array for finding symmetric folds."""

	indices: 形ArrayTotalLeaves3D = dataclasses.field(init=False, metadata={'dtype': get_args(get_args(形ArrayTotalLeaves3D)[1])[0]})
	"""Precomputed index pairs for symmetric fold checking."""

	def __post_init__(self) -> None:
		"""Ensure all fields have a value.

		(AI generated docstring)

		The inherited search arrays and map-derived values are initialized. `indices` receives
		cyclic comparison pairs with shape `(totalLeaves + 1, totalLeaves // 2, 2)`.
		A zero-dimensional `leafComparison` is replaced with `totalLeaves + 1` entries.
		Supplied arrays with one or more dimensions are retained, including empty arrays.
		"""
		super(StateMapFoldingSymmetric, self).__post_init__()
		totalLeavesAsInt = int(self.totalLeaves)

		arrayIndexCoordinates: 形ArraySelector = numpy.indices((totalLeavesAsInt + 1, totalLeavesAsInt // 2))
		self.indices = numpy.stack(((arrayIndexCoordinates[1] + arrayIndexCoordinates[0]) % (totalLeavesAsInt + 1)
							, (-2 - arrayIndexCoordinates[1] + arrayIndexCoordinates[0]) % (totalLeavesAsInt + 1))
							, axis=2).astype(self.__dataclass_fields__['indices'].metadata['dtype'], copy=False)

		if self.leafComparison.ndim == 0:
			self.leafComparison = makeDataContainer(totalLeavesAsInt + 1, self.__dataclass_fields__['leafComparison'].metadata['dtype'])

@dataclasses.dataclass(slots=True)
class StateMeanders:
	"""Store transfer counts and boundary progress for a meander computation.

	(AI generated docstring)

	You can use this class to start or continue a meander computation. Construction fills an empty
	count lookup, selects a starting boundary when the supplied boundary is zero, and derives bit
	limits for fixed-width storage.

	Initialization
	--------------
	A falsy `boundary` is replaced with `n - 1`. An empty `lookupMeanders` is replaced using
	`mapFolding.algorithms.matrixMeandersShare.makeLookupMeanders`. A supplied nonempty lookup
	is retained, and the bit width and locator mask are recomputed from its largest key.
	Initialization requires a nonempty lookup after this setup.

	The default capacity is the usable nonnegative value bits shared by
	`mapFolding.theTypes.形ArcCode` and `mapFolding.theTypes.形Meanders`, using NumPy
	datatype limits [1]. A supplied `bitWidthLimit` replaces that capacity. Transfer-step
	intermediate values and count aggregation are accounted for by the width predicates.

	Attributes
	----------
	n : int
		Computation index used to initialize the transfer problem.
	kind : Literal['semi', 'meanders'] | LiteralString
		Meander family used by lookup initialization.
	boundary : int = 0
		Current transfer boundary; initialization replaces zero with `n - 1`.
	lookupMeanders : dict[int, int]
		Arch codes mapped to active counts, using Python integers without a fixed-width limit.
	bitWidthArcCode : int = 0
		Number of bits in the largest active arch code, recomputed during initialization.
	bitsLocator : int = 0
		Mask selecting bit positions zero, two, four, and so on below the current width.
	arcCodeMaximum : int = 0
		Power-of-two threshold derived from the current boundary.
	bitWidthLimit : int
		Usable nonnegative value bits, defaulting to the capacity shared by the fixed-width datatypes.
	次Target : int = 0
		Mutable target cursor whose interpretation depends on the algorithm.
	countAddend : int = 0
		Completed counting contributions removed from the active lookup.
	lookupBoundaryValues : dict[int, 形BoundaryValues]
		The size of each transfer, keyed by `boundary + 1` after the transfer, so the starting arch
		codes have the key `n`. Only `mapFolding.algorithms.matrixMeandersPolars` records them.
	totalMeanders : int
		Sum of active counts and completed contributions; the sequence term after counting finishes.

	Examples
	--------
	`mapFolding.basecamp.countMeanders` initializes a state from a family and sequence index.

		```python
		state = StateMeanders(n, kind)
		```

	References
	----------
	[1] NumPy `numpy.iinfo`, integer datatype limits.
		https://numpy.org/doc/stable/reference/generated/numpy.iinfo.html

	"""

	n: int
	"""The index of the meanders problem being solved."""
	kind: Literal['semi', 'meanders'] | LiteralString
	"""'semi' for semi-meanders or 'meanders' for meanders."""

	boundary: int = 0
	"""The algorithm analyzes `n` boundaries starting at `boundary = n - 1`."""
	lookupMeanders: dict[int, int] = dataclasses.field(default_factory=dict[int, int])
	"""A Python `dict` (*dict*ionary) of `arcCode` to `meanders`. The values are stored as Python `int`
	(*int*eger), which may be arbitrarily large. Because of that property, `int` may also be called a 'bignum' (big *num*ber) or
	'bigint' (big *int*eger).
	"""

	bitWidthArcCode: int = 0
	"""The bit length of the largest active arch code."""
	bitsLocator: int = 0
	"""An odd-parity bit-mask with `bitWidthArcCode` bits."""
	arcCodeMaximum: int = 0
	"""Track the boundary-derived power-of-two threshold for arch codes.

	(AI generated docstring)
	"""

	bitWidthLimit: int = min(int(numpy.iinfo(形ArcCode).max).bit_length(), int(numpy.iinfo(形Meanders).max).bit_length())
	"""Select the usable nonnegative value bits for fixed-width computation.

	(AI generated docstring)
	"""
	次Target: int = 0
	"""What is being indexed depends on the algorithm flavor."""
	countAddend: int = 0
	"""Retain completed counting contributions removed from the active computation."""
	lookupBoundaryValues: dict[int, 形BoundaryValues] = dataclasses.field(default_factory=dict[int, 形BoundaryValues])
	"""The size of each transfer, keyed by the boundary."""

	def reduceBoundary(self) -> None:
		"""Advance to the next transfer step by reducing the boundary.

		(AI generated docstring)

		This method subtracts one from `self.boundary` and recomputes the stored bit width, locator mask,
		and arch-code threshold. This method returns `None`. The active lookup must be nonempty.
		"""
		self.boundary -= 1
		self._setBitWidth()
		self.setBitsLocator()
		self.set_arcCodeMaximum()

	def setBitsLocator(self) -> None:
		"""Compute an odd-parity bit-mask with `bitWidthArcCode` bits.

		Semiotics
		---------
		In binary, `bitsLocator` has alternating 0s and 1s and ends with a 1, such as '101',
		'0101', and '10101'. The last digit is in the 1's column, but programmers usually call it the
		"least significant bit" (LSB). If we count the columns from the right, the 1's column is
		column 1, the 2's column is column 2, the 4's column is column 3, and so on. When counting
		this way, `bitsLocator` has 1s in the columns with odd index numbers. Mathematicians and
		programmers, therefore, tend to call `bitsLocator` something like the "odd bit-mask", the
		"odd-parity numbers", or simply "odd mask" or "odd numbers". In addition to "odd" being
		inherently ambiguous in this context, this algorithm also segregates odd numbers from even
		numbers, so I avoid using "odd" and "even" in the names of these bit-masks.
		"""
		self.bitsLocator = sum(1 << one for one in range(0, self.bitWidthArcCode, 2))

	def _setBitWidth(self) -> None:
		"""I use this to refresh the arch-code bit width during initialization and boundary reduction.

		(AI generated docstring)

		This method updates `self.bitWidthArcCode` from the largest key in `self.lookupMeanders` and returns
		`None`. An empty lookup propagates `ValueError` from the maximum-key calculation.

		"""
		self.bitWidthArcCode = max(self.lookupMeanders.keys()).bit_length()

	def set_arcCodeMaximum(self) -> None:
		"""Set the arch-code threshold from the current transfer boundary.

		(AI generated docstring)

		This method stores `1 << (2 * self.boundary + 4)` in `self.arcCodeMaximum` and returns `None`.
		This method does not inspect or change the count lookup.
		"""
		self.arcCodeMaximum = 1 << (2 * self.boundary + 4)

	@property
	def totalMeanders(self) -> int:
		"""Inspect the total represented by the current meander state.

		(AI generated docstring)

		You can use this property to read the sequence term after counting finishes. Before completion,
		`totalMeanders` combines active transfer counts with completed contributions and does not
		represent the final sequence term. The property reflects changes to `self.lookupMeanders` and
		`self.countAddend` whenever accessed.

		Returns
		-------
		totalMeanders : int
			Sum of `self.lookupMeanders.values()` and `self.countAddend`, using Python integers.

		Examples
		--------
		`mapFolding.basecamp.countMeanders` reads the completed total for saving.

			```python
			countTotal: int = state.totalMeanders
			```

		"""
		return sum(self.lookupMeanders.values()) + self.countAddend

	def __post_init__(self) -> None:
		"""Initialize the transfer boundary, active counts, and arch-code limits.

		(AI generated docstring)

		A zero `boundary` selects `n - 1`. An empty `lookupMeanders` selects the initial counts for
		`kind`, `n`, and the selected boundary. A supplied nonempty lookup is retained. The resulting
		lookup must be nonempty so its largest arch code can determine `bitWidthArcCode`.
		`bitsLocator` and `arcCodeMaximum` are refreshed from the initialized state.
		"""
		if not self.boundary:
			self.boundary = self.n - 1

		if not self.lookupMeanders:
			#ruff: ignore[import-outside-top-level] #=SIN= Avoid "circular import".
			from mapFolding.algorithms.matrixMeandersShare import makeLookupMeanders
			self.lookupMeanders = makeLookupMeanders(self.kind, self.n, self.boundary)

		self._setBitWidth()
		self.setBitsLocator()
		self.set_arcCodeMaximum()

@dataclasses.dataclass(slots=True)
class StateMeandersAxis(StateMeanders):
	"""Store transfer counts for pile-axis or strip-axis meanders.

	(AI generated docstring)

	You can initialize an axis-meander transfer problem or continue from supplied counts. The
	boundary, bit-width tracking, and total-count property are inherited from `StateMeanders`.
	The arch-code threshold depends on `n` and remains unchanged when the boundary decreases.

	Attributes
	----------
	kind : Literal['pile', 'pileDeadEnd', 'pileDeadEndOutward', 'strip', 'stripGap'] | LiteralString
		Axis-meander family. An empty initial lookup selects the arch codes of the first transfer step
		of the family's counting module, each with count one. `'pileDeadEnd'` and
		`'pileDeadEndOutward'` share their arch codes; `'pileDeadEndOutward'` places leaf 1's dead end
		only where it is not enclosed. Other labels require a nonempty supplied lookup.
	lookupMeanders : dict[int, int]
		Active arch-code counts. A nonempty supplied dictionary is retained.
	arcCodeMaximum : int
		Fixed threshold `1 << (4 * n + 4)` for `'stripGap'` and `1 << (2 * n + 4)` for other labels,
		recomputed during initialization and boundary reduction.

	See Also
	--------
	`StateMeanders`
		Inspect the inherited transfer boundary, count accumulation, and integer-width settings.
	"""
	kind: Literal['pile', 'pileDeadEnd', 'pileDeadEndOutward', 'strip', 'stripGap'] | LiteralString

	@override
	def set_arcCodeMaximum(self) -> None:
		"""Set the fixed arch-code threshold for the axis-meander problem.

		(AI generated docstring)

		`self.arcCodeMaximum` receives `1 << (4 * self.n + 4)` for `'stripGap'` and
		`1 << (2 * self.n + 4)` for other labels, independent of `self.boundary`. The inherited
		boundary reduction therefore retains the same threshold while `self.n` remains unchanged.
		"""
		self.arcCodeMaximum = 1 << {'stripGap': 4 * self.n + 4}.get(self.kind, 2 * self.n + 4)

	def __post_init__(self) -> None:
		"""Initialize axis-meander counts and inherited transfer limits.

		(AI generated docstring)

		An empty `lookupMeanders` selects `{0b1111: 1}` for `'pile'`, `{0b110: 1}` for `'strip'`,
		`{0b110010: 1}` for `'stripGap'`, and `{0b1111: 1, ~0b1101: 1, ~0b1110: 1}` for `'pileDeadEnd'`
		and `'pileDeadEndOutward'`. A nonempty supplied lookup is retained without consulting `kind`.
		A zero boundary selects `n - 1`, and the arch-code width, locator mask, and fixed axis
		threshold are refreshed.
		"""
		self.lookupMeanders = self.lookupMeanders or {
			'pile': {0b1111: 1}
			, 'pileDeadEnd': {0b1111: 1, ~0b1101: 1, ~0b1110: 1}
			, 'pileDeadEndOutward': {0b1111: 1, ~0b1101: 1, ~0b1110: 1}
			, 'strip': {0b110: 1}
			, 'stripGap': {0b110010: 1}
		}[self.kind]
		super().__post_init__()

#================== `numba` types =================================================================

# DEVELOPMENT
from mapFolding.dataBasketsAnnex import (  # ruff: ignore[module-import-not-at-top-of-file]
	形DataclassNumba as 形DataclassNumba, 形StateMapFoldingNumba as 形StateMapFoldingNumba)
