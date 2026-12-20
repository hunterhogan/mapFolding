"""Generate stamp-folding and meander permutations with linked interval search.

(AI generated docstring)

You can obtain leaf orders for the canonical families accepted by `doTheNeedful`.
The search retains every generated permutation in memory and supports representative
selection through `SettingsMode`.

Contents
--------
Search Functions
	appendFoldings
		Append completed foldings to the album under the selected family and symmetry rules.
	count
		Explore completions of a prepared stamp-folding or meander search state.
	cross
		Explore a crossing through the selected interval and undo its graph changes.
	foldingCanonical吗
		Test whether `folding` represents its equivalence class.
	insert
		Insert a configured interval into a node's interval list.
	makeFolding
		Make the folding that the linked intervals of a completed search state encode.
	remove
		Remove a boundary interval from a node's accessible intervals.
	setIntervalEnds
		Assign a node's interval endpoints from the prepared search state.
	visitIntervals
		Explore each available interval on the selected side of a search node.

Mode-Specific Functions
	move
		Transfer the selected interval between nodes during stamp-folding search.
	restorePermutation
		Restore the selected interval's place in the permutation order after a crossing.
	updatePermutation
		Replace the selected interval with two intervals in the permutation order.

Initialization Functions
	doTheNeedful
		Generate stamp-folding or meander permutations at sequence index `n`.
	initializeState
		Prepare the initial crossing, interval lists, and permutation links.

Classes
	Interval
		Store one interval of the line between two adjacent leaves.
	IntervalEnds
		Store the first and last intervals of a linked list of intervals.
	IntervalEndsLeft
		Store the ends of a node's list of intervals to the left of the node's entry point.
	IntervalEndsRight
		Store the ends of a node's list of intervals to the right of the node's entry point.
	Node
		Store the intervals that the next leaf can cross from one node of the search.
	SettingsMode
		Select the family of foldings and the rule for representatives of a search.
	StateStampMeander
		Store the search graph, the search position, scratch fields, and the generated leaf orders.

Indices
	Side
		Restrict a side index to `left` or `right`.
	empty
		Mark an absent interval.
	here
		Select the interval to insert, remove, or move in `StateStampMeander.次interval`.
	left
		Select the left side in two-element lists and in `Node.intervals`.
	right
		Select the right side in two-element lists and in `Node.intervals`.
"""

from __future__ import annotations

from hunterMakesPy import oneIndexed
from itertools import repeat, starmap
from mapFolding import leafOrigin
from mapFolding.algorithms.iff import leaf_kBeforeLeaf_r吗
from typing import TYPE_CHECKING
import dataclasses

if TYPE_CHECKING:
	from mapFolding.theTypes import Folding, Leaf
	from typing import Literal, LiteralString

"""# DEVELOPMENT mode specific
- wind
- intervalWindStop
- intervalWindStopVisited
- sideWindStop
- end[left], end[right]
- interval首Permutation
- permutation[left], permutation[right]
"""

empty: int = 0
"""Mark an absent interval.

(AI generated docstring)

No interval uses index zero. The value `empty` therefore ends each linked list of intervals, and
both ends of an empty list are `empty`.
"""

type Side = Literal[0, 1]
"""Restrict a side index to `left` or `right`.

(AI generated docstring)
"""
left: Side = 0
"""Select the left side in two-element lists and in `Node.intervals`.

(AI generated docstring)
"""
right: Side = 1
"""Select the right side in two-element lists and in `Node.intervals`.

(AI generated docstring)
"""

here: int = 2
"""Select the interval to insert, remove, or move in `StateStampMeander.次interval`.

(AI generated docstring)

`StateStampMeander.次interval[left]` and `StateStampMeander.次interval[right]` hold the
neighbors of that interval.
"""

@dataclasses.dataclass(slots=True)
class Interval:
	"""Store one interval of the line between two adjacent leaves.

	(AI generated docstring)

	The search places the leaves as crossings of a line, so the leaves divide the line into
	intervals. Each interval belongs to two linked orders. The first order is a node's list of
	intervals that the next leaf can cross. The second order is the left-to-right order of all
	intervals on the line, from which `makeFolding` reads the pile order of the leaves.

	Attributes
	----------
	end : list[int]
		Leaf labels at the ends of the interval, indexed by `left` and `right`. The label zero
		marks the left end of the line, and the label `totalLeaves + 1` marks the right end.
	to : list[int]
		Indices of the neighboring intervals in a node's interval list, indexed by `left` and
		`right`. The value `empty` marks an end of the list.
	permutation : list[int]
		Indices of the neighboring intervals in the left-to-right order of the line, indexed by
		`left` and `right`. The value `empty` marks an end of the line.
	nodeAfter : int
		Index of the node from which the search continues after a leaf crosses this interval.
	"""

	end: list[int] = dataclasses.field(default_factory=list[int])
	to: list[int] = dataclasses.field(default_factory=list[int])
	permutation: list[int] = dataclasses.field(default_factory=list[int])
	nodeAfter: int = empty

	def __post_init__(self) -> None:
		"""Fill each empty endpoint and link list with `empty` at both side indices.

		(AI generated docstring)

		Each of `end`, `to`, and `permutation` that is empty receives the value `empty` at `left`
		and at `right`. A supplied nonempty list keeps its contents.
		"""
		# DEVELOPMENT The following statements are self-verifying and self-documenting, so don't mess
		# with them unless you make something self-verifying and self-documenting as well.
		if not self.end:
			self.end.extend([left, right])
			self.end[left] = empty
			self.end[right] = empty
		if not self.to:
			self.to.extend([left, right])
			self.to[left] = empty
			self.to[right] = empty
		if not self.permutation:
			self.permutation.extend([left, right])
			self.permutation[left] = empty
			self.permutation[right] = empty

@dataclasses.dataclass(slots=True)
class IntervalEnds:
	"""Store the first and last intervals of a linked list of intervals.

	(AI generated docstring)

	The intervals of the list link to each other through `Interval.to`. The first interval has no
	left neighbor, and the last interval has no right neighbor.

	Attributes
	----------
	首 : int
		Index of the first interval of the list, or `empty` for an empty list.
	Ω : int
		Index of the last interval of the list, or `empty` for an empty list.
	"""

	首: int = empty
	Ω: int = empty

@dataclasses.dataclass(slots=True)
class IntervalEndsLeft(IntervalEnds):
	"""Store the ends of a node's list of intervals to the left of the node's entry point.

	(AI generated docstring)

	The list runs from the outermost interval to the interval nearest the entry point. The
	properties `inside` and `stop` name those two ends independently of the side.

	See Also
	--------
	`IntervalEndsRight`
		Store the ends of the list on the right side.
	"""

	@property
	def inside(self) -> int:
		"""Obtain the interval of a left-side list that is nearest the node's entry point.

		(AI generated docstring)

		Returns
		-------
		intervalInside : int
			The stored endpoint `self.Ω`.
		"""
		return self.Ω

	@property
	def stop(self) -> int:
		"""Obtain the outermost interval of a left-side list.

		(AI generated docstring)

		Returns
		-------
		intervalStop : int
			The stored endpoint `self.首`.
		"""
		return self.首

@dataclasses.dataclass(slots=True)
class IntervalEndsRight(IntervalEnds):
	"""Store the ends of a node's list of intervals to the right of the node's entry point.

	(AI generated docstring)

	The list runs from the interval nearest the entry point to the outermost interval. The
	properties `inside` and `stop` name those two ends independently of the side.

	See Also
	--------
	`IntervalEndsLeft`
		Store the ends of the list on the left side.
	"""

	@property
	def inside(self) -> int:
		"""Obtain the interval of a right-side list that is nearest the node's entry point.

		(AI generated docstring)

		Returns
		-------
		intervalInside : int
			The stored endpoint `self.首`.
		"""
		return self.首

	@property
	def stop(self) -> int:
		"""Obtain the outermost interval of a right-side list.

		(AI generated docstring)

		Returns
		-------
		intervalStop : int
			The stored endpoint `self.Ω`.
		"""
		return self.Ω

@dataclasses.dataclass(slots=True)
class Node:
	"""Store the intervals that the next leaf can cross from one node of the search.

	(AI generated docstring)

	The curve enters a node at an entry point on the line. The entry point divides the intervals
	that the next leaf can cross into the intervals to its left and the intervals to its right.
	Each side has a linked list of intervals. A crossing through an interval of either list
	continues the search at the node that the interval names in `Interval.nodeAfter`.

	A crossing through `intervalWindStop` decreases the winding count `StateStampMeander.wind`,
	which most other crossings increase.

	Attributes
	----------
	intervalsLeft : IntervalEndsLeft
		Ends of the list of intervals to the left of the entry point.
	intervalsRight : IntervalEndsRight
		Ends of the list of intervals to the right of the entry point.
	intervals : dict[Side, IntervalEndsLeft | IntervalEndsRight]
		The lists `intervalsLeft` and `intervalsRight` by the side indices `left` and `right`.
	intervalWindStop : int
		Index of the interval whose crossing decreases the winding count, or `empty`.
	sideWindStop : Side
		Side of the list that contains `intervalWindStop`.
	"""

	intervalsLeft: IntervalEndsLeft = dataclasses.field(default_factory=IntervalEndsLeft)
	intervalsRight: IntervalEndsRight = dataclasses.field(default_factory=IntervalEndsRight)
	intervals: dict[Side, IntervalEndsLeft | IntervalEndsRight] = dataclasses.field(init=False)
	intervalWindStop: int = empty
	sideWindStop: Side = left

	def __post_init__(self) -> None:
		"""Expose both interval endpoint records through their side indices.

		(AI generated docstring)

		The dictionary `self.intervals` maps `left` to `self.intervalsLeft` and `right` to
		`self.intervalsRight`. The dictionary holds the same objects, so a change through either
		name appears through the other name.
		"""
		self.intervals = {left: self.intervalsLeft, right: self.intervalsRight}

@dataclasses.dataclass(slots=True)
class StateStampMeander:
	"""Store the search graph, the search position, scratch fields, and the generated leaf orders.

	(AI generated docstring)

	Leaf one divides the line into two intervals, and each later leaf `leaf` crosses one interval
	and splits it into the intervals `2 * leaf - 1` and `2 * leaf`. The same crossing makes the
	nodes `2 * leaf - 1` and `2 * leaf`. The search changes the records in `boxOfIntervals` and
	`boxOfNodes` in place and undoes the link changes after each branch. The functions `insert`,
	`remove`, `move`, `setIntervalEnds`, `updatePermutation`, and `restorePermutation` read their
	arguments from the scratch fields.

	Attributes
	----------
	totalLeaves : int
		Number of leaves that the search places.
	album : list[Folding]
		Completed foldings in the order that the search finds them.
	leaf : Leaf
		Leaf that the next crossing places. `initializeState` places leaf one.
	interval首Permutation : int
		Index of the first interval in the left-to-right order of the line.
	side : Side
		Side of the current node's interval lists that the search explores.
	wind : int
		Winding count. A crossing through the current node's `Node.intervalWindStop` decreases the
		count to no less than zero, and most other crossings increase the count by one.
	intervalsSource : IntervalEnds
		Interval list from which `move` removes an interval.
	intervalsTarget : IntervalEnds
		Interval list into which `move` inserts an interval.
	intervalWindStopVisited : bool
		`True` when `visitIntervals` has already crossed the winding stop of the current list.
	次node : int
		Index of the node from which the next leaf crosses.
	次nodeAfter : int
		Node index that `insert` assigns to `Interval.nodeAfter`.
	次interval : list[int]
		Interval that `insert`, `remove`, or `move` changes, at index `here`, and the neighbors for
		`insert`, at indices `left` and `right`.
	interval : list[IntervalEnds | IntervalEndsLeft | IntervalEndsRight]
		Interval list ends that `setIntervalEnds` copies to a node, indexed by `left` and `right`.
	end : list[int]
		Leaf labels that `insert` assigns to `Interval.end`, indexed by `left` and `right`.
	intervalEnds : IntervalEnds | IntervalEndsLeft | IntervalEndsRight
		Interval list that `insert` and `remove` change.
	boxOfIntervals : tuple[Interval, ...]
		Interval records by interval index. The record at index `empty` is not an interval.
	boxOfNodes : tuple[Node, ...]
		Node records by node index. The search starts at node zero.
	total : int
		Number of foldings in `album`.
	"""

	totalLeaves: int
	album: list[Folding] = dataclasses.field(default_factory=list[tuple[int, ...]])

	leaf: Leaf = 2
	interval首Permutation: int = empty
	side: Side = left
	wind: int = 0

	intervalsSource: IntervalEnds = dataclasses.field(default_factory=IntervalEnds)
	intervalsTarget: IntervalEnds = dataclasses.field(default_factory=IntervalEnds)
	intervalWindStopVisited: bool = False

	次node: int = 0
	次nodeAfter: int = empty

	次interval: list[int] = dataclasses.field(default_factory=list[int])
	interval: list[IntervalEnds | IntervalEndsLeft | IntervalEndsRight] = dataclasses.field(default_factory=list[IntervalEnds | IntervalEndsLeft | IntervalEndsRight])
	end: list[int] = dataclasses.field(default_factory=list[int])
	intervalEnds: IntervalEnds | IntervalEndsLeft | IntervalEndsRight = dataclasses.field(default_factory=IntervalEnds)

	boxOfIntervals: tuple[Interval, ...] = dataclasses.field(init=False)
	boxOfNodes: tuple[Node, ...] = dataclasses.field(init=False)

	@property
	def total(self) -> int:
		"""Obtain the number of foldings that the search has collected.

		(AI generated docstring)

		Returns
		-------
		totalFoldings : int
			Current length of `self.album`.
		"""
		return len(self.album)

	def __post_init__(self) -> None:
		"""Allocate interval and node records for the requested number of leaves.

		(AI generated docstring)

		Each of `self.boxOfIntervals` and `self.boxOfNodes` receives `2 * self.totalLeaves + 1`
		fresh records. Each empty scratch list receives entries for its side and selection indices.
		The records hold no links until `initializeState` places leaf one.
		"""
		totalDataStructures: int = 2 * self.totalLeaves + 1
		self.boxOfIntervals = tuple(starmap(Interval, repeat((), totalDataStructures)))
		self.boxOfNodes = tuple(starmap(Node, repeat((), totalDataStructures)))
		if not self.end:
			self.end.extend([left, right])
			self.end[left] = empty
			self.end[right] = empty
		if not self.interval:
			self.interval.extend([IntervalEndsLeft(), IntervalEndsRight()])
			self.interval[left] = IntervalEndsLeft()
			self.interval[right] = IntervalEndsRight()
		if not self.次interval:
			self.次interval.extend([left, right, here])
			self.次interval[left] = empty
			self.次interval[right] = empty
			self.次interval[here] = empty

def count(state: StateStampMeander, mode: SettingsMode)  -> StateStampMeander:
	"""Explore completions of a prepared stamp-folding or meander search state.

	(AI generated docstring)

	You can continue the search from the node `state.次node` by crossing each interval of the node
	with the leaf `state.leaf`. When every leaf has a place, `appendFoldings` adds the folding to
	`state.album`. For meanders, when no more leaves remain than the winding count `state.wind`,
	the search crosses only the node's `intervalWindStop`, which decreases the winding count.

	At leaf two, the search skips the intervals on the right side for semi-meanders, symmetric
	semi-meanders, stamp foldings without equivalence classes, and meanders with an odd number of
	leaves without equivalence classes. Except for symmetric semi-meanders, `appendFoldings` adds a
	reversed folding for each folding instead.

	Parameters
	----------
	state : StateStampMeander
		Initialized search graph and the crossing from which to continue.
	mode : SettingsMode
		Family, winding restrictions, and representative-selection rules.

	Returns
	-------
	state : StateStampMeander
		`state`, with the completed foldings appended to `state.album`. The search also changes the
		scratch fields of `state`.
	"""
	if state.totalLeaves < state.leaf:
		appendFoldings(state, mode)
	elif mode.meanders and ((state.totalLeaves - state.leaf) <= state.wind):
		state.side = state.boxOfNodes[state.次node].sideWindStop
		state.次interval[here] = state.boxOfNodes[state.次node].intervalWindStop
		state.intervalWindStopVisited = False
		cross(state, mode=mode)
	else:
		state.side = left
		leaf: Leaf = state.leaf
		次node: int = state.次node
		wind: int = state.wind
		visitIntervals(state, mode)

		if (not (mode.symmetricSemiMeanders and leaf == 2)
			and not (mode.semiMeanders and leaf == 2)
			and not (mode.folds and leaf == 2 and not mode.equivalenceClasses)
			and not (mode.meanders and leaf == 2 and not mode.equivalenceClasses and state.totalLeaves % 2)
		):
			state.side = right
			state.leaf = leaf
			state.次node = 次node
			state.wind = wind
			visitIntervals(state, mode)
	return state

def visitIntervals(state: StateStampMeander, mode: SettingsMode) -> None:
	"""Explore each available interval on the selected side of a search node.

	(AI generated docstring)

	You can cross each interval of the list `state.side` of the node `state.次node`, from the
	first interval of the list to the last. Before each crossing, `state` receives the starting
	leaf, node, winding count, and side again. `state.intervalWindStopVisited` is `True` when an
	earlier interval of the list was the node's `intervalWindStop`. For stamp foldings at winding
	count zero, the outermost interval of the list counts as a winding stop as well. Completed
	leaf orders accumulate in `state.album` during the search.

	Parameters
	----------
	state : StateStampMeander
		Search state with `state.次node` and `state.side` selecting an interval list.
	mode : SettingsMode
		Family and representative-selection rules applied to each branch.
	"""
	leaf: Leaf = state.leaf
	次node: int = state.次node
	wind: int = state.wind
	side: Side = state.side
	node: Node = state.boxOfNodes[次node]
	intervalsSide: IntervalEndsLeft | IntervalEndsRight = node.intervals[side]
	次interval: int = intervalsSide.首
	intervalWindStopVisited: bool = False

	while 次interval:
		次intervalRight: int = state.boxOfIntervals[次interval].to[right]
		state.leaf = leaf
		state.次node = 次node
		state.wind = wind
		state.side = side
		state.次interval[here] = 次interval
		state.intervalWindStopVisited = intervalWindStopVisited
		cross(state, mode=mode)
		intervalWindStopVisited = intervalWindStopVisited or (次interval == node.intervalWindStop)
		if mode.folds and (wind == 0):
			intervalWindStopVisited = intervalWindStopVisited or (次interval == intervalsSide.stop)
		次interval = 次intervalRight

def cross(state: StateStampMeander, mode: SettingsMode) -> None:
	"""Explore a crossing through the selected interval and undo its graph changes.

	(AI generated docstring)

	You can place the leaf `state.leaf` in the interval `state.次interval[here]` of the node
	`state.次node` and search every completion of that placement. The leaf splits the interval
	into the intervals `2 * state.leaf - 1` and `2 * state.leaf`, and the curve divides the node's
	interval lists between the new nodes `2 * state.leaf - 1` and `2 * state.leaf`. The new
	intervals join the node after the crossed interval, and the search continues from that node
	with an updated winding count. For stamp foldings at winding count zero, a crossing through
	the outermost interval of a list also moves outermost intervals between the node and the next
	node, and the winding count does not change.

	After the search of the completions, the interval links, the permutation links, and the
	winding stop of the next node return to their former values. Completed leaf orders remain in
	`state.album`, and the scratch fields of `state` keep their changed values.

	Parameters
	----------
	state : StateStampMeander
		Search state with the node, side, selected interval, and winding status prepared.
	mode : SettingsMode
		Family rules governing the crossing and subsequent search.
	"""
	wind: int = state.wind
	次interval: int = state.次interval[here]

	node: Node = state.boxOfNodes[state.次node]
	interval: Interval = state.boxOfIntervals[次interval]
	次intervalRight: int = interval.to[right]
	次intervalLeft: int = interval.to[left]
	次nodeAfter: int = interval.nodeAfter
	nodeAfter: Node = state.boxOfNodes[次nodeAfter]
	intervalWindStopΩ: int = nodeAfter.intervalWindStop
	sideWindStopΩ: Side = nodeAfter.sideWindStop

	次nodeLeft: int = 2 * state.leaf - 1
	次nodeRight: int = 2 * state.leaf

	nodeLeft: Node = state.boxOfNodes[次nodeLeft]
	nodeRight: Node = state.boxOfNodes[次nodeRight]

	nodeLeft.intervalWindStop = empty
	nodeLeft.sideWindStop = left
	nodeRight.intervalWindStop = empty
	nodeRight.sideWindStop = left

	if state.side == left:
		if mode.folds and (wind == 0) and (次interval == node.intervals[state.side].stop):
			if nodeAfter.intervals[state.side].首:
				state.interval[state.side].首 = empty
				state.interval[state.side].Ω = empty
				state.interval[state.side ^ 1].首 = nodeAfter.intervals[state.side].首
				state.interval[state.side ^ 1].Ω = nodeAfter.intervals[state.side].Ω
				setIntervalEnds(state, nodeAfter)
			state.次interval[here] = node.intervals[state.side ^ 1].stop  # pyrefly: ignore[bad-index]
			state.intervalsSource = node.intervals[state.side ^ 1]  # pyrefly: ignore[bad-index]
			state.intervalsTarget = nodeAfter.intervals[state.side ^ 1]  # pyrefly: ignore[bad-index]
			state.次interval[state.side] = nodeAfter.intervals[state.side ^ 1].stop  # pyrefly: ignore[bad-index]
			state.次interval[state.side ^ 1] = empty
			state.次nodeAfter = 次nodeLeft
			move(state)
		elif node.intervalWindStop == 次interval:
			if mode.meanders and wind == 0:
				nodeAfter.intervalWindStop = 次nodeLeft
				nodeAfter.sideWindStop = state.side
		# DEVELOPMENT Note the difference from side = right. But, the `or` test may be an unreachable test for the second side.
		elif state.intervalWindStopVisited or node.sideWindStop == state.side ^ 1:
			nodeAfter.intervalWindStop = 次nodeLeft
			nodeAfter.sideWindStop = state.side
			nodeLeft.intervalWindStop = node.intervalWindStop
			nodeLeft.sideWindStop = node.sideWindStop
		else:
			nodeAfter.intervalWindStop = 次nodeRight
			nodeAfter.sideWindStop = state.side ^ 1  # pyrefly: ignore[bad-assignment]
			nodeRight.intervalWindStop = node.intervalWindStop
			nodeRight.sideWindStop = state.side ^ 1  # pyrefly: ignore[bad-assignment]
		state.interval[state.side].首 = node.intervals[state.side].stop
		state.interval[state.side].Ω = 次intervalLeft
		state.interval[state.side ^ 1].首 = node.intervals[state.side ^ 1].inside  # pyrefly: ignore[bad-index]
		state.interval[state.side ^ 1].Ω = node.intervals[state.side ^ 1].stop  # pyrefly: ignore[bad-index]
		setIntervalEnds(state, nodeLeft)
		state.interval[state.side].首 = empty
		state.interval[state.side].Ω = empty
		state.interval[state.side ^ 1].首 = 次intervalRight
		state.interval[state.side ^ 1].Ω = node.intervals[state.side].inside
		setIntervalEnds(state, nodeRight)
	else:
		if mode.folds and (wind == 0) and (次interval == node.intervals[state.side].stop):
			if nodeAfter.intervals[state.side].首:
				state.interval[state.side ^ 1].首 = nodeAfter.intervals[state.side].首
				state.interval[state.side ^ 1].Ω = nodeAfter.intervals[state.side].Ω
				state.interval[state.side].首 = empty
				state.interval[state.side].Ω = empty
				setIntervalEnds(state, nodeAfter)
			state.次interval[here] = node.intervals[state.side ^ 1].stop  # pyrefly: ignore[bad-index]
			state.intervalsSource = node.intervals[state.side ^ 1]  # pyrefly: ignore[bad-index]
			state.intervalsTarget = nodeAfter.intervals[state.side ^ 1]  # pyrefly: ignore[bad-index]
			state.次interval[state.side ^ 1] = empty
			state.次interval[state.side] = nodeAfter.intervals[state.side ^ 1].stop  # pyrefly: ignore[bad-index]
			state.次nodeAfter = 次nodeRight
			move(state)
		elif node.intervalWindStop == 次interval:
			if mode.meanders and wind == 0:
				nodeAfter.intervalWindStop = 次nodeRight
				nodeAfter.sideWindStop = state.side
		elif state.intervalWindStopVisited:
			nodeAfter.intervalWindStop = 次nodeLeft
			nodeAfter.sideWindStop = state.side ^ 1  # pyrefly: ignore[bad-assignment]
			nodeLeft.intervalWindStop = node.intervalWindStop
			nodeLeft.sideWindStop = state.side ^ 1  # pyrefly: ignore[bad-assignment]
		else:
			nodeAfter.intervalWindStop = 次nodeRight
			nodeAfter.sideWindStop = state.side
			nodeRight.intervalWindStop = node.intervalWindStop
			nodeRight.sideWindStop = node.sideWindStop  # Not true: ... = side ^ 1

		state.interval[state.side ^ 1].首 = node.intervals[state.side].inside
		state.interval[state.side ^ 1].Ω = 次intervalLeft
		state.interval[state.side].首 = empty
		state.interval[state.side].Ω = empty
		setIntervalEnds(state, nodeLeft)
		state.interval[state.side ^ 1].首 = node.intervals[state.side ^ 1].stop  # pyrefly: ignore[bad-index]
		state.interval[state.side ^ 1].Ω = node.intervals[state.side ^ 1].inside  # pyrefly: ignore[bad-index]
		state.interval[state.side].首 = 次intervalRight
		state.interval[state.side].Ω = node.intervals[state.side].stop
		setIntervalEnds(state, nodeRight)

	side = left
	state.intervalEnds = nodeAfter.intervals[side]
	state.次interval[here] = 次nodeLeft
	state.end[side] = interval.end[side]
	state.end[side ^ 1] = state.leaf
	state.次interval[side] = nodeAfter.intervals[side].Ω  # not IntervalEnds.stop
	state.次interval[side ^ 1] = empty
	state.次nodeAfter = 次nodeLeft
	insert(state)

	side = right
	state.intervalEnds = nodeAfter.intervals[side]
	state.次interval[here] = 次nodeRight
	state.end[side ^ 1] = state.leaf
	state.end[side] = interval.end[side]
	state.次interval[side ^ 1] = empty
	state.次interval[side] = nodeAfter.intervals[side].首  # not IntervalEnds.stop
	state.次nodeAfter = 次nodeRight
	insert(state)

	if 次intervalRight:
		state.boxOfIntervals[次intervalRight].to[left] = empty
	if 次intervalLeft:
		state.boxOfIntervals[次intervalLeft].to[right] = empty

	state.次interval[here] = 次interval
	updatePermutation(state)

	state.leaf += 1
	state.次node = 次nodeAfter
	if mode.folds and (wind == 0) and (次interval in {node.intervalsRight.stop, node.intervalsLeft.stop}):
		pass
	elif node.intervalWindStop == 次interval:
		state.wind = max(0, wind - 1)
	else:
		state.wind = wind + 1
	count(state, mode)

	state.次interval[here] = 次interval
	restorePermutation(state)

	if 次intervalRight:
		state.boxOfIntervals[次intervalRight].to[left] = 次interval
	if 次intervalLeft:
		state.boxOfIntervals[次intervalLeft].to[right] = 次interval

	state.side = left
	state.intervalEnds = nodeAfter.intervals[state.side]
	state.次interval[here] = 次nodeLeft
	remove(state)

	state.side = right
	state.intervalEnds = nodeAfter.intervals[state.side]
	state.次interval[here] = 次nodeRight
	remove(state)

	nodeAfter.intervalWindStop = intervalWindStopΩ
	nodeAfter.sideWindStop = sideWindStopΩ

	if mode.folds and (wind == 0):
		state.次nodeAfter = 次nodeAfter
		for side in (left, right):
			if 次interval == node.intervals[side].stop:
				state.次interval[here] = nodeAfter.intervals[side ^ 1].stop  # pyrefly: ignore[bad-index]
				state.intervalsSource = nodeAfter.intervals[side ^ 1]  # pyrefly: ignore[bad-index]
				state.intervalsTarget = node.intervals[side ^ 1]  # pyrefly: ignore[bad-index]
				state.次interval[side] = node.intervals[side ^ 1].stop  # pyrefly: ignore[bad-index]
				state.次interval[side ^ 1] = empty
				move(state)

def insert(state: StateStampMeander) -> None:
	"""Insert a configured interval into a node's interval list.

	(AI generated docstring)

	You can link the interval `state.次interval[here]` between the neighbors
	`state.次interval[left]` and `state.次interval[right]` in the list `state.intervalEnds`. A
	neighbor that is `empty` makes the interval the first or the last interval of the list. The
	interval also receives the leaf labels `state.end` and the node index `state.次nodeAfter`.

	Parameters
	----------
	state : StateStampMeander
		Search state with `state.次interval[here]`, both neighbors, and endpoint data prepared.
	"""
	side = left
	if state.次interval[side]:
		state.boxOfIntervals[state.次interval[side]].to[side ^ 1] = state.次interval[here]
	else:
		state.intervalEnds.首 = state.次interval[here]

	side = right
	if state.次interval[side]:
		state.boxOfIntervals[state.次interval[side]].to[side ^ 1] = state.次interval[here]
	else:
		state.intervalEnds.Ω = state.次interval[here]

	state.boxOfIntervals[state.次interval[here]].end[left] = state.end[left]
	state.boxOfIntervals[state.次interval[here]].end[right] = state.end[right]
	state.boxOfIntervals[state.次interval[here]].to[left] = state.次interval[left]
	state.boxOfIntervals[state.次interval[here]].to[right] = state.次interval[right]
	state.boxOfIntervals[state.次interval[here]].nodeAfter = state.次nodeAfter

def remove(state: StateStampMeander) -> None:
	"""Remove a boundary interval from a node's accessible intervals.

	(AI generated docstring)

	You can unlink the interval `state.次interval[here]` from the list `state.intervalEnds`. The
	interval must be the first or the last interval of the list: the neighbor of the interval
	loses its link to the interval, and no link joins the neighbors on the two sides. The
	interval keeps its own links and leaf labels.

	Parameters
	----------
	state : StateStampMeander
		Search state selecting an interval with `state.次interval[here]` and its node's
		endpoint record with `state.intervalEnds`.
	"""
	side = left
	if state.boxOfIntervals[state.次interval[here]].to[side]:
		state.boxOfIntervals[state.boxOfIntervals[state.次interval[here]].to[side]].to[side ^ 1] = empty
	else:
		state.intervalEnds.首 = state.boxOfIntervals[state.次interval[here]].to[side ^ 1]

	side = right
	if state.boxOfIntervals[state.次interval[here]].to[side]:
		state.boxOfIntervals[state.boxOfIntervals[state.次interval[here]].to[side]].to[side ^ 1] = empty
	else:
		state.intervalEnds.Ω = state.boxOfIntervals[state.次interval[here]].to[side ^ 1]

def setIntervalEnds(state: StateStampMeander, node: Node) -> None:
	"""Assign a node's interval endpoints from the prepared search state.

	(AI generated docstring)

	You can replace both interval lists of `node` with the list ends in `state.interval`. A side
	receives an empty list when either prepared end of that side is `empty`.

	Parameters
	----------
	state : StateStampMeander
		Search state containing prepared endpoint pairs in `state.interval`.
	node : Node
		Node whose interval endpoint records receive the prepared values.
	"""
	for side in (left, right):
		if not state.interval[side].首 or not state.interval[side].Ω:
			node.intervals[side].首 = empty
			node.intervals[side].Ω = empty
		else:
			node.intervals[side].首 = state.interval[side].首
			node.intervals[side].Ω = state.interval[side].Ω

def makeFolding(state: StateStampMeander) -> Folding:
	"""Make the folding that the linked intervals of a completed search state encode.

	(AI generated docstring)

	You can read the pile order of the leaves from the left-to-right order of the intervals. Each
	interval except the last one ends at a leaf on its right side, so the right ends of the first
	`state.totalLeaves` intervals list the leaves in pile order.

	Parameters
	----------
	state : StateStampMeander
		Completed search state with `state.totalLeaves` leaves.

	Returns
	-------
	folding : Folding
		Leaf labels by pile position. The labels run from one to `state.totalLeaves`.
	"""
	diagram: list[Leaf] = []
	次interval: int = state.interval首Permutation
	while len(diagram) < state.totalLeaves:
		diagram.append(state.boxOfIntervals[次interval].end[right])
		次interval = state.boxOfIntervals[次interval].permutation[right]
	return tuple(diagram)

def foldingCanonical吗(folding: Folding) -> bool:
	"""Test whether `folding` represents its equivalence class.

	(AI generated docstring)

	The representative has the first leaf before the last leaf. The representative is also no greater,
	in lexicographic order, than the folding with the opposite pile order and the opposite leaf order.

	Parameters
	----------
	folding : Folding
		Complete folding with at least one leaf, whose leaf labels run from one to `len(folding)`.

	Returns
	-------
	isCanonical : bool
		`True` when `folding` is the representative.
	"""
	totalLeaves: int = len(folding)
	return (leaf_kBeforeLeaf_r吗(leafOrigin + oneIndexed, totalLeaves, folding)
		and folding <= tuple(map((totalLeaves + 1).__sub__, reversed(folding))))

def appendFoldings(state: StateStampMeander, mode: SettingsMode) -> None:
	"""Append completed foldings to the album under the selected family and symmetry rules.

	(AI generated docstring)

	You can add the folding that `state` encodes to `state.album` in the form that the family
	requires. With equivalence classes, `state.album` receives the folding only when
	`foldingCanonical吗` selects the folding as the representative of its class. Without
	equivalence classes, `state.album` receives the folding. For stamp foldings, semi-meanders,
	and meanders with an odd number of leaves, `state.album` also receives the reversed folding
	when the folding has at least two leaves, because the search for these families makes only one
	folding of each reversed pair.

	The search for semi-meanders omits the fixed first leaf. Each label of a semi-meander therefore
	increases by one, and leaf one precedes the folding and the reversed folding.

	Parameters
	----------
	state : StateStampMeander
		Completed search state whose interval links encode a folding of `state.totalLeaves` leaves.
	mode : SettingsMode
		Family and representative-selection rules for the foldings.
	"""
	folding: Folding = makeFolding(state)

	if mode.equivalenceClasses:
		if foldingCanonical吗(folding):
			state.album.append(folding)
	else:
		if 2 <= len(folding) and (mode.folds or (mode.meanders and state.totalLeaves % 2)):
			state.album.append(tuple(reversed(folding)))
		elif mode.semiMeanders:
			folding = tuple(map(oneIndexed.__add__, folding))
			if 2 <= len(folding):
				state.album.append((leafOrigin + oneIndexed, *reversed(folding)))
			folding = (leafOrigin + oneIndexed, *folding)
		state.album.append(folding)

#================== Mode-specific functions ================================================================

# Only `folds`.
def move(state: StateStampMeander) -> None:
	"""Transfer the selected interval between nodes during stamp-folding search.

	(AI generated docstring)

	You can remove the interval `state.次interval[here]` from the list `state.intervalsSource`
	and insert the interval into the list `state.intervalsTarget` between the neighbors
	`state.次interval[left]` and `state.次interval[right]`. The interval keeps its leaf labels,
	and its `nodeAfter` becomes `state.次nodeAfter`.

	Parameters
	----------
	state : StateStampMeander
		Search state with source, target, selected interval, and insertion links prepared.
	"""
	state.intervalEnds = state.intervalsSource
	remove(state)
	state.intervalEnds = state.intervalsTarget
	state.end[left] = state.boxOfIntervals[state.次interval[here]].end[left]
	state.end[right] = state.boxOfIntervals[state.次interval[here]].end[right]
	insert(state)

def restorePermutation(state: StateStampMeander) -> None:
	"""Restore the selected interval's place in the permutation order after a crossing.

	(AI generated docstring)

	You can return the interval `state.次interval[here]` to the left-to-right order of the line in
	place of the two intervals that `updatePermutation` put there. The `permutation` links of the
	interval still name its former neighbors, and those neighbors link to the interval again. When
	the interval has no left neighbor, `state.interval首Permutation` becomes the interval.

	Parameters
	----------
	state : StateStampMeander
		Search state selecting the original interval with its saved permutation links.
	"""
	次intervalLeft: int = state.boxOfIntervals[state.次interval[here]].permutation[left]
	次intervalRight: int = state.boxOfIntervals[state.次interval[here]].permutation[right]

	if 次intervalLeft:
		state.boxOfIntervals[次intervalLeft].permutation[right] = state.次interval[here]
	else:
		state.interval首Permutation = state.次interval[here]

	if 次intervalRight:
		state.boxOfIntervals[次intervalRight].permutation[left] = state.次interval[here]

def updatePermutation(state: StateStampMeander) -> None:
	"""Replace the selected interval with two intervals in the permutation order.

	(AI generated docstring)

	You can put the intervals `2 * state.leaf - 1` and `2 * state.leaf`, in that order, in place
	of the interval `state.次interval[here]` in the left-to-right order of the line. The original
	interval keeps its `permutation` links, so `restorePermutation` can return the interval to its
	place.

	Parameters
	----------
	state : StateStampMeander
		Search state with the selected interval and next leaf prepared.
	"""
	次permutationLeft: int = state.boxOfIntervals[state.次interval[here]].permutation[left]
	次permutationRight: int = state.boxOfIntervals[state.次interval[here]].permutation[right]
	次intervalLeft: int = 2 * state.leaf - 1
	次intervalRight: int = 2 * state.leaf

	state.boxOfIntervals[次intervalLeft].permutation[left] = 次permutationLeft
	state.boxOfIntervals[次intervalLeft].permutation[right] = 次intervalRight
	state.boxOfIntervals[次intervalRight].permutation[left] = 次intervalLeft
	state.boxOfIntervals[次intervalRight].permutation[right] = 次permutationRight

	if 次permutationLeft:
		state.boxOfIntervals[次permutationLeft].permutation[right] = 次intervalLeft
	else:
		state.interval首Permutation = 次intervalLeft

	if 次permutationRight:
		state.boxOfIntervals[次permutationRight].permutation[left] = 次intervalRight

#================== Initialize ====================================================================

def initializeState(state: StateStampMeander) -> None:
	"""Prepare the initial crossing, interval lists, and permutation links.

	(AI generated docstring)

	You can place leaf one on the line and prepare the starting node, node zero. Leaf one divides
	the line into interval 1, between the left end label zero and leaf one, and interval 2,
	between leaf one and the right end label `state.totalLeaves + 1`. Node zero offers interval 1
	on its left side and interval 2 on its right side, and interval 2 is the winding stop of node
	zero. The left-to-right order of the line starts with interval 1.

	Parameters
	----------
	state : StateStampMeander
		Freshly allocated search state for at least one crossing.
	"""
	state.boxOfNodes[0].intervalWindStop = 2
	state.boxOfNodes[0].sideWindStop = right

	state.intervalEnds = state.boxOfNodes[0].intervalsLeft
	state.次interval[here] = 1
	state.end[left] = 0
	state.end[right] = 1
	state.次nodeAfter = 2
	insert(state)

	state.intervalEnds = state.boxOfNodes[0].intervalsRight
	state.次interval[here] = 2
	state.end[left] = 1
	state.end[right] = state.totalLeaves + 1
	state.次nodeAfter = 1
	insert(state)

	state.interval首Permutation = 1
	state.boxOfIntervals[1].permutation[left] = empty
	state.boxOfIntervals[1].permutation[right] = 2
	state.boxOfIntervals[2].permutation[left] = 1
	state.boxOfIntervals[2].permutation[right] = empty

@dataclasses.dataclass(frozen=True, slots=True)
class SettingsMode:
	"""Select the family of foldings and the rule for representatives of a search.

	(AI generated docstring)

	A search needs exactly one of `folds`, `meanders`, `semiMeanders`, and `symmetricSemiMeanders`.
	`equivalenceClasses` applies only with `folds` or `meanders`.

	See Also
	--------
	`doTheNeedful`
		Select the settings for a canonical family name, and run the search.

	Attributes
	----------
	equivalenceClasses : bool
		Keep only the folding that `foldingCanonical吗` selects from each equivalence class.
	folds : bool
		Generate stamp foldings.
	meanders : bool
		Generate open meanders.
	semiMeanders : bool
		Generate semi-meanders.
	symmetricSemiMeanders : bool
		Generate symmetric semi-meanders.
	"""

	equivalenceClasses: bool = False
	folds: bool = False
	meanders: bool = False
	semiMeanders: bool = False
	symmetricSemiMeanders: bool = False

def doTheNeedful(n: int, kind: LiteralString) -> list[Folding]:
	"""Generate stamp-folding or meander permutations at sequence index `n`.

	(AI generated docstring)

	You can obtain every folding of a canonical family with `n` leaves. The search follows the
	permutation construction of Sawada and Li [1], and each call starts a new search state. For
	`'semi'`, the search places one fewer leaf than `n`, and `appendFoldings` adds the fixed first
	leaf. For `'stamps blank'` and `'meander shapes'`, the album keeps one representative of each
	equivalence class [1]. `mapFolding.basecamp.enumerateSequences` resolves the aliases of a family
	and can save the album, so `doTheNeedful` checks neither `n` nor `kind`.

	Parameters
	----------
	n : int
		Sequence index in the domain documented by the public entry point.
	kind : LiteralString
		Canonical family name. Supported values are `'stamps'`, `'stamps blank'`, `'meanders'`,
		`'meander shapes'`, `'semi'`, and `'semi-meanders symmetric'`. OEIS identifiers and
		alternative family spellings must be resolved before this call.

	Returns
	-------
	album : list[Folding]
		Foldings in the order that the search finds them. Each folding lists `n` leaf labels by pile
		position.

	See Also
	--------
	`mapFolding.basecamp.enumerateSequences`
		Resolve family aliases and optionally save the generated permutations.

	Examples
	--------
	`mapFolding.basecamp.enumerateSequences` resolves `kind` and then runs the search.

		```python
		album: list[Folding] = doTheNeedful(n, kind)
		```

	References
	----------
	[1] Sawada, J., and Li, R. (2012). Stamp Foldings, Semi-Meanders, and Open Meanders:
		Fast Generation Algorithms. The Electronic Journal of Combinatorics, 19(2), P43.
		https://www.combinatorics.org/ojs/index.php/eljc/article/view/v19i2p43
	"""
	mode: SettingsMode = SettingsMode(
		equivalenceClasses=kind in {'stamps blank', 'meander shapes'},
		folds=kind in {'stamps', 'stamps blank'},
		meanders=kind in {'meanders', 'meander shapes'},
		semiMeanders=kind == 'semi',
		symmetricSemiMeanders=kind == 'semi-meanders symmetric',
	)
	totalLeaves: int = n - mode.semiMeanders
	state: StateStampMeander = StateStampMeander(totalLeaves)
	if totalLeaves == 0:
		appendFoldings(state, mode)
	else:
		initializeState(state)
		state = count(state, mode)
	return state.album
