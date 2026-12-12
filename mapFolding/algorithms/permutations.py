"""Generate stamp-folding and meander permutations with linked interval search.

(AI generated docstring)

You can obtain leaf orders for the canonical families accepted by `doTheNeedful`.
The search retains every generated permutation in memory and supports representative
selection through `SettingsMode`.

Contents
--------
Search Functions
    appendFoldings
        Append completed foldings under the selected family rules.
    count
        Explore completions of a prepared search state.
    cross
        Explore one crossing and restore the interval links afterward.
    foldingCanonical吗
        Test whether a folding represents its equivalence class.
    insert
        Insert a configured interval into a node's interval list.
    makeFolding
        Make the folding that a completed search state encodes.
    remove
        Remove a boundary interval from a node's accessible intervals.
    setIntervalEnds
        Assign a node's interval endpoints from the state.
    visitIntervals
        Explore the available intervals on one side of a node.

Mode-Specific Functions
    move
        Transfer an interval between nodes during stamp-folding search.
    restorePermutation
        Restore an interval's place in the permutation order after a crossing.
    updatePermutation
        Replace one interval with two in the permutation order.

Initialization Functions
    doTheNeedful
        Prepare and run a search for a canonical family.
    initializeState
        Set the initial intervals and permutation links.

Classes
    Interval
        Store crossing endpoints, neighboring intervals, and permutation links.
    IntervalEnds
        Store the first and last indices of an interval list.
    IntervalEndsLeft
        Interpret interval endpoints for the left side.
    IntervalEndsRight
        Interpret interval endpoints for the right side.
    Node
        Store the interval lists and winding stop at a search node.
    SettingsMode
        Select the family and equivalence-class rules for a search.
    StateStampMeander
        Store the search graph, scratch fields, and generated leaf orders.

Indices
    Side
        Type restricting a side index to zero or one.
    empty
        Sentinel index for an absent interval.
    here
        Index of the selected interval in `state.次interval`.
    left
        Index of the left side in interval records.
    right
        Index of the right side in interval records.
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

type Side = Literal[0, 1]
left: Side = 0
right: Side = 1

here: int = 2

@dataclasses.dataclass(slots=True)
class Interval:
    end: list[int] = dataclasses.field(default_factory=list[int])
    to: list[int] = dataclasses.field(default_factory=list[int])
    permutation: list[int] = dataclasses.field(default_factory=list[int])
    nodeAfter: int = empty

    def __post_init__(self) -> None:
        """Initialize empty endpoint and link lists with two absent-interval entries.

        (AI generated docstring)

        Interval Initialization
        -----------------------
        Empty `end`, `to`, and `permutation` lists receive entries for both side indices.
        Supplied nonempty lists retain their contents.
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
    首: int = empty
    Ω: int = empty

@dataclasses.dataclass(slots=True)
class IntervalEndsLeft(IntervalEnds):
    @property
    def inside(self) -> int:
        """Obtain the inner endpoint index of a left-side interval list.

        (AI generated docstring)

        Returns
        -------
        intervalInside : int
            The stored endpoint `self.Ω`.
        """
        return self.Ω

    @property
    def stop(self) -> int:
        """Obtain the stopping endpoint index of a left-side interval list.

        (AI generated docstring)

        Returns
        -------
        intervalStop : int
            The stored endpoint `self.首`.
        """
        return self.首

@dataclasses.dataclass(slots=True)
class IntervalEndsRight(IntervalEnds):
    @property
    def inside(self) -> int:
        """Obtain the inner endpoint index of a right-side interval list.

        (AI generated docstring)

        Returns
        -------
        intervalInside : int
            The stored endpoint `self.首`.
        """
        return self.首

    @property
    def stop(self) -> int:
        """Obtain the stopping endpoint index of a right-side interval list.

        (AI generated docstring)

        Returns
        -------
        intervalStop : int
            The stored endpoint `self.Ω`.
        """
        return self.Ω

@dataclasses.dataclass(slots=True)
class Node:
    intervalsLeft: IntervalEndsLeft = dataclasses.field(default_factory=IntervalEndsLeft)
    intervalsRight: IntervalEndsRight = dataclasses.field(default_factory=IntervalEndsRight)
    intervals: dict[Side, IntervalEndsLeft | IntervalEndsRight] = dataclasses.field(init=False)
    intervalWindStop: int = empty
    sideWindStop: Side = left

    def __post_init__(self) -> None:
        """Expose both interval endpoint records through their side indices.

        (AI generated docstring)

        Node Initialization
        -------------------
        `self.intervals` references `self.intervalsLeft` and `self.intervalsRight` at the
        corresponding side keys. The endpoint records are shared with those attributes.
        """
        self.intervals = {left: self.intervalsLeft, right: self.intervalsRight}

@dataclasses.dataclass(slots=True)
class StateStampMeander:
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
        """Obtain the number of foldings collected by the search.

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

        State Initialization
        --------------------
        `self.boxOfIntervals` and `self.boxOfNodes` each receive `2 * self.totalLeaves + 1` fresh records.
        Empty scratch lists receive entries for the required side and selection indices.
        The initial crossing links are prepared separately by `initializeState`.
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

    Parameters
    ----------
    state : StateStampMeander
        Initialized search graph and the crossing from which to continue.
    mode : SettingsMode
        Family, winding restrictions, and representative-selection rules.

    Returns
    -------
    state : StateStampMeander
        The same state with completed leaf orders appended to `state.album`.
        Search scratch fields are updated in place.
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

    Input Mutation
    --------------
    `state` receives each branch's crossing selection and winding-stop status. Completed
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

    Input Mutation
    --------------
    Interval and permutation links change during the branch and are restored afterward.
    Completed leaf orders remain in `state.album`, and scratch fields remain changed.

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
            state.次interval[here] = node.intervals[state.side ^ 1].stop
            state.intervalsSource = node.intervals[state.side ^ 1]
            state.intervalsTarget = nodeAfter.intervals[state.side ^ 1]
            state.次interval[state.side] = nodeAfter.intervals[state.side ^ 1].stop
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
            nodeAfter.sideWindStop = state.side ^ 1
            nodeRight.intervalWindStop = node.intervalWindStop
            nodeRight.sideWindStop = state.side ^ 1
        state.interval[state.side].首 = node.intervals[state.side].stop
        state.interval[state.side].Ω = 次intervalLeft
        state.interval[state.side ^ 1].首 = node.intervals[state.side ^ 1].inside
        state.interval[state.side ^ 1].Ω = node.intervals[state.side ^ 1].stop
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
            state.次interval[here] = node.intervals[state.side ^ 1].stop
            state.intervalsSource = node.intervals[state.side ^ 1]
            state.intervalsTarget = nodeAfter.intervals[state.side ^ 1]
            state.次interval[state.side ^ 1] = empty
            state.次interval[state.side] = nodeAfter.intervals[state.side ^ 1].stop
            state.次nodeAfter = 次nodeRight
            move(state)
        elif node.intervalWindStop == 次interval:
            if mode.meanders and wind == 0:
                nodeAfter.intervalWindStop = 次nodeRight
                nodeAfter.sideWindStop = state.side
        elif state.intervalWindStopVisited:
            nodeAfter.intervalWindStop = 次nodeLeft
            nodeAfter.sideWindStop = state.side ^ 1
            nodeLeft.intervalWindStop = node.intervalWindStop
            nodeLeft.sideWindStop = state.side ^ 1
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
        state.interval[state.side ^ 1].首 = node.intervals[state.side ^ 1].stop
        state.interval[state.side ^ 1].Ω = node.intervals[state.side ^ 1].inside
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
                state.次interval[here] = nodeAfter.intervals[side ^ 1].stop
                state.intervalsSource = nodeAfter.intervals[side ^ 1]
                state.intervalsTarget = node.intervals[side ^ 1]
                state.次interval[side] = node.intervals[side ^ 1].stop
                state.次interval[side ^ 1] = empty
                move(state)

def insert(state: StateStampMeander) -> None:
    """Insert a configured interval into a node's interval list.

    (AI generated docstring)

    Input Mutation
    --------------
    The selected interval receives `state.end`, its neighboring links, and `state.次nodeAfter`.
    Neighboring intervals or `state.intervalEnds` receive the links to the inserted interval.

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

    Input Mutation
    --------------
    Neighboring links and `state.intervalEnds` are updated to exclude the selected interval.
    The selected interval's stored data remains available for later restoration.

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

    Input Mutation
    --------------
    Both endpoint pairs in `node.intervals` are replaced. A pair becomes empty when either
    prepared endpoint is empty.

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

    Parameters
    ----------
    state : StateStampMeander
        Completed search state with `state.totalLeaves` leaves.

    Returns
    -------
    folding : Folding
        Leaf labels by pile position. The first label is one.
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
        Complete folding with at least one leaf, whose first leaf label is one.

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

    Album Collection
    ----------------
    `state.album` receives the completed folding and any required reversal. Semi-meanders gain a
    fixed first leaf and shifted labels. Equivalence-class modes append only representatives.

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

    Input Mutation
    --------------
    The interval is removed from `state.intervalsSource` and inserted into
    `state.intervalsTarget` with the prepared neighbors and following node.
    The interval's crossing endpoints retain their values.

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

    Input Mutation
    --------------
    Neighboring permutation links point to the selected interval again. When it has no
    predecessor, `state.interval首Permutation` becomes the selected interval.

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

    Input Mutation
    --------------
    Permutation links include intervals `2 * state.leaf - 1` and
    `2 * state.leaf` in place of the selected interval. The original interval's
    links remain available to `restorePermutation`.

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

    Input Mutation
    --------------
    `state` receives two linked intervals around leaf one, boundary labels zero and
    `state.totalLeaves + 1`, and the initial winding stop. Existing search data is overwritten.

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
    equivalenceClasses: bool = False
    folds: bool = False
    meanders: bool = False
    semiMeanders: bool = False
    symmetricSemiMeanders: bool = False

def doTheNeedful(n: int, kind: LiteralString) -> list[Folding]:
    """Generate stamp-folding or meander permutations at sequence index `n`.

    (AI generated docstring)

    You can use this function to obtain the complete list of permutations for a canonical family
    name. This function creates fresh enumeration state for every call. The public entry point
    `mapFolding.basecamp.enumerateSequences` resolves family aliases and optionally saves the
    result. This function expects an already resolved `kind` and does not validate `n` or `kind`.

    Sequence Indexing
    -----------------
    The enumeration core follows the permutation construction of Sawada and Li [1]. For `'semi'`,
    the core uses one fewer leaf than `n`; saving adds the fixed first leaf. All other families
    use `n` directly.
    The blank stamp-folding and meander-shape choices retain equivalence-class
    representatives [1].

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
        Generated permutations in enumeration order. Each tuple lists leaf labels by pile position.
        Each tuple contains `n` leaves. The list retains every generated representative in memory.

    See Also
    --------
    `mapFolding.basecamp.enumerateSequences`
        Resolve family aliases and optionally save the generated permutations.

    Examples
    --------
    The public entry point calls this function after resolving `kind`.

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
