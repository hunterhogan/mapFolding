"""Count semi-meanders with bilateral interval links.

(AI generated docstring)

You can count ordinary or symmetric semi-meanders without collecting their leaf orders.
Paired mileposts hold the interval structure that the search changes to add a crossing and
restores to undo it.

Contents
--------
Functions
	count
		Count all completions from a prepared bilateral search state.
	crossRoadDiagonally
		Add a crossing through an interval and retain its undo references.
	doTheNeedful
		Count ordinary or symmetric semi-meanders with bilateral search.
	makeMilepost
		Create a milepost with a distinct, mutually linked complement.
	uncrossRoadLaterally
		Undo a crossing and select the next interval to explore.
	whatToDo
		Determine continuation and complement branching at a crossing number.

Classes
	Interval
		Store one interval of the bilateral search and its links to other intervals.
	Milepost
		Store the list of intervals that the search can cross from one milepost.
	ToDo
		Describe what the search does after a crossing.
	Undo
		Retain the references that `uncrossRoadLaterally` needs to undo a crossing.
"""
from __future__ import annotations

from typing import NamedTuple

class Interval:
	"""Store one interval of the bilateral search and its links to other intervals.

	(AI generated docstring)

	The intervals form a linked structure that `crossRoadDiagonally` changes and
	`uncrossRoadLaterally` restores. The `distal` links lead through the intervals that a
	milepost offers for the next crossing, and the `proximal` links join the intervals in pairs.

	Attributes
	----------
	milepost : Milepost
		Milepost from which the search continues after a crossing through the interval.
	proximal : Interval
		Paired interval. The pairing is mutual, so the `proximal` link of the paired interval
		returns to this interval.
	distal : Interval
		Next interval of the list that contains this interval.
	"""

	__slots__ = ('distal', 'milepost', 'proximal')
	milepost: Milepost
	proximal: Interval
	distal: Interval

	def __init__(self, milepost: Milepost, proximal: Interval | None = None, distal: Interval | None = None) -> None:
		"""Initialize an interval with a milepost and neighboring links.

		(AI generated docstring)

		You can make an interval before its neighbors exist and assign its links later.

		Parameters
		----------
		milepost : Milepost
			Milepost associated with the interval.
		proximal : Interval | None = None
			Proximal link. `None` makes the link refer to the new interval itself.
		distal : Interval | None = None
			Distal link. `None` makes the link refer to the new interval itself.
		"""
		self.milepost = milepost
		self.proximal = proximal or self
		self.distal = distal or self

class Milepost:
	"""Store the list of intervals that the search can cross from one milepost.

	(AI generated docstring)

	The list starts at `intervalComplement.distal`, follows the `distal` links, and ends before
	`interval`. After each crossing, `count` explores the list of the next milepost and the list of
	its complement.

	Attributes
	----------
	complement : Milepost
		Complementary milepost. `makeMilepost` links two mileposts as mutual complements.
	interval : Interval
		Interval that ends the list.
	intervalComplement : Interval
		Interval whose `distal` link starts the list. `crossRoadDiagonally` replaces this interval,
		and `uncrossRoadLaterally` restores it.
	"""

	__slots__ = ('complement', 'interval', 'intervalComplement')
	complement: Milepost
	interval: Interval
	intervalComplement: Interval

	def __init__(self) -> None:
		"""Initialize a milepost's interval structure with itself as its complement.

		(AI generated docstring)

		You can make a milepost that is its own complement and whose list of intervals is empty.
		"""
		self.complement = self
		self.interval = Interval(self)
		self.intervalComplement = Interval(self, distal=self.interval)

		self.intervalComplement.proximal = Interval(self, proximal=self.intervalComplement)
		self.interval.proximal = Interval(self, proximal=self.interval, distal=self.intervalComplement.proximal)

# DEVELOPMENT The de facto constructor. Try to put the "loopback" assignments in the real constructor.
def makeMilepost() -> Milepost:
	"""Create a milepost with a distinct, mutually linked complement.

	(AI generated docstring)

	You can make two new mileposts that are complements of each other. Each milepost has its own
	empty list of intervals.

	Returns
	-------
	milepost : Milepost
		One of the two mileposts. Its `complement` is the other.
	"""
	milepost: Milepost = Milepost()
	milepost.complement = Milepost()
	milepost.complement.complement = milepost
	return milepost

class ToDo(NamedTuple):
	"""Describe what the search does after a crossing.

	(AI generated docstring)

	`whatToDo` makes each `ToDo` from the number of the crossing.

	Attributes
	----------
	keepCounting : bool
		`True` when the search continues with another crossing. `False` when the crossing
		completes a branch, which `count` counts.
	n下i : int
		Number of the next crossing.
	countComplement : bool
		`True` when the search also explores the list of the complementary milepost.
	"""

	keepCounting: bool
	n下i: int
	countComplement: bool

class Undo(NamedTuple):
	"""Retain the references that `uncrossRoadLaterally` needs to undo a crossing.

	(AI generated docstring)

	`count` makes each `Undo` from the crossing number and the references that
	`crossRoadDiagonally` returns.

	Attributes
	----------
	n下i : int
		Number of the crossing. The search tries the next interval with the same number.
	interval : Interval
		Interval through which the crossing passed.
	milepost : Milepost
		Milepost to which `crossRoadDiagonally` added the crossing.
	intervalComplement : Interval
		Former `milepost.intervalComplement`, which the undo restores.
	intervalDistal : Interval
		New interval that the crossing added to the list of `interval.milepost`.
	intervalProximal : Interval
		New interval that the crossing added to the list of the complement of `interval.milepost`.
	"""

	n下i: int
	interval: Interval
	milepost: Milepost
	intervalComplement: Interval
	intervalDistal: Interval
	intervalProximal: Interval

def whatToDo(n下i: int, n: int) -> ToDo:
	"""Determine continuation and complement branching at a crossing number.

	(AI generated docstring)

	You can decide whether the search continues after the crossing `n下i`. The crossing `n`
	completes a branch, and every earlier crossing leads to another crossing.

	Parameters
	----------
	n下i : int
		Crossing number just reached.
	n : int
		Final crossing number for the search.

	Returns
	-------
	toDo : ToDo
		`keepCounting` is `True` when `n下i < n`. The next crossing number is `n下i + 1`, and
		`countComplement` is `False` only when the next crossing number is two.
	"""
	return ToDo(n下i < n, n下i := n下i + 1, n下i != 2)

def count(n下i: int, milepost: Milepost, n: int) -> int:
	"""Count all completions from a prepared bilateral search state.

	(AI generated docstring)

	You can count the branches that start with a crossing through an interval of the list of
	`milepost`. After each crossing, the search explores the list of the next milepost and, as
	`whatToDo` decides, the list of its complement. The search undoes each crossing before it tries
	the next interval, so the linked structure returns to its former state when the count ends.

	Parameters
	----------
	n下i : int
		Crossing number from which to continue.
	milepost : Milepost
		Milepost whose list of intervals supplies the first crossings.
	n : int
		Final crossing number.

	Returns
	-------
	totalPermutations : int
		Number of completed branches.
	"""
	totalPermutations: int = 0
	toDoUndoLIFO: list[tuple[int, Interval, Milepost] | Undo] = [(n下i, milepost.intervalComplement.distal, milepost)]

	while toDoUndoLIFO:
		work: tuple[int, Interval, Milepost] | Undo = toDoUndoLIFO.pop()
		if len(work) == 3:
			n下i, interval, milepost = work

			if interval is not milepost.interval:
				interval, milepost, *undo = crossRoadDiagonally(interval, milepost)
				toDoUndoLIFO.append(Undo(n下i, interval, milepost, *undo))

				是: ToDo = whatToDo(n下i, n)
				if 是.keepCounting:
					if 是.countComplement:
						toDoUndoLIFO.append((是.n下i, interval.milepost.complement.intervalComplement.distal, interval.milepost.complement))
					toDoUndoLIFO.append((是.n下i, interval.milepost.intervalComplement.distal, interval.milepost))
				else:
					totalPermutations += 1
		else:
			toDoUndoLIFO.append(uncrossRoadLaterally(work))
	return totalPermutations

def crossRoadDiagonally(interval: Interval, milepost: Milepost) -> tuple[Interval, Milepost, Interval, Interval, Interval]:
	"""Add a crossing through an interval and retain its undo references.

	(AI generated docstring)

	You can add a crossing through `interval` at `milepost`. The crossing makes a new milepost,
	gives `milepost` a new start for its list, and adds a pair of new intervals to the lists of
	`interval.milepost` and of its complement. The returned references let
	`uncrossRoadLaterally` undo these changes.

	Parameters
	----------
	interval : Interval
		Interval selected for the crossing.
	milepost : Milepost
		Milepost to which the function adds the crossing.

	Returns
	-------
	undoLinks : tuple[Interval, Milepost, Interval, Interval, Interval]
		Selected interval, supplied milepost, former `milepost.intervalComplement`, and two new
		intervals. Together with the crossing number, these form an `Undo` record.
	"""
	intervalComplement: Interval = milepost.intervalComplement  # NOT a local alias.
	milepostDiagonal: Milepost = makeMilepost()
	milepost.intervalComplement = milepostDiagonal.interval
	milepostDiagonal.interval = intervalComplement.proximal
	milepost.intervalComplement.distal = interval.distal
	milepostDiagonal.intervalComplement.distal = interval.proximal.distal
	interval.proximal.distal.proximal.distal = milepostDiagonal.intervalComplement.proximal
	interval.distal.proximal.distal = milepost.intervalComplement.proximal
	intervalDistal, interval.milepost = _updateMilepost(interval.milepost, milepost)
	intervalProximal, interval.milepost.complement = _updateMilepost(interval.milepost.complement, milepostDiagonal)
	return (interval, milepost, intervalComplement, intervalDistal, intervalProximal)

def _updateMilepost(milepostComplement: Milepost, milepost: Milepost) -> tuple[Interval, Milepost]:
	"""I use this operation to attach paired intervals to complementary mileposts.

	(AI generated docstring)

	The new interval belongs to `milepost` and becomes the first interval of the list of
	`milepostComplement`. The paired interval belongs to `milepost.complement`.

	Parameters
	----------
	milepostComplement : Milepost
		Milepost whose complementary interval links receive the new pair.
	milepost : Milepost
		Milepost of the new interval. The paired interval takes the complement of `milepost`.

	Returns
	-------
	interval : Interval
		New interval, which the caller keeps to undo the link changes.
	milepostComplement : Milepost
		`milepostComplement`, whose list of intervals starts with the new interval.
	"""
	interval: Interval = Interval(milepost, distal=milepostComplement.intervalComplement.distal)
	interval.proximal = Interval(milepost.complement, proximal=interval, distal=milepostComplement.intervalComplement.proximal)
	milepostComplement.intervalComplement.distal.proximal.distal = interval.proximal
	milepostComplement.intervalComplement.distal = interval
	return interval, milepostComplement

def uncrossRoadLaterally(是: Undo) -> tuple[int, Interval, Milepost]:
	"""Undo a crossing and select the next interval to explore.

	(AI generated docstring)

	You can remove the two intervals that `crossRoadDiagonally` added, relink `是.interval`, and
	restore `是.milepost.intervalComplement`. The search then continues with the interval after
	`是.interval` at the same milepost and with the same crossing number.

	Parameters
	----------
	是 : Undo
		Crossing number and the references that `crossRoadDiagonally` returned.

	Returns
	-------
	work : tuple[int, Interval, Milepost]
		Original crossing number, next distal interval, and restored milepost.
	"""
	for uncross in (是.intervalDistal, 是.intervalProximal):
		uncross.proximal.distal.proximal.distal = uncross.distal
		uncross.distal.proximal.distal = uncross.proximal.distal

	interval: Interval = 是.interval
	interval.proximal.distal.proximal.distal = interval
	interval.distal.proximal.distal = interval.proximal

	interval = interval.distal
	是.milepost.intervalComplement = 是.intervalComplement
	return 是.n下i, interval, 是.milepost

def doTheNeedful(n: int, *, symmetric: bool) -> int:
	"""Count ordinary or symmetric semi-meanders with bilateral search.

	(AI generated docstring)

	You can count semi-meanders without making their leaf orders. For ordinary semi-meanders, the
	search explores half of the semi-meanders and doubles the count.

	Parameters
	----------
	n : int
		For ordinary semi-meanders, one less than the number of crossings. For symmetric
		semi-meanders, the number of crossings.
	symmetric : bool
		`True` selects symmetric semi-meanders at index `n`. `False` selects ordinary
		semi-meanders at index `n + 1` and doubles the representative count when `n` exceeds one.

	Returns
	-------
	totalPermutations : int
		Count for the selected family. Indices at most one return one.
	"""
	totalPermutations: int = 1
	milepost: Milepost = makeMilepost()
	n下i: int = 1

	是: ToDo = whatToDo(n下i, n)
	if 是.keepCounting:
		_updateMilepost(milepost, makeMilepost())
		_updateMilepost(milepost.complement, makeMilepost().complement)

	是: ToDo = whatToDo(n下i, n)
	if 是.keepCounting:
		totalPermutations = count(是.n下i, milepost, n)
		if 是.countComplement:
			totalPermutations += count(是.n下i, milepost.complement, n)
		totalPermutations *= (2 - symmetric)
	return totalPermutations
