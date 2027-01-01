from __future__ import annotations

from hunterMakesPy import oneIndexed
from mapFolding import leafOrigin
from mapFolding.algorithms.iff import leaf_kBeforeLeaf_r吗
from typing import NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.theTypes import Folding, Leaf

class Interval:
	__slots__ = ('distal', 'leaf', 'milepost', 'proximal')
	milepost: Milepost
	leaf: Leaf
	proximal: Interval
	distal: Interval

	def __init__(self, milepost: Milepost, leaf: Leaf = leafOrigin, proximal: Interval | None = None, distal: Interval | None = None) -> None:
		self.milepost = milepost
		self.leaf = leaf
		self.proximal = proximal or self
		self.distal = distal or self

class Milepost:
	__slots__ = ('complement', 'interval', 'intervalComplement')
	complement: Milepost
	interval: Interval
	intervalComplement: Interval

	def __init__(self) -> None:
		self.complement = self
		self.interval = Interval(self)
		self.intervalComplement = Interval(self, distal=self.interval)

		self.intervalComplement.proximal = Interval(self, proximal=self.intervalComplement)
		self.interval.proximal = Interval(self, proximal=self.interval, distal=self.intervalComplement.proximal)

def makeMilepost() -> Milepost:
	milepost: Milepost = Milepost()
	milepost.complement = Milepost()
	milepost.complement.complement = milepost
	return milepost

def makeMilepostReversed(milepost: Milepost) -> Milepost:
	milepostReversed: Milepost = makeMilepost()
	milepostReversed.interval = milepost.intervalComplement.proximal
	milepostReversed.intervalComplement = milepost.interval.proximal
	return milepostReversed

class ToDo(NamedTuple):
	keepCounting: bool
	n下i: int
	countComplement: bool

class Undo(NamedTuple):
	n下i: int
	interval: Interval
	milepost: Milepost
	intervalComplement: Interval
	intervalDistal: Interval
	intervalProximal: Interval

def whatToDo(n下i: int, n: int) -> ToDo:
	return ToDo(n下i < n, n下i := n下i + 1, n下i != 2)

def enumerateFoldings(n下i: int, milepost: Milepost, n: int, *, equivalenceClasses: bool) -> list[Folding]:
	album: list[Folding] = []
	folding: list[Leaf] = [*range(n下i), n + 1]
	toDoUndoLIFO: list[tuple[int, Interval, Milepost] | tuple[Interval, Interval] | Undo] = [(n下i, milepost.intervalComplement.distal, milepost)]

	while toDoUndoLIFO:
		work: tuple[int, Interval, Milepost] | tuple[Interval, Interval] | Undo = toDoUndoLIFO.pop()
		if len(work) == 3:
			n下i, interval, milepost = work

			if interval is not milepost.interval:
				folding.insert(max(folding.index(interval.leaf), folding.index(interval.proximal.leaf)), n下i)
				interval, milepost, *undo = crossRoadDiagonally(n下i, interval, milepost)
				toDoUndoLIFO.append(Undo(n下i, interval, milepost, *undo))
				if interval.leaf in {leafOrigin, n + 1}:
					toDoUndoLIFO.append(moveExterior(interval, milepost))

				是: ToDo = whatToDo(n下i, n)
				if 是.keepCounting:
					if 是.countComplement:
						toDoUndoLIFO.append((是.n下i, interval.milepost.complement.intervalComplement.distal, interval.milepost.complement))
					toDoUndoLIFO.append((是.n下i, interval.milepost.intervalComplement.distal, interval.milepost))
				else:
					appendFoldings(album, folding, equivalenceClasses=equivalenceClasses)
		elif len(work) == 2:
			restoreExterior(*work)
		else:
			folding.remove(work.n下i)
			toDoUndoLIFO.append(uncrossRoadLaterally(work))
	return album

def crossRoadDiagonally(n下i: int, interval: Interval, milepost: Milepost) -> tuple[Interval, Milepost, Interval, Interval, Interval]:
	intervalComplement: Interval = milepost.intervalComplement  # NOT a local alias.
	milepostDiagonal: Milepost = makeMilepost()
	milepost.intervalComplement = milepostDiagonal.interval
	milepostDiagonal.interval = intervalComplement.proximal
	milepost.intervalComplement.distal = interval.distal
	milepostDiagonal.intervalComplement.distal = interval.proximal.distal
	interval.proximal.distal.proximal.distal = milepostDiagonal.intervalComplement.proximal
	interval.distal.proximal.distal = milepost.intervalComplement.proximal
	intervalDistal, interval.milepost = _updateMilepost(interval.milepost, milepost, interval.leaf, n下i)
	intervalProximal, interval.milepost.complement = _updateMilepost(interval.milepost.complement, milepostDiagonal, interval.proximal.leaf, n下i)
	return (interval, milepost, intervalComplement, intervalDistal, intervalProximal)

def _updateMilepost(milepostComplement: Milepost, milepost: Milepost, leaf: Leaf, leafProximal: Leaf) -> tuple[Interval, Milepost]:
	interval: Interval = Interval(milepost, leaf, distal=milepostComplement.intervalComplement.distal)
	interval.proximal = Interval(milepost.complement, leafProximal, proximal=interval, distal=milepostComplement.intervalComplement.proximal)
	milepostComplement.intervalComplement.distal.proximal.distal = interval.proximal
	milepostComplement.intervalComplement.distal = interval
	return interval, milepostComplement

def moveExterior(interval: Interval, milepost: Milepost) -> tuple[Interval, Interval]:
	exterior: Interval = milepost.complement.interval.proximal.distal.proximal
	exterior.proximal.distal.proximal.distal = exterior.distal
	exterior.distal.proximal.distal = exterior.proximal.distal
	exteriorMoved, _milepost = _updateMilepost(
		makeMilepostReversed(interval.milepost.complement)
		, makeMilepostReversed(milepost.complement)
		, exterior.proximal.leaf
		, exterior.leaf
	)
	return exterior, exteriorMoved

def restoreExterior(exterior: Interval, exteriorMoved: Interval) -> None:
	exteriorMoved.proximal.distal.proximal.distal = exteriorMoved.distal
	exteriorMoved.distal.proximal.distal = exteriorMoved.proximal.distal
	exterior.proximal.distal.proximal.distal = exterior
	exterior.distal.proximal.distal = exterior.proximal

def uncrossRoadLaterally(是: Undo) -> tuple[int, Interval, Milepost]:
	for uncross in (是.intervalDistal, 是.intervalProximal):
		uncross.proximal.distal.proximal.distal = uncross.distal
		uncross.distal.proximal.distal = uncross.proximal.distal

	interval: Interval = 是.interval
	interval.proximal.distal.proximal.distal = interval
	interval.distal.proximal.distal = interval.proximal

	interval = interval.distal
	是.milepost.intervalComplement = 是.intervalComplement
	return 是.n下i, interval, 是.milepost

def foldingCanonical吗(folding: Folding) -> bool:
	return (leaf_kBeforeLeaf_r吗(leafOrigin + oneIndexed, len(folding), folding)
		and folding <= tuple(map((len(folding) + 1).__sub__, reversed(folding))))

def appendFoldings(album: list[Folding], folding: list[Leaf], *, equivalenceClasses: bool) -> None:
	boxOfFoldings: tuple[Folding, ...] = (tuple(folding[-2:0:-1]), tuple(folding[1:-1]))
	if equivalenceClasses:
		album.extend(filter(foldingCanonical吗, boxOfFoldings))
	else:
		album.extend(boxOfFoldings)

def doTheNeedful(n: int, *, equivalenceClasses: bool) -> list[Folding]:
	album: list[Folding] = [tuple(range(1, n + 1))]
	milepost: Milepost = makeMilepost()
	n下i: int = 1

	是: ToDo = whatToDo(n下i, n)
	if 是.keepCounting:
		_updateMilepost(milepost, makeMilepost(), leafOrigin, n下i)
		_updateMilepost(milepost.complement, makeMilepost().complement, n + 1, n下i)

		album = enumerateFoldings(是.n下i, milepost, n, equivalenceClasses=equivalenceClasses)
	return album
