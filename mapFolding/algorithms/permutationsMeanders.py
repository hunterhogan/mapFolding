from __future__ import annotations

from hunterMakesPy import oneIndexed
from mapFolding import leafOrigin
from mapFolding.algorithms.iff import leaf_kBeforeLeaf_r吗
from typing import NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.theTypes import Folding, Leaf

class Interval:
	__slots__ = ('distal', 'leaf', 'milepost', 'proximal', 'windStop')
	milepost: Milepost
	leaf: Leaf
	proximal: Interval
	distal: Interval
	windStop: bool

	def __init__(self, milepost: Milepost, leaf: Leaf = leafOrigin, proximal: Interval | None = None, distal: Interval | None = None, *, windStop: bool = False) -> None:
		self.milepost = milepost
		self.leaf = leaf
		self.proximal = proximal or self
		self.distal = distal or self
		self.windStop = windStop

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

class ToDo(NamedTuple):
	keepCounting: bool
	n下i: int
	countComplement: bool
	wind: int

class Undo(NamedTuple):
	n下i: int
	interval: Interval
	milepost: Milepost
	wind: int
	windStopVisited: bool
	intervalComplement: Interval
	intervalDistal: Interval
	intervalProximal: Interval

def whatToDo(n下i: int, n: int, wind: int, *, windStop: bool) -> ToDo:
	return ToDo(n下i < n, n下i := n下i + 1, n下i != 2 or n % 2 == 0, max(0, wind + 1 - 2 * windStop))

def enumerateFoldings(n下i: int, milepost: Milepost, n: int, *, equivalenceClasses: bool) -> list[Folding]:
	album: list[Folding] = []
	folding: list[Leaf] = [*range(n下i), n + 1]
	toDoUndoLIFO: list[tuple[int, Interval, Milepost, int, bool] | Undo] = [(n下i, milepost.intervalComplement.distal, milepost, 0, False)]

	while toDoUndoLIFO:
		work: tuple[int, Interval, Milepost, int, bool] | Undo = toDoUndoLIFO.pop()
		if len(work) == 5:
			n下i, interval, milepost, wind, windStopVisited = work

			if interval is not milepost.interval:
				if interval.windStop or n下i + wind < n:
					folding.insert(max(folding.index(interval.leaf), folding.index(interval.proximal.leaf)), n下i)
					interval, milepost, *undo = crossRoadDiagonally(n下i, interval, milepost, wind, windStopVisited=windStopVisited)
					toDoUndoLIFO.append(Undo(n下i, interval, milepost, wind, windStopVisited, *undo))

					是: ToDo = whatToDo(n下i, n, wind, windStop=interval.windStop)
					if 是.keepCounting:
						if 是.countComplement:
							toDoUndoLIFO.append((是.n下i, interval.milepost.complement.intervalComplement.distal, interval.milepost.complement, 是.wind, False))
						toDoUndoLIFO.append((是.n下i, interval.milepost.intervalComplement.distal, interval.milepost, 是.wind, False))
					else:
						appendFoldings(album, folding, equivalenceClasses=equivalenceClasses)
				else:
					toDoUndoLIFO.append((n下i, interval.distal, milepost, wind, windStopVisited))
		else:
			folding.remove(work.n下i)
			toDoUndoLIFO.append(uncrossRoadLaterally(work))
	return album

def crossRoadDiagonally(n下i: int, interval: Interval, milepost: Milepost, wind: int, *, windStopVisited: bool) -> tuple[Interval, Milepost, Interval, Interval, Interval]:
	intervalComplement: Interval = milepost.intervalComplement  # NOT a local alias.
	milepostDiagonal: Milepost = makeMilepost()
	milepost.intervalComplement = milepostDiagonal.interval
	milepostDiagonal.interval = intervalComplement.proximal
	milepost.intervalComplement.distal = interval.distal
	milepostDiagonal.intervalComplement.distal = interval.proximal.distal
	interval.proximal.distal.proximal.distal = milepostDiagonal.intervalComplement.proximal
	interval.distal.proximal.distal = milepost.intervalComplement.proximal
	intervalDistal, interval.milepost = _updateMilepost(interval.milepost, milepost, interval.leaf, n下i
		, windStop=not (windStopVisited or (interval.windStop and 0 < wind)))
	intervalProximal, interval.milepost.complement = _updateMilepost(interval.milepost.complement, milepostDiagonal, interval.proximal.leaf, n下i
		, windStop=windStopVisited)
	return (interval, milepost, intervalComplement, intervalDistal, intervalProximal)

def _updateMilepost(milepostComplement: Milepost, milepost: Milepost, leaf: Leaf, leafProximal: Leaf, *, windStop: bool) -> tuple[Interval, Milepost]:
	interval: Interval = Interval(milepost, leaf, distal=milepostComplement.intervalComplement.distal, windStop=windStop)
	interval.proximal = Interval(milepost.complement, leafProximal, proximal=interval, distal=milepostComplement.intervalComplement.proximal
		, windStop=windStop)
	milepostComplement.intervalComplement.distal.proximal.distal = interval.proximal
	milepostComplement.intervalComplement.distal = interval
	return interval, milepostComplement

def uncrossRoadLaterally(是: Undo) -> tuple[int, Interval, Milepost, int, bool]:
	for uncross in (是.intervalDistal, 是.intervalProximal):
		uncross.proximal.distal.proximal.distal = uncross.distal
		uncross.distal.proximal.distal = uncross.proximal.distal

	interval: Interval = 是.interval
	interval.proximal.distal.proximal.distal = interval
	interval.distal.proximal.distal = interval.proximal

	interval = interval.distal
	是.milepost.intervalComplement = 是.intervalComplement
	return 是.n下i, interval, 是.milepost, 是.wind, 是.windStopVisited or 是.interval.windStop

def foldingCanonical吗(folding: Folding) -> bool:
	return (leaf_kBeforeLeaf_r吗(leafOrigin + oneIndexed, len(folding), folding)
		and folding <= tuple(map((len(folding) + 1).__sub__, reversed(folding))))

def appendFoldings(album: list[Folding], folding: list[Leaf], *, equivalenceClasses: bool) -> None:
	boxOfFoldings: list[Folding] = [tuple(folding[1:-1])]
	if len(folding) % 2:
		boxOfFoldings.insert(0, tuple(folding[-2:0:-1]))
	if equivalenceClasses:
		album.extend(filter(foldingCanonical吗, boxOfFoldings))
	else:
		album.extend(boxOfFoldings)

def doTheNeedful(n: int, *, equivalenceClasses: bool) -> list[Folding]:
	album: list[Folding] = [tuple(range(1, n + 1))]
	milepost: Milepost = makeMilepost()
	n下i: int = 1

	是: ToDo = whatToDo(n下i, n, 0, windStop=True)
	if 是.keepCounting:
		_updateMilepost(milepost, makeMilepost(), leafOrigin, n下i, windStop=False)
		_updateMilepost(milepost.complement, makeMilepost().complement, n + 1, n下i, windStop=True)

		album = enumerateFoldings(是.n下i, milepost, n, equivalenceClasses=equivalenceClasses)
		if 是.countComplement:
			album.extend(enumerateFoldings(是.n下i, milepost.complement, n, equivalenceClasses=equivalenceClasses))
	return album
