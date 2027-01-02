"""Enumerate open meanders from interval coordinates and crossing choices.

(AI generated docstring)

You can enumerate meander permutations or one representative per meander shape. The same source
also supplies function docstrings to the generated semi-meander and stamp-folding modules.
`mapFolding.basecamp.enumerateSequences` selects the family and translates its sequence index.

Contents
--------
Crossing state
	crossRoads
		Extend each partial diagram through its next possible crossings.
	divideCrossings
		Divide traversal choices while sharing interval and coordinate storage.
	makeCrossingToDo
		Make the initial interval, traversal, and coordinate state.
Foldings
	addReversed
		Append the pile-reversed rows.
	doTheNeedful
		Enumerate the selected family's permutations with optional worker processes.
	enumerateFoldings
		Complete one batch of partial diagrams.
	foldingsCanonical吗
		Select rows satisfying the canonical leaf-order restrictions.
	makeAlbum
		Expose array rows as tuples of Python leaf labels.
	makeFoldings
		Recover pile order from completed coordinate rows.

Intervals and Coordinates
-------------------------
An interval is a place on the axis where the next crossing can be inserted. Its coordinate
records its order among the other intervals. Each new interval lies one `displacement` from the
crossing that created it, and the magnitude of `displacement` halves at each extension. The low
`n.bit_length()` bits are reserved for a leaf label, where `n` is the coordinate-row width.
`boxOfCoordinates` stores an interval coordinate plus the leaf label at that leaf's index.
Sorting a completed row therefore puts leaves in pile order; masking the low bits recovers the
labels without retaining the coordinates.

A milepost describes a traversal starting at an interval. The interval's `milepostNext` and
`complementNext` identify the next interval for the two directions of travel; `distal` continues
the search beyond the interval. A traversal's `milepost` and `complement` exchange roles when its
direction changes, and its signed `displacement` changes sign. `次Coordinates` identifies the
partial diagram to extend. These links let several traversal choices share stored intervals.

For open meanders, `wind` counts outstanding winding that must be removed before the curve can
finish. `windStop` marks an interval at which a crossing can stop winding, so a traversal may
cross there even when too few crossings remain to finish by increasing winding. The update of
`wind` decreases it at a marked interval and increases it otherwise, with a lower bound of zero.
The generated semi-meander and stamp algorithms omit this winding restriction.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from hunterMakesPy import oneIndexed
from hunterMakesPy.parseParameters import defineConcurrencyLimit
from itertools import batched, chain, repeat
from mapFolding import leafOrigin
from typing import TYPE_CHECKING
import gc
import numpy

if TYPE_CHECKING:
	from collections.abc import Callable, Iterable
	from hunterMakesPy import ConcurrencyLimit
	from mapFolding.theTypes import CrossingToDo, Folding, Leaf, 形Array1Dint32, 形Array1Dint64, 形Array2Dint32, 形Array2Duint8, 形ArrayBoolean1D

# The arrays of this many crossings fit in the cache of one processor: fewer would multiply the calls to NumPy, and more would use slower memory.
crossingsPerBlockHARDCODED: int = 10000
crossingsPerBlock: int = crossingsPerBlockHARDCODED
crossingsPerTaskHARDCODED: int = 5
crossingsPerTask: int = crossingsPerTaskHARDCODED
n下iPerTaskHARDCODED: int = 9
n下iPerTask: int = n下iPerTaskHARDCODED
# Below this, starting the processes takes longer than enumerating.
nConcurrencyHARDCODED: int = 18
nConcurrency: int = nConcurrencyHARDCODED

def makeCrossingToDo(n: int) -> CrossingToDo:
	"""Make the initial interval, traversal, and coordinate state for enumeration.

	(AI generated docstring)

	The returned `CrossingToDo` holds the next crossing index, interval links, traversal choices,
	and coordinate rows of width `n`. Crossing index two follows the seeded first leaf. Coordinates
	and links use signed 32-bit storage; the coordinate encoding fits when `n` is less than 27.
	The family-specific caller decides how its sequence index determines `n`.
	"""
	# The low bits of a coordinate hold its leaf, so `numpy.int32` holds every coordinate if `n` is less than 27.
	displacement: int = 2**(n + n.bit_length()) // 4
	wind: int = 0
	windStop: bool = False
	boxOfMilepost: list[tuple[int, ...]] = [(0, 1, 2, -displacement // 2, wind)]
	if 1 < n and n % 2 == 0:
		boxOfMilepost.append((0, 2, 1, displacement // 2, wind))
	return (2
		, tuple(numpy.array([(0, 0, 0, 0, windStop), (-displacement, 0, 0, 0, windStop), (displacement, 0, 0, 0, not windStop)], numpy.int32).T)
		, numpy.array(boxOfMilepost, numpy.int32).T
		, numpy.full((1, n), leafOrigin, numpy.int32))

def crossRoads(n下i: int, boxOfInterval: tuple[形Array1Dint32, ...], boxOfMilepost: 形Array2Dint32, boxOfCoordinates: 形Array2Dint32) -> CrossingToDo:
	"""Extend partial diagrams through the possible positions of the next crossing.

	(AI generated docstring)

	The incoming arrays describe intervals, directed traversal choices, and partial coordinate
	rows. Each surviving traversal copies its diagram's coordinates and records leaf `n下i - 1`
	at the chosen interval. The result advances `n下i` and provides both directions of travel
	from each new crossing when another crossing remains.

	Interval coordinates determine pile order, while their low bits hold leaf labels. A
	milepost names the interval in the traversal's direction; its complement names the choice
	for the other direction. The source module `mapFolding.algorithms.permutationsMeanders`
	describes the coordinate encoding and the additional winding restriction for open meanders.
	"""
	n: int = boxOfCoordinates.shape[1]
	coordinate, milepostNext, complementNext, distal, windStop = boxOfInterval
	次Coordinates, milepost, complement, displacement, wind = boxOfMilepost
	windShort = n下i + wind < n
	windStopProximal = numpy.zeros_like(milepost)
	crossing: 形Array2Dint32 = numpy.stack((milepost, numpy.zeros_like(milepost), numpy.arange(milepost.size, dtype=numpy.int32), windStopProximal))
	boxOfCrossing: list[形Array2Dint32] = [crossing[:, :0]]
	boxOfPassed: list[形Array2Dint32] = [crossing[:2, :0]]
	intervalsTotal: int = coordinate.size

	while crossing.size:
		milepost, proximal, 次Milepost, windStopProximal = crossing
		boxOfCrossing.append(crossing.compress(windStop.take(milepost) | windShort.take(次Milepost), axis=1))
		crossing = crossing.compress(distal.take(milepost), axis=1)
		boxOfPassed.append(crossing[:2])
		milepost, proximal, 次Milepost, windStopProximal = crossing
		crossing = numpy.stack((
			distal.take(milepost)
			, numpy.arange(intervalsTotal, intervalsTotal + milepost.size, dtype=numpy.int32)
			, 次Milepost
			, windStopProximal | windStop.take(milepost)
		))
		intervalsTotal += milepost.size

	milepost, proximal, 次Milepost, windStopProximal = numpy.concatenate(boxOfCrossing, axis=1)
	coordinateMilepost = coordinate.take(milepost)
	boxOfCoordinates = boxOfCoordinates.take(次Coordinates.take(次Milepost), axis=0)
	leaf: Leaf = n下i - oneIndexed
	boxOfCoordinates[:, leaf] = coordinateMilepost + leaf

	_次Coordinates, _milepost, complement, displacement, wind = boxOfMilepost.take(次Milepost, axis=1)
	boxOfMilepost = boxOfMilepost[:, :0]
	if n下i < n:
		windStopMilepost = windStop.take(milepost)
		passed, proximalPassed = numpy.concatenate(boxOfPassed, axis=1)
		boxOfInterval = (
			numpy.concatenate((coordinate, coordinate.take(passed), coordinateMilepost + displacement, coordinateMilepost - displacement))
			, numpy.concatenate((milepostNext, complementNext.take(passed), distal.take(milepost), proximal))
			, numpy.concatenate((complementNext, milepostNext.take(passed), complement, numpy.zeros_like(proximal)))
			, numpy.concatenate((distal, proximalPassed, milepostNext.take(milepost), complementNext.take(milepost)))
			, numpy.concatenate((windStop, windStop.take(passed), (windStopProximal | (windStopMilepost & (0 < wind))) ^ 1, windStopProximal))
		)
		次Coordinates = numpy.arange(milepost.size, dtype=numpy.int32)
		milepost = numpy.arange(intervalsTotal, intervalsTotal + milepost.size, dtype=numpy.int32)
		complement = milepost + milepost.size
		displacement //= 2
		wind = numpy.maximum(0, wind + 1 - 2 * windStopMilepost)
		boxOfMilepost = numpy.concatenate((
			numpy.stack((次Coordinates, milepost, complement, displacement, wind))
			, numpy.stack((次Coordinates, complement, milepost, -displacement, wind))
		), axis=1)
	return n下i + 1, boxOfInterval, boxOfMilepost, boxOfCoordinates

def divideCrossings(toDo: CrossingToDo, crossingsMaximum: int) -> Iterable[CrossingToDo]:
	"""Divide traversal choices into batches that share the same partial diagrams.

	(AI generated docstring)

	Each returned `CrossingToDo` retains the crossing index, interval arrays, and coordinate
	array from `toDo`, with a separate group of milepost columns. `crossingsMaximum` is a
	positive upper bound on the number of choices per batch; the division can make smaller
	batches, including one empty batch when no traversal choices remain.
	"""
	n下i, boxOfInterval, boxOfMilepost, boxOfCoordinates = toDo
	return zip(repeat(n下i), repeat(boxOfInterval)
		, numpy.array_split(boxOfMilepost, 1 + boxOfMilepost.shape[1] // crossingsMaximum, axis=1), repeat(boxOfCoordinates), strict=False)

def addReversed(foldings: 形Array2Duint8) -> 形Array2Duint8:
	"""Append the pile-reversed copy of every supplied folding row.

	(AI generated docstring)

	The first rows are `foldings`; the remaining rows reverse all piles in the same row order.
	Leaf labels are unchanged, and duplicate rows are retained.
	"""
	return numpy.concatenate((foldings, foldings[:, ::-1]))

def foldingsCanonical吗(foldings: 形Array2Duint8) -> 形ArrayBoolean1D:
	"""Select folding rows satisfying the canonical leaf-order restrictions.

	(AI generated docstring)

	Each row must be a permutation of labels from zero through its width minus one. A selected
	row puts leaf zero before the largest leaf and has a weighted leaf sum no greater than that
	of the increasing permutation. The weights are equal at piles equally far from the ends.
	The returned Boolean array selects representatives when the caller requests equivalence
	classes; it does not remove duplicate input rows.
	"""
	n: int = foldings.shape[1]
	placeValue: 形Array1Dint64 = n ** (numpy.abs(numpy.arange(1 - n, n, 2)) // 2)
	return ((foldings[(foldings == leafOrigin) | (foldings == n - 1)][::2] == leafOrigin)
		& (foldings @ placeValue <= numpy.arange(n) @ placeValue))

def makeFoldings(boxOfCoordinates: 形Array2Dint32, *, equivalenceClasses: bool) -> 形Array2Duint8:
	"""Recover folding permutations from completed interval-coordinate rows.

	(AI generated docstring)

	Each coordinate row is indexed by leaf. Sorting the coordinates orders the leaves by pile,
	and masking their low bits recovers the zero-based leaf labels. The family-specific symmetry
	keyword controls the final selection or completion of these permutations.

	In `mapFolding.algorithms.permutationsMeanders`, `equivalenceClasses=True` keeps canonical
	meander shapes. In the generated semi-meander module, `symmetric` selects symmetric diagrams;
	otherwise leaf zero is prepended after increasing the recovered labels by one. The generated
	stamp module makes these semi-meanders and all their cyclic rotations, then optionally selects
	canonical classes. Every stamp folding has exactly one rotation with leaf zero first, which
	is why rotations of all semi-meanders give all stamp foldings.
	"""
	n: int = boxOfCoordinates.shape[1]
	foldings: 形Array2Duint8 = (numpy.sort(boxOfCoordinates) & (2**n.bit_length() - 1)).astype(numpy.uint8)
	if 1 < n and n % 2:
		foldings = addReversed(foldings)
	if equivalenceClasses:
		foldings = foldings[foldingsCanonical吗(foldings)]
	return foldings

def enumerateFoldings(toDo: CrossingToDo, *, equivalenceClasses: bool) -> list[形Array2Duint8]:
	"""Complete a batch of crossing choices and return its folding arrays.

	(AI generated docstring)

	The partial diagrams in `toDo` are extended until their coordinate rows are complete.
	`makeFoldings` applies the selected family's symmetry restriction. The result retains a
	separate array for each completed batch, allowing the caller to consume arrays before
	assembling the final list of folding tuples.
	"""
	boxOfFoldings: list[形Array2Duint8] = []
	toDoLIFO: list[CrossingToDo] = [toDo]
	while toDoLIFO:
		n下i, boxOfInterval, boxOfMilepost, boxOfCoordinates = toDoLIFO.pop()
		if n下i <= boxOfCoordinates.shape[1]:
			toDoLIFO.extend(divideCrossings(crossRoads(n下i, boxOfInterval, boxOfMilepost, boxOfCoordinates), crossingsPerBlock))
		else:
			boxOfFoldings.append(makeFoldings(boxOfCoordinates, equivalenceClasses=equivalenceClasses))
	return boxOfFoldings

def makeAlbum(foldings: 形Array2Duint8) -> Iterable[Folding]:
	"""Expose folding-array rows as tuples of Python leaf labels.

	(AI generated docstring)

	Each unsigned-byte row becomes one tuple in the supplied row order. An array with no
	elements follows its row layout, so a zero-column row becomes an empty tuple. No file is
	read or written.
	"""
	album: Iterable[Folding] = map(tuple, foldings.tolist())
	if foldings.size:
		album = batched(foldings.tobytes(), foldings.shape[1], strict=True)
	return album

def doTheNeedful(n: int, *, equivalenceClasses: bool, CPUlimit: ConcurrencyLimit = None) -> list[Folding]:
	"""Enumerate the selected family's folding permutations in memory.

	(AI generated docstring)

	You receive a list of tuples whose zero-based leaf labels follow pile order. The module
	determines the family and its symmetry keyword; `mapFolding.basecamp.enumerateSequences`
	provides the common interface and translates the sequence index to `n` for each family.
	`makeFoldings` describes the symmetry selection and the generated variants.

	`CPUlimit` has the meaning defined by `hunterMakesPy.parseParameters.defineConcurrencyLimit`.
	Worker processes are used only when more than one is allowed and `n` reaches `nConcurrency`.
	Call from a main guard on Windows when worker processes can start. Garbage collection is
	paused during enumeration and restored to its previous enabled state afterward. No file is
	read or written.
	"""
	workersMaximum: int = defineConcurrencyLimit(limit=CPUlimit)
	toDo: CrossingToDo = makeCrossingToDo(n)
	boxOfToDo: Iterable[CrossingToDo] = (toDo,)
	with ExitStack() as resourceManager:
		# The tuples of an album cannot form a cycle, but the garbage collector would examine them repeatedly as the album grows.
		if gc.isenabled():
			resourceManager.callback(gc.enable)
			gc.disable()
		mapToDo: Callable[[Callable[[CrossingToDo], list[形Array2Duint8]], Iterable[CrossingToDo]], Iterable[list[形Array2Duint8]]] = map
		if 1 < workersMaximum and nConcurrency <= n:
			while toDo[0] < min(n, n下iPerTask):
				toDo = crossRoads(*toDo)
			boxOfToDo = divideCrossings(toDo, crossingsPerTask)
			# Each worker has one task to execute and one that waits: fewer would idle the worker, and more would only use memory.
			mapToDo = partial(resourceManager.enter_context(ProcessPoolExecutor(workersMaximum)).map, buffersize=2 * workersMaximum)
		boxOfFoldings: Iterable[形Array2Duint8] = chain.from_iterable(mapToDo(partial(enumerateFoldings, equivalenceClasses=equivalenceClasses), boxOfToDo))
		return list(chain.from_iterable(map(makeAlbum, boxOfFoldings)))
