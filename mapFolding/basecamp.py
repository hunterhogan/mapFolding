
"""Select and run map-folding, stamp-folding, and meander algorithms.

(AI generated docstring)

You can use this module as the entry point for counting map foldings, rotationally symmetric
foldings, and meander sequence terms, or enumerate stamp-folding and meander permutations. Each
entry point selects an algorithm, prepares computation state, and optionally saves a result.

Contents
--------
Functions
	countFolds
		Count distinct foldings of a map with the supplied dimensions.
	countFoldsSymmetric
		Count foldings constrained by rotational symmetry.
	countMeanders
		Compute a meander term and return the completed computation state.
	enumerateSequences
		Generate stamp-folding or meander permutations.
"""
from __future__ import annotations

from mapFolding.beDRY import defineProcessorLimit, getTaskDivisions, getTotalLeaves, mapShapeIs2上nDimensions, validateMapShape
from mapFolding.dataBaskets import (
	StateMapFolding, StateMapFoldingNxN, StateMapFoldingParallel, StateMapFoldingSymmetric, StateMeanders, StateMeandersAxis)
from mapFolding.dataStructures import makePartsFoldings
from mapFolding.kitFilesystem import (
	makePathFilename, makePathFilenameFolds, resolvePathLikeWrite, saveTotal, saveTotalFAILearly, writePermutations)
from mapFolding.theSSOT import settingsPackage
from pathlib import PurePath
from typing import TYPE_CHECKING
import numpy

if TYPE_CHECKING:
	from collections.abc import Iterable, Sequence
	from hunterMakesPy import ConcurrencyLimit
	from mapFolding.oeis import OEISid
	from mapFolding.theTypes import Folding, 形Array2Duint8, 形PartFoldings
	from os import PathLike
	from pathlib import Path
	from typing import Literal, LiteralString

def countFolds(mapShape: Sequence[int]
	, flow: Literal['pNxN', 'daoOfMapFolding', 'daoOfMapFoldingNumba', 'numba', 'theorem2', 'theorem2Numba'] | LiteralString | None = None
	, pathLikeWrite: PathLike[str] | None = None
	, *
	, CPUlimit: ConcurrencyLimit = None
	, computationDivisions: int | str | None = None
	, suffix: str = ".totalFolds"
) -> int:
	"""Count distinct foldings of the map described by `mapShape`.

	You can use this function to count ways of folding a map or stamp strip. This function normalizes
	the dimension lengths, selects a counting algorithm, and returns the count. Providing
	`pathLikeWrite` also requests an output file.

	Task Division
	-------------
	A task count greater than one selects the generated parallel implementation regardless of
	`flow`. Tasks can repeat preparatory work, so more tasks do not guarantee a faster computation.
	Truthy task requests calculate the leaf count before the zero-dimension special case.

	Output Files
	------------
	`saveTotalFAILearly` writes and reads a test value before counting. The test file remains
	in place until the count is saved. `saveTotal` attempts fallback output if the final write
	fails.

	Parameters
	----------
	mapShape : Sequence[int]
		A sequence containing the positive integer length of each dimension of the map to be folded.
	pathLikeWrite : PathLike[str] | None = None
		A filename, a path of only directories, or a path with directories and a filename to which
		`countFolds` will write the total. If `pathLikeWrite` is a path of only directories,
		`countFolds` creates a filename based on the map dimensions.
	computationDivisions : int | str | None = None
		Whether and how to divide the computational work.
		- `None`: no division of the computation into tasks.
		- `int`: into how many tasks `countFolds` will divide the computation. The values 0 or 1 are
		identical to `None`. It is mathematically impossible to divide the computation into more tasks
		than the map's total leaves.
		- 'maximum': divides the computation into `totalLeaves`-many tasks.
		- 'cpu': divides the computation into the number of available CPUs.
	CPUlimit : bool | float | int | None = None
		If relevant, whether and how to limit the number of processors `countFolds` will use.
		- `False`, `None`, or `0`: No limits on processor usage; uses all available processors. All
		other values will potentially limit processor usage.
		- `True`: Yes, limit the processor usage; limits to 1 processor.
		- `int >= 1`: The maximum number of available processors to use.
		- `0 < float < 1`: The maximum number of processors to use expressed as a fraction of
		available processors.
		- `-1 < float < 0`: The number of processors to *not* use expressed as a fraction of available
		processors.
		- `int <= -1`: The number of available processors to *not* use.
		- If the value of `CPUlimit` is a `float` greater than 1 or less than -1, `countFolds`
		truncates the value to an `int` with the same sign as the `float`.
	flow : Literal['pNxN', 'daoOfMapFolding', 'daoOfMapFoldingNumba', 'numba', 'theorem2', 'theorem2Numba'] | LiteralString | None = None
		My stupid way of selecting the version of the algorithm to use in the computation. There are
		certainly better ways to do this, but I have not yet solved this issue.
	suffix : str = ".totalFolds"
		Filename suffix when saving is enabled.

	Returns
	-------
	totalFolds : int
		Number of distinct ways to fold a map of the given dimensions.

	Using `computationDivisions`
	----------------------------
	You probably do not want to divide your computation into tasks.

	Dividing the algorithm into tasks is inherently inefficient: between 50% and 90% of the work done
	by every task must be done by each task. In some cases, you will increase the total computation
	time, but if you improve the computation time, it will only change by -10 to -50% depending on (at
	the very least) the ratio of the map dimensions, the number of leaves, and the ratio of
	`totalLeaves` to logicalCores.

	If an undivided computation would take 10 hours on your computer, for example, the computation
	will take at least 5 hours, you might reduce the time to 9 hours, but most of the time, you will
	increase the computation time. If logicalCores >= `totalLeaves`, the computation will probably be
	faster. If logicalCores <= 2 * `totalLeaves`, it will almost certainly be slower.
	"""
	mapShape = validateMapShape(mapShape)

	#================== task division instructions ================================================

	if computationDivisions:  # ty: ignore[truthiness-test-of-none-union]
		concurrencyLimit: int = defineProcessorLimit(CPUlimit, settingsPackage.concurrencyPackage)
		taskDivisions: int = getTaskDivisions(computationDivisions, concurrencyLimit, getTotalLeaves(mapShape))
	else:
		concurrencyLimit = 1
		taskDivisions = 0

	#================== memorialization instructions ==============================================

	if pathLikeWrite is None:
		pathFilenameTotalFolds: Path | None = None
	else:
		pathFilenameTotalFolds = saveTotalFAILearly(resolvePathLikeWrite(pathLikeWrite, makePathFilenameFolds(mapShape, PurePath(), suffix=suffix)))

	#================== Algorithm version =========================================================

	if 0 in mapShape:
		""" I don't think 0 is a valid number of panels in a dimension. I think some offset values on OEIS are wrong.
		| oeisID  | offset | mapShape                      | Equivalencies to offset 1            |
		| ------- | ------ | ----------------------------- | ------------------------------------ |
		| A000136 | 1      | (1,) or (1, 1)                |                                      |
		| A001415 | 0      | (2, 0)                        | a(1) = A000136(2), a(2) = A001418(2) |
		| A001416 | 0      | (3, 0)                        | a(1) = A000136(3), a(3) = A001418(3) |
		| A001417 | 0      | Let p ∈ {2}. ∴ (p,) * 0 or () | a(1) = A000136(2), a(2) = A001418(2) |
		| A001418 | 1      | (1, 1)                        |                                      |
		| A195646 | 0      | Let p ∈ {3}. ∴ (p,) * 0 or () | a(1) = A000136(3), a(2) = A001418(3) |
		"""
		totalFolds = 1
	elif 1 < taskDivisions:
		from mapFolding.synthesized.countParallelNumba import doTheNeedful

		mapFoldingParallelState: StateMapFoldingParallel = StateMapFoldingParallel(mapShape, taskDivisions=taskDivisions)

		# IMPROVEMENT Figure out a better place to document this. `boxOfStatesParallel` exists so you can research the parallel computation.
		totalFolds, _boxOfStatesParallel = doTheNeedful(mapFoldingParallelState, concurrencyLimit)

	elif flow == 'pNxN' and len(mapShape) == 2 and mapShape[0] == mapShape[1]:
		from mapFolding.synthesized.pNxNNumba import doTheNeedful

		mapFoldingNxNState: StateMapFoldingNxN = StateMapFoldingNxN(mapShape)
		totalFolds, _boxOfStatesNxN = doTheNeedful(mapFoldingNxNState, defineProcessorLimit(CPUlimit, settingsPackage.concurrencyPackage))

	else:
		if flow == 'daoOfMapFolding':
			from mapFolding.algorithms.daoOfMapFolding import doTheNeedful
		elif flow == 'daoOfMapFoldingNumba':
			from mapFolding.synthesized.daoOfMapFoldingNumba import doTheNeedful
		elif flow == 'numba':
			from mapFolding.synthesized.inlineNumba import doTheNeedful
		elif any(map((2).__lt__, mapShape)) or mapShapeIs2上nDimensions(mapShape, youMustBeDimensionsTallToRideThis=2):
			match flow:
				case 'theorem2Numba':
					from mapFolding.synthesized.theorem2Numba import doTheNeedful
				case 'theorem2' | _:
					from mapFolding.synthesized.theorem2 import doTheNeedful
		else:
			from mapFolding.algorithms.daoOfMapFolding import doTheNeedful

		mapFoldingState: StateMapFolding = StateMapFolding(mapShape)
		mapFoldingState = doTheNeedful(mapFoldingState)
		totalFolds = mapFoldingState.totalFolds

	#================== Follow memorialization instructions =======================================

	if pathFilenameTotalFolds is not None:
		saveTotal(pathFilenameTotalFolds, totalFolds)

	return totalFolds

def countFoldsSymmetric(mapShape: tuple[int, ...], flow: LiteralString | Literal['algorithm', 'algorithmNumba', 'asynchronous', 'matrixAxisPileDeadEnd', 'matrixAxisPileDeadEndOrbit', 'matrixAxisStrip', 'matrixAxisStripOrbit', 'matrixAxisStripOrbitNumba', 'prune', 'pruneTheorem2', 'pruneTheorem2Numba', 'theorem2', 'theorem2Numba', ''] = '', pathLikeWrite: PathLike[str] | None = None, *, CPUlimit: ConcurrencyLimit = None, suffix: str = ".totalFolds") -> int:
	"""Count foldings constrained by rotational symmetry.

	(AI generated docstring)

	You can use this function to count the symmetric foldings described by OEIS A007822 [1].
	For sequence index `n`, supply strip dimensions `(1, 2 * n)`. The algorithm uses this even strip
	shape although the sequence describes symmetric foldings of an odd-length strip.

	Symmetry
	--------
	A folding is symmetric when the exchange of each leaf `x` with `totalLeaves - x` reverses the
	circular order of the leaves. The circular order includes leaf 0, the sentinel, which is exchanged
	with leaf `totalLeaves`. Only the foldings with leaf 1 first are examined.

	For an even number of leaves, `'algorithm'` returns half of the symmetric foldings, as A007822
	requires. If their number is odd, as for `(6, 2)`, which has 5, the half is rounded up. For an odd
	number of leaves, `'algorithm'` returns all of the symmetric foldings, such as 10 for `(1, 9)`.

	Restricted Flows
	----------------
	The `'theorem2…'`, `'pruneTheorem2…'`, and `'matrixAxis…'` flows accept only a strip with an even
	number of leaves, such as `(1, 2 * n)`. `'algorithm'`, `'algorithmNumba'`, `'asynchronous'`, and
	`'prune'` accept every map.

	The Theorem 2 flows separate the foldings into two groups: leaf 2 is before leaf 3, or leaf 3 is
	before leaf 2. They count the symmetric foldings of one group and use the result for both groups.

	- The map must be a strip. For other maps, the groups can have different sizes. For example,
		`(4, 3)` has 3 symmetric foldings in one group and 1 in the other. The groups have equal sizes
		for every strip with 4 to 12 leaves.
	- The number of leaves must be even. For an odd number, each symmetric folding counts as 2,
		but the function that finds the first folding already divides that 2 by 2. The result is 1 too
		small.

	The `'matrixAxis…'` flows count symmetric meanders, which correspond to the foldings of such a
	strip.

	Output Files
	------------
	`mapFolding.kitFilesystem.saveTotalFAILearly` leaves a test file before counting.
	`mapFolding.kitFilesystem.saveTotal` replaces the test value with the completed count and
	attempts fallback output if the final write fails.

	Parameters
	----------
	mapShape : tuple[int, ...]
		Strip dimensions for the symmetric-folding calculation.
	flow : LiteralString = 'algorithm'
		Algorithm preference. The empty string and unrecognized values select `'algorithm'`. See
		Restricted Flows.

		- `'algorithm'`: make every folding, and test each complete folding for symmetry.
		- `'algorithmNumba'`: `'algorithm'`, compiled with Numba.
		- `'asynchronous'`: `'algorithm'`, with the symmetry tests in concurrent workers.
		- `'prune'`: test each inserted leaf, and discard a folding as soon as it is asymmetric.
			`mapFolding.algorithms.foldsSymmetric` explains why no symmetric folding is lost.
		- `'theorem2'`: count one of the two groups of Theorem 2.
		- `'theorem2Numba'`: `'theorem2'`, compiled with Numba.
		- `'pruneTheorem2'`, `'pruneTheorem2Numba'`: the same two variants of `'prune'`.
			`'pruneTheorem2Numba'` is the fastest flow that makes foldings one at a time.
		- `'matrixAxisStrip'`, `'matrixAxisPileDeadEnd'`: count the halves of symmetric meanders
			with a transfer matrix. The strip flow cuts each meander across the strip, and the pile
			flow cuts along the road. `mapFolding.algorithms.matrixAxis` explains the cuts.
		- `'matrixAxisStripOrbit'`, `'matrixAxisPileDeadEndOrbit'`: the same counts, but a half
			and its reflection share one entry.
		- `'matrixAxisStripOrbitNumba'`: `'matrixAxisStripOrbit'`, compiled with Numba, with the
			halves divided among concurrent workers. This is the fastest flow for a long strip.
	pathLikeWrite : PathLike[str] | None = None
		Optional output file or existing directory. `None` disables saving.
	CPUlimit : ConcurrencyLimit = None
		Processor preference interpreted by `mapFolding.beDRY.defineProcessorLimit` only for
		`'asynchronous'` and `'matrixAxisStripOrbitNumba'`.
	suffix : str = ".totalFolds"
		Filename suffix when saving is enabled.

	Returns
	-------
	symmetricFolds : int
		For an even number of leaves, half of the symmetric foldings, rounded up. For an odd number of
		leaves, all of the symmetric foldings.

	Raises
	------
	NotImplementedError
		If `flow` is restricted and `mapShape` is not a strip with an even number of leaves. The
		function raises the exception before it creates an output file.

	Examples
	--------
	The runner in `easyRun/countFoldsSymmetric.py` supplies algorithm and processor preferences.

		```python
		totalFolds = countFoldsSymmetric(mapShape, flow, pathLikeWrite, CPUlimit=CPUlimit)
		```

	References
	----------
	[1] OEIS A007822, number of symmetric foldings of an odd-length stamp strip.
		https://oeis.org/A007822
	"""
	mapShape = validateMapShape(mapShape)

	#================== Restricted flows ==========================================================

	match flow:
		case ('matrixAxisPileDeadEnd' | 'matrixAxisPileDeadEndOrbit' | 'matrixAxisStrip' | 'matrixAxisStripOrbit'
			| 'matrixAxisStripOrbitNumba' | 'pruneTheorem2' | 'pruneTheorem2Numba' | 'theorem2' | 'theorem2Numba'
			) if max(mapShape) < getTotalLeaves(mapShape) or getTotalLeaves(mapShape) % 2:
			message: str = (f"`{flow = }` is restricted to a strip with an even number of leaves, such as `mapShape` = (1, 2 * n), but I received "
				f"`{mapShape = }`. This flow uses relations that are true only for such a strip, so it could return a wrong count. "
				"`flow = 'algorithm'` counts every map.")
			raise NotImplementedError(message)
		case _:
			pass

	#================== memorialization instructions ==============================================

	if pathLikeWrite is None:
		pathFilenameTotalFolds: Path | None = None
	else:
		pathFilenameTotalFolds = saveTotalFAILearly(resolvePathLikeWrite(pathLikeWrite, makePathFilenameFolds(mapShape, PurePath(), suffix=suffix)))

	#================== Algorithm version -------------------------------------------------

	if flow == 'asynchronous':
		from mapFolding.synthesized.mapFoldingSymmetric.asynchronous import doTheNeedful

		totalFolds = doTheNeedful(StateMapFoldingSymmetric(mapShape), defineProcessorLimit(CPUlimit)).symmetricFolds
	elif flow == 'matrixAxisStrip':
		from mapFolding.synthesized.matrixMeanders.matrixAxisStrip import doTheNeedful
		totalFolds = doTheNeedful(StateMeandersAxis(max(mapShape) // 2 - 1, 'strip')).totalMeanders
	elif flow == 'matrixAxisStripOrbit':
		from mapFolding.synthesized.matrixMeanders.matrixAxisStripOrbit import doTheNeedful
		totalFolds = doTheNeedful(StateMeandersAxis(max(mapShape) // 2 - 1, 'strip')).totalMeanders
	elif flow == 'matrixAxisStripOrbitNumba':
		from mapFolding.synthesized.matrixMeanders.matrixAxisStripOrbitNumba import doTheNeedful
		totalFolds = doTheNeedful(StateMeandersAxis(max(mapShape) // 2 - 1, 'strip'), defineProcessorLimit(CPUlimit)).totalMeanders
	elif flow == 'matrixAxisPileDeadEnd':
		from mapFolding.synthesized.matrixMeanders.matrixAxisPileDeadEnd import doTheNeedful
		totalFolds = doTheNeedful(StateMeandersAxis(max(mapShape) // 2 - 1, 'pileDeadEnd')).totalMeanders
	elif flow == 'matrixAxisPileDeadEndOrbit':
		from mapFolding.synthesized.matrixMeanders.matrixAxisPileDeadEndOrbit import doTheNeedful
		totalFolds = doTheNeedful(StateMeandersAxis(max(mapShape) // 2 - 1, 'pileDeadEnd')).totalMeanders
	else:
		match flow:
			case 'algorithmNumba':
				from mapFolding.synthesized.mapFoldingSymmetric.algorithmNumba import doTheNeedful
			case 'prune':
				from mapFolding.synthesized.mapFoldingSymmetric.prune import doTheNeedful
			case 'pruneTheorem2':
				from mapFolding.synthesized.mapFoldingSymmetric.pruneTheorem2 import doTheNeedful
			case 'pruneTheorem2Numba':
				from mapFolding.synthesized.mapFoldingSymmetric.pruneTheorem2Numba import doTheNeedful
			case 'theorem2':
				from mapFolding.synthesized.mapFoldingSymmetric.theorem2 import doTheNeedful
			case 'theorem2Numba':
				from mapFolding.synthesized.mapFoldingSymmetric.theorem2Numba import doTheNeedful
			case 'algorithm' | _:
				from mapFolding.synthesized.mapFoldingSymmetric.algorithm import doTheNeedful

		symmetricState: StateMapFoldingSymmetric = StateMapFoldingSymmetric(mapShape)

		symmetricState = doTheNeedful(symmetricState)
		totalFolds = symmetricState.symmetricFolds

	#================== Follow memorialization instructions =======================================

	if pathFilenameTotalFolds is not None:
		saveTotal(pathFilenameTotalFolds, totalFolds)

	return totalFolds

def countMeanders(
	kind: Literal['closed', 'meander shapes', 'meanders', 'semi', 'symmetric'] | LiteralString | None = None
	, n: int | None = None
	, flow: Literal['matrixMeanders', 'matrixNumPy', 'matrixPandas', 'matrixPolars', 'prune', 'pruneNumPy', 'prunePandas'
		, 'matrixAxisPile', 'matrixAxisPileDeadEnd', 'matrixAxisPileDeadEndOrbit', 'matrixAxisPileNumPy', 'matrixAxisPileOrbit'
		, 'matrixAxisStripGap', 'matrixAxisStripGapOrbit'] | LiteralString | None = None
	, pathLikeWrite: PathLike[str] | None = None
	, *
	, state: StateMeanders | None = None
	, CPUlimit: ConcurrencyLimit = None
	, suffix: str = ".countTotal"
) -> StateMeanders:
	"""Compute a meander sequence term for `kind` and `n`, or continue `state`.

	(AI generated docstring)

	You can use this function to count meanders or semi-meanders and inspect the completed computation
	state. An existing `state` takes precedence over `kind` and `n`. This function returns
	`mapFolding.dataBaskets.StateMeanders`; read the completed count from `state.totalMeanders`.

	State and Output
	----------------
	This function constructs `mapFolding.dataBaskets.StateMeanders` when `state` is absent.
	The semi-meander case at index one returns the initialized state without running a counting
	algorithm. Providing a save path performs a test write with
	`mapFolding.kitFilesystem.saveTotalFAILearly` before counting and writes the completed total
	through `mapFolding.kitFilesystem.saveTotal`.

	Parameters
	----------
	kind : Literal['closed', 'meander shapes', 'meanders', 'semi', 'symmetric'] | LiteralString | None = None
		Meander family, OEIS identifier, or common name when `state` is absent. `'closed'`
		constructs a meander state at the transformed index `2 * n - 1`. `'symmetric'` counts
		symmetric meander shapes (A223096). `'meander shapes'` counts meander shapes (A077055)
		from the open meanders at `n` with 2 * A077055(n) = A005316(n) + A005316(n / 2) for even `n`
		and 4 * A077055(n) = A005316(n) + 2 * A223096((n - 1) / 2) for odd `n` above one; `flow`
		selects the implementation for each part, and other parts use their default
		implementation. The completed state holds the A077055 term in `countAddend`.
	n : int | None = None
		Sequence index when `state` is absent. This function does not validate the index range.
	flow : Literal['matrixMeanders', 'matrixNumPy', 'matrixPandas', 'matrixPolars', 'prune', 'pruneNumPy', 'prunePandas'] | LiteralString | None = None
		Counting implementation. Pruning variants use known diagonal contributions. `None`,
		`'matrixMeanders'`, and unrecognized values select the source transfer algorithm.
	pathLikeWrite : PathLike[str] | None = None
		Optional output file or existing directory. `None` disables saving.
	state : StateMeanders | None = None
		Initialized computation state. When supplied, `state.kind` and `state.n` replace the
		corresponding arguments.
	CPUlimit : ConcurrencyLimit = None
		Accepted by the shared counting interface; this function does not use the value.
	suffix : str = ".countTotal"
		Filename suffix when saving is enabled.

	Returns
	-------
	stateCompleted : StateMeanders
		Completed or updated state. Read the total from `stateCompleted.totalMeanders`.

	Raises
	------
	TypeError
		If `state` is absent and either `kind` or `n` is `None`.

	Examples
	--------
	The runner in `easyRun/countMeanders.py` can continue an existing state.

		```python
		state = countMeanders(kind, n, flow, pathLikeWrite, state=state)
		```

	"""
	#================== memorialization instructions ==============================================

	if state is not None:
		kind = state.kind
		n = state.n
	else:
		if kind is None or n is None:
			message: str = 'kind and n are required when state is None.'
			raise TypeError(message)
		from mapFolding.oeis import getMetadata, oeisName

		oeisID: OEISid = oeisName(kind)
		(kind,) = set(getMetadata(oeisID)['boxOfCommonNames']).intersection({'closed', 'meander shapes', 'meanders', 'semi', 'symmetric'})

		if kind == 'closed':
			state = StateMeanders(2 * n - 1, 'meanders')
		elif kind == 'meander shapes':
			state = StateMeanders(n, 'meanders')
		elif kind == 'symmetric':
			match flow:
				case 'matrixAxisPileDeadEnd' | 'matrixAxisPileDeadEndOrbit':
					state = StateMeandersAxis(n, 'pileDeadEndOutward')
				case 'matrixAxisStripGap' | 'matrixAxisStripGapOrbit':
					state = StateMeandersAxis(n, 'stripGap')
				case _:
					state = StateMeandersAxis(n, 'pile')
		else:
			state = StateMeanders(n, kind)

	if pathLikeWrite is None:
		pathFilenameCountTotal: Path | None = None
	else:
		pathFilenameCountTotal = saveTotalFAILearly(resolvePathLikeWrite(pathLikeWrite, makePathFilename(PurePath(), kind, str(n), suffix=suffix)))

	_concurrencyLimit: int = defineProcessorLimit(CPUlimit, 'numba')

	#================== Algorithm selection and execution =========================================

	if isinstance(state, StateMeandersAxis):
		match flow:
			case 'matrixAxisPileDeadEnd':
				from mapFolding.synthesized.matrixMeanders.matrixAxisPileDeadEnd import doTheNeedful
			case 'matrixAxisPileDeadEndOrbit':
				from mapFolding.synthesized.matrixMeanders.matrixAxisPileDeadEndOrbit import doTheNeedful
			case 'matrixAxisPileNumPy':
				from mapFolding.synthesized.matrixMeanders.matrixAxisPileNumPy import doTheNeedful
			case 'matrixAxisPileOrbit':
				from mapFolding.synthesized.matrixMeanders.matrixAxisPileOrbit import doTheNeedful
			case 'matrixAxisStripGap':
				from mapFolding.synthesized.matrixMeanders.matrixAxisStripGap import doTheNeedful
			case 'matrixAxisStripGapOrbit':
				from mapFolding.synthesized.matrixMeanders.matrixAxisStripGapOrbit import doTheNeedful
			case 'matrixAxisPile' | _:
				from mapFolding.synthesized.matrixMeanders.matrixAxisPile import doTheNeedful

		state = doTheNeedful(state)
	elif kind == 'meander shapes':
		if state.kind != kind:
			countMeandersOpen: int = countMeanders(flow=flow, state=state).totalMeanders
			if n % 2 == 0:
				countMeanderShapes: int = (countMeandersOpen + countMeanders('meanders', n // 2, flow).totalMeanders) // 2
			elif n == 1:
				countMeanderShapes = countMeandersOpen
			else:
				countMeanderShapes = (countMeandersOpen + 2 * countMeanders('symmetric', n // 2, flow).totalMeanders) // 4
			state.kind = kind
			state.lookupMeanders = {}
			state.countAddend = countMeanderShapes
	elif kind != 'semi' or n != 1:
		match flow:
			case 'prune':
				from mapFolding.synthesized.matrixMeanders.prune import doTheNeedful
			case 'pruneNumPy':
				from mapFolding.synthesized.matrixMeanders.pruneNumPy import doTheNeedful
			case 'prunePandas':
				from mapFolding.synthesized.matrixMeanders.prunePandas import doTheNeedful
			case 'matrixNumPy':
				from mapFolding.algorithms.matrixMeandersNumPy import doTheNeedful
			case 'matrixPandas':
				from mapFolding.algorithms.matrixMeandersPandas import doTheNeedful
			case 'matrixPolars':
				from mapFolding.algorithms.matrixMeandersPolars import doTheNeedful
			case 'matrixMeanders' | _:
				from mapFolding.algorithms.matrixMeanders import doTheNeedful

		state = doTheNeedful(state)
	countTotal: int = state.totalMeanders

	#================== Follow memorialization instructions =======================================

	if pathFilenameCountTotal is not None:
		saveTotal(pathFilenameCountTotal, countTotal)

	return state

def enumerateSequences(
	n: int
	, kind: LiteralString | Literal['stamps', 'stamps blank', 'meanders', 'meander shapes', 'semi', 'semi-meanders symmetric'] | None = None
	, flow: Literal['permutations'] | None = None
	, pathLikeWrite: PathLike[str] | None = None
	, *
	, CPUlimit: ConcurrencyLimit = None
	, suffix: str = '.permutations'
) -> list[Folding]:
	"""Generate stamp-folding or meander permutations at sequence index `n`.

	(AI generated docstring)

	You can use this function to obtain the permutations for a selected sequence. Providing
	`pathLikeWrite` also saves the list to a new file.

	Output Files
	------------
	Path resolution creates missing parent directories. Before computation,
	`mapFolding.kitFilesystem.saveTotalFAILearly` rejects an existing output file with
	`FileExistsError`, then writes and reads a test integer for a new file. The test integer
	remains in the output file if subsequent computation fails. Successful permutation
	enumeration replaces the test integer with one comma-separated record per folding through
	`mapFolding.kitFilesystem.writeAlbum`.

	Semi-meander Permutations
	-------------------------
	When you enumerate semi-meanders with the permutation algorithm and do not supply
	`pathLikeWrite`, the semi-meanders of `n` leaves are the foldings of the 1 × `n` map with leaf
	1 in the first pile, and `enumerateSequences` writes them to the file `p1x{n}.permutations` in
	`settingsPackage.Z0Z_pathHuggingFace`, the local copy of `settingsPackage.repositoryDataRoot`. Before computing,
	`mapFolding.kitHuggingFace.locatePathFAILearly` raises `FileExistsError` if that file exists in
	the local copy or in the repository. Asking the repository requires a connection unless you set
	the environment variable `HF_HUB_OFFLINE` to `1`. Nothing uploads the file automatically.

	Concurrency
	-----------
	The permutation algorithms use worker processes when the index passed to the algorithm is
	18 or more (`nConcurrencyHARDCODED = 18`) and more than one worker is allowed. That index
	is the sequence index `n` for `'meanders'`, `'meander shapes'`, `'stamps'`, `'stamps blank'`
	and `'semi-meanders symmetric'`, and `n - 1` for `'semi'`. The `'stamps'` and
	`'stamps blank'` algorithms enumerate `n - 1` crossings, so their worker pool starts at
	sequence index 18, with 17 crossings. A script on Windows must call `enumerateSequences`
	under `if __name__ == '__main__':` when it runs at those sizes, because each worker
	re-imports the main module.

	While it makes the album, `enumerateSequences` pauses the garbage collector of the
	process when it is enabled and enables it again when the computation finishes. The
	tuples of an album cannot form a cycle, but the garbage collector would examine them
	repeatedly as the album grows.

	Parameters
	----------
	n : int
		Sequence index.
	kind : LiteralString | Literal['stamps', 'stamps blank', 'meanders', 'meander shapes', 'semi', 'semi-meanders symmetric'] | None = 'semi'
		Sequence family.
	flow : Literal['permutations'] | None = 'permutations'
		`'permutations'` generates a list for any supported family.
	pathLikeWrite : PathLike[str] | None = None
		New output filename or existing output directory. `None` skips all file output, except for
		the semi-meander permutations described in "Semi-meander Permutations". An existing directory
		receives a filename formed from the canonical family name, `n`, and `suffix`. Relative file
		paths resolve under the default job directory.
	CPUlimit : ConcurrencyLimit = None
		Limit on worker processes. It has the same meaning as in `countFolds`: `None` uses all
		available processors, `True` limits to one processor, an `int` of at least 1 sets the
		maximum number of workers, and a `float` between -1 and 1 is a fraction of available
		processors to use or not use.
	suffix : str = '.album'
		Suffix for a generated filename. An explicit filename keeps its supplied suffix. This
		parameter does not select the output format.

	Returns
	-------
	album : list[Folding]
		List of leaf-label tuples in generation order. Each tuple lists leaf labels by pile position.

	Raises
	------
	ArithmeticError
		If `n` is below the sequence family's OEIS offset.

	Examples
	--------
	The script `easyRun/enumeratePermutations.py` supplies the computation choices with this call.

		```python
		album: list[Folding] = enumerateSequences(n, kind, flow, pathLikeWrite)
		```

	"""
	from mapFolding.oeis import getMetadata, oeisName

	if kind is None:
		kind = 'semi'
	oeisID: OEISid = oeisName(kind)
	(kind,) = set(getMetadata(oeisID)['boxOfCommonNames']).intersection({'meanders', 'meander shapes', 'semi', 'semi-meanders symmetric', 'stamps', 'stamps blank'})
	offset: int = getMetadata(oeisID)['offset']
	if n < offset:
		message: str = f"I received `{n = }`, but `{kind = }` is not defined for values below `{offset = }`."
		raise ArithmeticError(message)

	#================== memorialization instructions ==============================================

	relativePath: PurePath = makePathFilename(PurePath(), kind, str(n), suffix=suffix)
	if kind in {'semi', 'stamps'}:
		relativePath = makePathFilenameFolds((1, n), PurePath(), suffix=suffix)
	pathFilenameAlbum: Path | None = None
	if pathLikeWrite is not None:
		pathFilenameAlbum = saveTotalFAILearly(resolvePathLikeWrite(pathLikeWrite, relativePath))

	#================== Algorithm selection and execution =========================================

	match kind:
		case 'meanders' | 'meander shapes':
			from mapFolding.algorithms.permutationsMeanders import doTheNeedful

			album: list[Folding] = doTheNeedful(n, equivalenceClasses=kind == 'meander shapes', CPUlimit=CPUlimit)
		case 'stamps' | 'stamps blank':
			from mapFolding.synthesized.permutations.permutationsStamps import doTheNeedful

			album = doTheNeedful(n, equivalenceClasses=kind == 'stamps blank', CPUlimit=CPUlimit)
		case 'semi-meanders symmetric':
			from mapFolding.synthesized.permutations.permutationsSemi import doTheNeedful

			album = doTheNeedful(n, symmetric=True, CPUlimit=CPUlimit)
		case 'semi' | _:
			from mapFolding.synthesized.permutations.permutationsSemi import doTheNeedful

			album = doTheNeedful(n - 1, symmetric=False, CPUlimit=CPUlimit)

	#================== Follow memorialization instructions =======================================

	if pathFilenameAlbum is not None:
		#=SIN= `sorted`: a `.permutations` file has sorted rows, and the algorithms return `album` in the order of generation.
		foldings: 形Array2Duint8 = numpy.array(sorted(album), dtype=numpy.uint8)
		partsFoldings: Iterable[tuple[形PartFoldings, Iterable[形Array2Duint8]]] = (('everyFolding', (foldings,)),)
		if kind in {'semi', 'stamps'}:
			partsFoldings = makePartsFoldings(foldings, (1, n))
		writePermutations(partsFoldings, foldings.shape[1], pathFilenameAlbum)

	return album
