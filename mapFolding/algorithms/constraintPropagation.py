"""Enumerate folding representatives with a constraint solver.

(AI generated docstring)

You can model pile assignments, leaf ordering, and forbidden crease crossings with the OR-Tools CP-SAT
solver. CP-SAT enumerates the solutions of one model in one thread, so the entry points deconstruct
piles into disjoint permutation spaces and solve each permutation space in a separate worker process.

Contents
--------
Functions
	collectAlbum
		Collect the folding representatives of a map in an album.
	count
		Solve one permutation space and collect its folding representatives.
	deconstructPilesForTasks
		Deconstruct piles until the permutation spaces are numerous enough to share among workers.
	doTheNeedful
		Count folding representatives across concurrently solved permutation spaces.
	deconstructFoldingsAfter
		Deconstruct a permutation space into permutation spaces of the foldings after a folding.
	solvePermutationSpaces
		Solve permutation spaces concurrently, and solve again the branches of each one that `count` deconstructs.

"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from functools import cache
from hashlib import blake2b
from humpy_cytoolz import compose, identity, last
from itertools import chain, pairwise, product as CartesianProduct
from mapFolding import leafOrigin, pileOrigin
from mapFolding.beDRY import defineProcessorLimit, mapShapeIs2上nDimensions, mapShapeLengthsAreEqual, validateMapShape
from mapFolding.choicesLeaf import getIteratorOfLeaves, getLookupChoicesLeaf
from mapFolding.creases import getLeavesCreaseAnte, getLeavesCreasePost
from mapFolding.dataBaskets import PermutationSpace, StateElimination
from mapFolding.kitFilesystem import getPathRootJobDEFAULT, makePathFilename, makePathFilenameFolds, streamAlbum, writeAlbum
from mapFolding.kitHuggingFace import locatePathFAILearly
from mapFolding.leafDomains import getDomainLeaf
from mapFolding.measure import 工dimensionTail, 工dimension首零
from mapFolding.reduceIt import boxOfFunctionsReductionDEFAULT
from mapFolding.theSSOT import settingsPackage
from math import factorial, inf, prod
from more_itertools import first, locate, partition
from operator import attrgetter, methodcaller
from ortools.sat.python import cp_model
from pathlib import Path, PurePosixPath
from tqdm import tqdm
from typing import TYPE_CHECKING
from Z0Z_tools import DOTvalues

if TYPE_CHECKING:
	from collections.abc import Callable, Iterable, Iterator
	from hunterMakesPy import ConcurrencyLimit
	from mapFolding.theTypes import Folding, Leaf, Pile

def count(state: StateElimination, secondsLimit: float = inf) -> StateElimination:
	"""Solve one permutation space and collect its folding representatives.

	(AI generated docstring)

	You can enumerate solutions of `state.permutationSpace` with the OR-Tools CP-SAT solver. You
	receive the same `state` with its representative count and folding collection replaced by the solver
	results and its symmetry multipliers recorded.

	Search restrictions
	-------------------
	You pin the origin leaf at the origin pile, order leaves for repeated dimension lengths, and forbid
	crease crossings. For maps whose dimension lengths are all two, you apply additional domain,
	ordering, and adjacency constraints. You can apply a factor-of-two symmetry restriction for a
	dimension longer than two when the dimension symmetry multiplier remains one.

	Crease crossings
	----------------
	One solver Boolean represents the pile order of each pair of leaves, and every clause that forbids
	a crease crossing shares those Booleans.

	Solver completion
	-----------------
	The solver branches on the piles in pile order and tries the smaller leaf first, so it finds the
	solutions in lexicographic order. If the solver enumerates every solution within `secondsLimit`, you
	receive the solutions. Otherwise, you receive the solutions that the solver found, and
	`state.boxOfPermutationSpace` holds permutation spaces of the solutions after the last one, from
	`deconstructFoldingsAfter`. If the solver found no solution, or found solutions out of lexicographic
	order, you receive no solutions, and `state.boxOfPermutationSpace` holds the branches of
	`state.permutationSpace` from `deconstructPilesForTasks`.

	Parameters
	----------
	state : StateElimination
		Elimination state whose workbench permutation space supplies a leaf or leaf choices for every pile.
	secondsLimit : float = inf
		Time that the solver can spend before it stops and you receive branches instead of solutions.

	Returns
	-------
	state : StateElimination
		The same state with symmetry multipliers, `groupsOfFolds`, and `boxOfFolding` updated, and with
		`boxOfPermutationSpace` holding the permutation spaces of any solutions that the solver did not reach.

	"""
	model = cp_model.CpModel()

	boxOfLeavesInPileOrder: list[cp_model.IntVar] = [model.new_int_var(pileOrigin, state.pileLast, f"leafInPile[{pile}]") for pile in range(state.totalLeaves)]
	boxOfPilingsInLeafOrder: list[cp_model.IntVar] = [model.new_int_var(leafOrigin, state.leafLast, f"pileOfLeaf[{leaf}]") for leaf in range(state.totalLeaves)]
	model.add_inverse(boxOfLeavesInPileOrder, boxOfPilingsInLeafOrder)

#======== Manual concurrency and targeted constraints ============================
	leavesPinned, pilesUndetermined = state.permutationSpace.bifurcate()
	for aPile, aLeaf in leavesPinned.items():
		model.add(boxOfLeavesInPileOrder[aPile] == aLeaf)

	for aPile, choicesLeaf in pilesUndetermined.items():
		model.add_allowed_assignments([boxOfLeavesInPileOrder[aPile]], list(zip(getIteratorOfLeaves(choicesLeaf))))

#======== Lunnon Theorem 2(a): `totalFolds` is divisible by `totalLeaves` ============================
	model.add(boxOfLeavesInPileOrder[pileOrigin] == leafOrigin)

#======== Lunnon Theorem 4: "G(p^d) is divisible by d!p^d." ============================

	for indicesSameDimensionLength in mapShapeLengthsAreEqual(state.mapShape):
		state.Theorem4Multiplier *= factorial(len(indicesSameDimensionLength))
		for 次k, 次r in pairwise(indicesSameDimensionLength):
			model.add(boxOfPilingsInLeafOrder[state.mapShapeProducts[次k]] < boxOfPilingsInLeafOrder[state.mapShapeProducts[次r]])

#======== Rules for 2^n-dimensional maps ============================

	if mapShapeIs2上nDimensions(state.mapShape):
		#=SIN= `for` loops: CP-SAT requires one ordering constraint for each constrained leaf pair.
		for leaf in range(state.mapShapeProducts[1], state.totalLeaves):
			dimensionHead: int = 工dimension首零(leaf)
			leafStep: int = state.mapShapeProducts[dimensionHead]
			for leafTail in filter(leaf.__ne__, range(leafStep, state.totalLeaves, leafStep)):
				model.add(boxOfPilingsInLeafOrder[leaf] < boxOfPilingsInLeafOrder[leafTail])

			dimensionTail: int = 工dimensionTail(leaf)
			if 0 < dimensionTail:
				for leafHead in range(leafOrigin, state.mapShapeProductsSums[dimensionTail]):
					model.add(boxOfPilingsInLeafOrder[leafHead] < boxOfPilingsInLeafOrder[leaf])

		lookupLeavesAtPile: dict[Pile, frozenset[Leaf]] = {pile: frozenset([leaf]) for pile, leaf in leavesPinned.items()}
		lookupLeavesAtPile.update({pile: frozenset(getIteratorOfLeaves(choicesLeaf)) for pile, choicesLeaf in pilesUndetermined.items()})

		#=SIN= `for` loop: CP-SAT requires one adjacency table for each pair of consecutive piles.
		for pile, pileNext in pairwise(range(state.totalLeaves)):
			model.add_allowed_assignments([boxOfLeavesInPileOrder[pile], boxOfLeavesInPileOrder[pileNext]]
				, [(leaf, leafCreasePost)
					for leaf in lookupLeavesAtPile[pile]
					for leafCreasePost in lookupLeavesAtPile[pileNext].intersection(getLeavesCreasePost(state, leaf))
					if leaf in getLeavesCreaseAnte(state, leafCreasePost)]
			)

		for aLeaf in frozenset(range(state.totalLeaves)).difference(DOTvalues(leavesPinned)):
			model.add_allowed_assignments([boxOfPilingsInLeafOrder[aLeaf]], zip(getDomainLeaf(state, aLeaf)))

#======== Lunnon Theorem 2(b): "If some [dimensionLength in state.mapShape] > 2, [totalFolds] is divisible by 2 * [totalLeaves]." ============================
	if (state.Theorem4Multiplier == 1) and (2 < max(state.mapShape)):
		state.Theorem2Multiplier = 2
		leafOrigin下aDimension: int = last(filter((state.leafLast // 2).__ge__, state.mapShapeProducts))
		model.add(boxOfPilingsInLeafOrder[leafOrigin下aDimension] < boxOfPilingsInLeafOrder[2 * leafOrigin下aDimension])

#======== Forbidden inequalities ============================
	@cache
	def addLessThan(comparatorLeft: Leaf, comparatorRight: Leaf) -> cp_model.IntVar:
		"""Represent the pile ordering of two leaves with a solver Boolean.

		(AI generated docstring)

		Model Mutation
		--------------
		The first call for a pair of leaves adds a Boolean variable to the enclosing model and constraints
		equating its truth value with the strict pile ordering. Later calls for the same pair return the same
		Boolean.

		Parameters
		----------
		comparatorLeft : Leaf
			Leaf whose pile is tested as the smaller pile; it is smaller than `comparatorRight`.
		comparatorRight : Leaf
			Leaf whose pile is tested as the larger pile.

		Returns
		-------
		ruleΩ : cp_model.IntVar
			Boolean that is true exactly when `comparatorLeft` precedes `comparatorRight`.
		"""
		ruleΩ: cp_model.IntVar = model.new_bool_var(f"this_{comparatorLeft}_lessThan_{comparatorRight}")
		model.add(boxOfPilingsInLeafOrder[comparatorLeft] < boxOfPilingsInLeafOrder[comparatorRight]).only_enforce_if(ruleΩ)
		model.add(boxOfPilingsInLeafOrder[comparatorRight] < boxOfPilingsInLeafOrder[comparatorLeft]).only_enforce_if(ruleΩ.Not())
		return ruleΩ

	def getLessThan(comparatorLeft: Leaf, comparatorRight: Leaf) -> cp_model.BoolVarT:
		"""Get the solver literal that is true exactly when `comparatorLeft` precedes `comparatorRight`.

		(AI generated docstring)

		Parameters
		----------
		comparatorLeft : Leaf
			Leaf whose pile is tested as the smaller pile.
		comparatorRight : Leaf
			Leaf whose pile is tested as the larger pile.

		Returns
		-------
		literalLessThan : cp_model.BoolVarT
			The pair's shared Boolean from `addLessThan`, negated when `comparatorRight` is the smaller leaf.
		"""
		if comparatorRight < comparatorLeft:
			return addLessThan(comparatorRight, comparatorLeft).Not()
		return addLessThan(comparatorLeft, comparatorRight)

	def addForbiddenInequalityCycle(leaf_k: Leaf, leaf_r: Leaf, leaf_kCrease: Leaf, leaf_rCrease: Leaf) -> None:
		"""Forbid interleaving pile orders for two crease pairs.

		(AI generated docstring)

		Model Mutation
		--------------
		The enclosing model gains clauses excluding the four alternating orders of the supplied crease
		endpoints.

		Parameters
		----------
		leaf_k : Leaf
			Initial leaf of the first crease pair.
		leaf_r : Leaf
			Initial leaf of the second crease pair.
		leaf_kCrease : Leaf
			Leaf joined to `leaf_k` by the first crease.
		leaf_rCrease : Leaf
			Leaf joined to `leaf_r` by the second crease.
		"""
		#=Meaning= 小, xiǎo: small, less; as in 李小龍, Lǐ Xiǎolóng, Lǐ little dragon, aka Bruce Lee
		k__小于__r: cp_model.BoolVarT = getLessThan(leaf_k, leaf_r)
		r1_小于__k: cp_model.BoolVarT = getLessThan(leaf_rCrease, leaf_k)
		k1_小于_r1: cp_model.BoolVarT = getLessThan(leaf_kCrease, leaf_rCrease)
		model.add_bool_or([k1_小于_r1.Not(), r1_小于__k.Not(), k__小于__r.Not()])  # [k+1 < r+1 < k < r]

		r__小于_k1: cp_model.BoolVarT = getLessThan(leaf_r, leaf_kCrease)
		model.add_bool_or([r1_小于__k.Not(), k__小于__r.Not(), r__小于_k1.Not()])  # [r+1 < k < r < k+1]

		model.add_bool_or([k__小于__r.Not(), r__小于_k1.Not(), k1_小于_r1.Not()])  # [k < r < k+1 < r+1]

		k__小于_r1: cp_model.BoolVarT = getLessThan(leaf_k, leaf_rCrease)
		r1_小于_k1: cp_model.BoolVarT = getLessThan(leaf_rCrease, leaf_kCrease)
		k1_小于__r: cp_model.BoolVarT = getLessThan(leaf_kCrease, leaf_r)
		model.add_bool_or([k__小于_r1.Not(), r1_小于_k1.Not(), k1_小于__r.Not()])  # [k < r+1 < k+1 < r]

	def leaf2IndicesCartesian(leaf: Leaf) -> tuple[int, ...]:
		"""Obtain a leaf's Cartesian indices in the enclosing map shape.

		(AI generated docstring)

		Parameters
		----------
		leaf : Leaf
			Zero-based leaf label in `state.mapShape`.

		Returns
		-------
		indicesCartesian : tuple[int, ...]
			Zero-based index in each dimension, in map-shape order.
		"""
		return tuple((leaf // prod(state.mapShape[0:dimension])) % state.mapShape[dimension] for dimension in range(state.totalDimensions))

	def leafCreasePost(leaf: Leaf, dimension: int) -> Leaf | None:
		"""Obtain the adjacent leaf at the next index of one map dimension.

		(AI generated docstring)

		Parameters
		----------
		leaf : Leaf
			Leaf in the enclosing map shape.
		dimension : int
			Zero-based dimension whose index increases by one.

		Returns
		-------
		leafCrease : Leaf | None
			Adjacent leaf, or `None` when `leaf` is already at that dimension's last index.
		"""
		leafCrease: Leaf | None = None
		if leaf2IndicesCartesian(leaf)[dimension] + 1 < state.mapShape[dimension]:
			leafCrease = leaf + prod(state.mapShape[0:dimension])
		return leafCrease

	for leaf_k, leaf_r in CartesianProduct(range(state.leafLast), range(1, state.leafLast)):
		if leaf_k == leaf_r:
			continue

		#=Meaning= 下, xià: below, subscript
		k下indicesCartesian: tuple[int, ...] = leaf2IndicesCartesian(leaf_k)
		r下indicesCartesian: tuple[int, ...] = leaf2IndicesCartesian(leaf_r)

		for aDimension in range(state.totalDimensions):
			k1下aDimension: Leaf | None = leafCreasePost(leaf_k, aDimension)
			r1下aDimension: Leaf | None = leafCreasePost(leaf_r, aDimension)

			if k1下aDimension is not None and r1下aDimension is not None and ((k下indicesCartesian[aDimension] - r下indicesCartesian[aDimension]) % 2 == 0):
				addForbiddenInequalityCycle(leaf_k, leaf_r, k1下aDimension, r1下aDimension)

#======== Solver ================================
	model.add_decision_strategy(boxOfLeavesInPileOrder, cp_model.CHOOSE_FIRST, cp_model.SELECT_MIN_VALUE)

	solver = cp_model.CpSolver()
	solver.parameters.enumerate_all_solutions = True
	solver.parameters.num_workers = 1
	solver.parameters.search_branching = cp_model.FIXED_SEARCH
	solver.parameters.linearization_level = 0
	solver.parameters.max_time_in_seconds = secondsLimit

	solver.parameters.log_search_progress = False

	class FoldingCollector(cp_model.CpSolverSolutionCallback):
		def __init__(self, _listOfIndicesLeafInPilingsOrder: list[cp_model.IntVar]) -> None:
			"""Initialize an empty collection of solver folding solutions.

			(AI generated docstring)

			Parameters
			----------
			_listOfIndicesLeafInPilingsOrder : list[cp_model.IntVar]
				Solver variables giving leaf labels in pile order, retained for each callback.
			"""
			super().__init__()
			self._listOfIndicesLeafInPilingsOrder: list[cp_model.IntVar] = _listOfIndicesLeafInPilingsOrder
			self.boxOfFolding: list[list[Leaf]] = []

		def on_solution_callback(self) -> None:
			"""Append the solver's current leaf order to `self.boxOfFolding`.

			(AI generated docstring)

			Solution Collection
			-------------------
			Each callback appends one list of leaf labels in the supplied pile order.
			"""
			self.boxOfFolding.append([self.value(leaf) for leaf in self._listOfIndicesLeafInPilingsOrder])

	foldingCollector = FoldingCollector(boxOfLeavesInPileOrder)
	solverStatus: cp_model.CpSolverStatus = solver.solve(model, foldingCollector)
	state.boxOfFolding = list(map(tuple, foldingCollector.boxOfFolding))

	#=SIN= `sorted`: the foldings after the last folding are the unsolved foldings only if the solver found them in lexicographic order.
	if (solverStatus in {cp_model.OPTIMAL, cp_model.INFEASIBLE}) or (state.boxOfFolding and (state.boxOfFolding == sorted(state.boxOfFolding))):
		state.groupsOfFolds = len(state.boxOfFolding)
		if solverStatus not in {cp_model.OPTIMAL, cp_model.INFEASIBLE}:
			state = deconstructFoldingsAfter(state, state.boxOfFolding[-1])
	else:
		state.boxOfFolding = []
		state.boxOfPermutationSpace = deconstructPilesForTasks(StateElimination(state.mapShape, boxOfPermutationSpace=[state.permutationSpace]), 2).boxOfPermutationSpace

	return state

def deconstructFoldingsAfter(state: StateElimination, folding: Folding) -> StateElimination:
	"""Deconstruct `state.permutationSpace` into permutation spaces of the foldings after `folding` in lexicographic order.

	(AI generated docstring)

	A folding follows `folding` when, at the first pile where the two differ, its leaf is greater. So for each
	undetermined pile of `state.permutationSpace`, in pile order, you add one permutation space with the leaves of
	`folding` pinned at the preceding piles and only leaves greater than the leaf of `folding` at that pile. The
	permutation spaces are disjoint, and together they hold every folding of `state.permutationSpace` after
	`folding`. You then remove crease violations and apply `boxOfFunctionsReductionDEFAULT`.

	Parameters
	----------
	state : StateElimination
		Elimination state whose workbench permutation space holds `folding`.
	folding : Folding
		Folding in `state.permutationSpace`.

	Returns
	-------
	state : StateElimination
		The same state with the permutation spaces appended to `state.boxOfPermutationSpace`.
	"""
	permutationSpacePrefix: PermutationSpace = state.permutationSpace.copy()
	#=SIN= `for` loop and `sorted`: each permutation space pins the piles before its pile, in pile order, to the leaves of `folding`.
	for pile, choicesLeaf in sorted(state.permutationSpace.undeterminedPiles().items()):
		permutationSpace: PermutationSpace = permutationSpacePrefix.copy()
		for leaf in filter(folding[pile].__ge__, getIteratorOfLeaves(choicesLeaf)):
			permutationSpace = permutationSpace.atPileExcludeLeaf(pile, leaf)
		state.boxOfPermutationSpace.append(permutationSpace)
		permutationSpacePrefix = permutationSpacePrefix.atPilePinLeaf(pile, folding[pile])
	return state.removeCreaseViolations().reduceAllPermutationSpace(boxOfFunctionsReductionDEFAULT)

def deconstructPilesForTasks(state: StateElimination, tasksMinimum: int) -> StateElimination:
	"""Deconstruct piles until the permutation spaces are numerous enough to share among workers.

	(AI generated docstring)

	CP-SAT enumerates the solutions of one model in one thread, so you can divide the search into
	disjoint permutation spaces and solve each one in a separate worker process. Each step takes the first
	permutation space in `state.boxOfPermutationSpace` that has an undetermined pile, deconstructs its first undetermined pile, removes
	crease violations, applies `boxOfFunctionsReductionDEFAULT`, whose reductions hold for every map shape,
	and appends the branches to the end. The steps stop when `state.boxOfPermutationSpace` has at least
	`tasksMinimum` permutation spaces or no permutation space has an undetermined pile.

	Parameters
	----------
	state : StateElimination
		Elimination state whose `boxOfPermutationSpace` holds disjoint permutation spaces.
	tasksMinimum : int
		Number of permutation spaces that ends the deconstruction.

	Returns
	-------
	state : StateElimination
		The same state with the deconstructed permutation spaces.
	"""
	while (len(state.boxOfPermutationSpace) < tasksMinimum) and ((次 := first(locate(state.boxOfPermutationSpace, methodcaller('undeterminedPiles')), None)) is not None):
		state.boxOfPermutationSpace.extend(StateElimination(state.mapShape, boxOfPermutationSpace=list(state.boxOfPermutationSpace.pop(次).deconstructPile())
			).removeCreaseViolations().reduceAllPermutationSpace(boxOfFunctionsReductionDEFAULT).boxOfPermutationSpace)
	return state

def _makeStateWithTasks(mapShape: tuple[int, ...], workersMaximum: int) -> StateElimination:
	"""Pin `leafOrigin` at `pileOrigin` and deconstruct piles into tasks for `workersMaximum` workers.

	(AI generated docstring)

	Lunnon Theorem 2(a): `totalFolds` is divisible by `totalLeaves`; pinning `leafOrigin` at `pileOrigin`
	eliminates other leaves at `pileOrigin`.

	Parameters
	----------
	mapShape : tuple[int, ...]
		Dimension lengths.
	workersMaximum : int
		Positive maximum number of worker processes.

	Returns
	-------
	state : StateElimination
		New state whose `boxOfPermutationSpace` holds the tasks.
	"""
	state: StateElimination = StateElimination(mapShape)
	state.boxOfPermutationSpace.append(PermutationSpace({pileOrigin: leafOrigin}).updatePilesMissing(getLookupChoicesLeaf(state)))
	state = state.removeCreaseViolations().reduceAllPermutationSpace(boxOfFunctionsReductionDEFAULT)
	return deconstructPilesForTasks(state, workersMaximum * tasksPerWorker)

tasksPerWorker: int = 16
"""Number of permutation spaces for each worker process: more spaces balance the workers, and each space costs one model."""

secondsPerTask: float = 900
"""Time that a worker spends on one permutation space before `count` deconstructs it into more tasks."""

def solvePermutationSpaces(mapShape: tuple[int, ...], boxOfPermutationSpace: Iterable[PermutationSpace], workersMaximum: int
	, selectPermutationSpaces: Callable[[Iterable[PermutationSpace]], Iterable[PermutationSpace]] = identity) -> Iterator[StateElimination]:
	"""Solve permutation spaces concurrently, and solve again the branches of each one that `count` deconstructs.

	(AI generated docstring)

	You can submit each permutation space to `count` with the time limit `secondsPerTask` in a separate
	worker process. When `count` returns permutation spaces of the solutions that it did not reach, you
	submit those permutation spaces. A few
	permutation spaces can hold most of the solutions, and no measure of a permutation space predicts
	which, so the time limit is what keeps every worker busy until the end.

	Parameters
	----------
	mapShape : tuple[int, ...]
		Dimension lengths.
	boxOfPermutationSpace : Iterable[PermutationSpace]
		Disjoint permutation spaces to solve.
	workersMaximum : int
		Positive maximum number of worker processes.
	selectPermutationSpaces : Callable[[Iterable[PermutationSpace]], Iterable[PermutationSpace]] = identity
		Selects the permutation spaces to submit from each group: the supplied permutation spaces and the
		branches of each deconstructed permutation space.

	Yields
	------
	sherpa : StateElimination
		The result of `count` for each submitted permutation space, in the order the workers finish.
	"""
	with ProcessPoolExecutor(workersMaximum) as concurrencyManager:

		def submitTasks(boxOfPermutationSpace: Iterable[PermutationSpace]) -> set[Future[StateElimination]]:
			return {concurrencyManager.submit(count, StateElimination(mapShape, permutationSpace=permutationSpace), secondsPerTask)
				for permutationSpace in selectPermutationSpaces(boxOfPermutationSpace)}

		claimTicketsPending: set[Future[StateElimination]] = submitTasks(boxOfPermutationSpace)
		while claimTicketsPending:
			claimTicketsDone, claimTicketsPending = wait(claimTicketsPending, return_when=FIRST_COMPLETED)
			boxOfSherpa: list[StateElimination] = list(map(Future.result, claimTicketsDone))
			claimTicketsPending |= submitTasks(chain.from_iterable(map(attrgetter('boxOfPermutationSpace'), boxOfSherpa)))
			yield from boxOfSherpa

def collectAlbum(mapShape: tuple[int, ...], CPUlimit: ConcurrencyLimit = None) -> Path:
	"""Collect the folding representatives of `mapShape` in an album.

	(AI generated docstring)

	You can solve the permutation spaces from `deconstructPilesForTasks` with `solvePermutationSpaces`
	and save the foldings in ascending order with `mapFolding.kitFilesystem.writeAlbum`. You use the
	shared `settingsPackage.pathAlbum` as the output directory. You receive progress output.

	Resumable Collection
	--------------------
	Each permutation space writes its solutions to its own part album as soon as its worker finishes. The
	part albums are in a directory of `mapFolding.kitFilesystem.getPathRootJobDEFAULT`, and the name of
	each part album is a digest of the leaves and leaf choices of its permutation space. If the computation stops,
	the next call solves only the permutation spaces without a part album. A permutation space that `count`
	deconstructed writes its solutions to a part album whose name ends with `_partial`, so the next call
	solves it again and solves only its permutation spaces without a part album. The album holds only the
	part albums of the last call's permutation spaces, and the part albums remain after the album is written.

	Parameters
	----------
	mapShape : tuple[int, ...]
		Dimension lengths.
	CPUlimit : ConcurrencyLimit = None
		Processor limit interpreted by `mapFolding.beDRY.defineProcessorLimit`. `None`, `False`, and `0`
		use available processors; `True` selects one. Positive values limit usage and negative values reserve
		processors.

	Returns
	-------
	pathFilenameAlbum : Path
		Path of the album written for `mapShape`.

	Existing Album
	--------------
	Before computing, `mapFolding.kitHuggingFace.locatePathFAILearly` raises `FileExistsError` if the album of
	`mapShape` exists in `settingsPackage.pathAlbum` or in `settingsPackage.repo_idAlbum`. Asking the
	repository requires a connection unless you set the environment variable `HF_HUB_OFFLINE` to `1`.

	See Also
	--------
	`mapFolding.algorithms.insertion2上nDimensional.doTheNeedful`
		Make the album of a map whose dimension lengths are all two from the album of a smaller map.
	"""
	mapShape = validateMapShape(mapShape)
	relativePathAlbum: PurePosixPath = makePathFilenameFolds(mapShape, PurePosixPath(), suffix='.album')

	pathFilenameAlbum: Path = locatePathFAILearly(relativePathAlbum, settingsPackage.pathAlbum, settingsPackage.repo_idAlbum)
	workersMaximum: int = defineProcessorLimit(CPUlimit)

	pathParts: Path = getPathRootJobDEFAULT() / 'constraintPropagation' / relativePathAlbum.stem
	boxOfPathFilenamePartExisting: list[Path] = []

	def makePathFilenamePart(permutationSpace: PermutationSpace, *underscore: str) -> Path:
		#=SIN= `sorted`: the digest names a permutation space only if its piles are in one order.
		return makePathFilename(pathParts, blake2b(repr(sorted(permutationSpace.items())).encode(), digest_size=8).hexdigest(), *underscore, suffix='.album')

	def selectPermutationSpacesAbsent(boxOfPermutationSpace: Iterable[PermutationSpace]) -> Iterable[PermutationSpace]:
		boxOfPermutationSpaceAbsent, boxOfPermutationSpacePresent = partition(compose(Path.exists, makePathFilenamePart), boxOfPermutationSpace)
		boxOfPathFilenamePartExisting.extend(map(makePathFilenamePart, boxOfPermutationSpacePresent))
		return boxOfPermutationSpaceAbsent

	def writeAlbumPart(sherpa: StateElimination) -> Path:
		pathFilenamePart: Path = makePathFilenamePart(sherpa.permutationSpace)
		if sherpa.boxOfPermutationSpace:
			pathFilenamePart = makePathFilenamePart(sherpa.permutationSpace, 'partial')
		#=SIN= `sorted`: an album stores its foldings in ascending order.
		return writeAlbum(sorted(sherpa.boxOfFolding), pathFilenamePart)

	boxOfPathFilenamePartWritten: list[Path] = list(map(writeAlbumPart
		, tqdm(solvePermutationSpaces(mapShape, _makeStateWithTasks(mapShape, workersMaximum).boxOfPermutationSpace, workersMaximum
			, selectPermutationSpacesAbsent), desc='PermutationSpace')))

	album: Iterable[Folding] = chain.from_iterable(map(streamAlbum, chain(boxOfPathFilenamePartExisting, boxOfPathFilenamePartWritten)))
	#=SIN= `sorted`: an album stores its foldings in ascending order.
	return writeAlbum(sorted(album), pathFilenameAlbum)

def doTheNeedful(state: StateElimination, workersMaximum: int) -> StateElimination:
	"""Count folding representatives across concurrently solved permutation spaces.

	You can solve each active permutation space with `solvePermutationSpaces` and accumulate the counts
	in `state.groupsOfFolds`. When you supply no active spaces, you start with origin pinning and default
	reductions, and you deconstruct piles with `deconstructPilesForTasks`.

	Result collection
	-----------------
	You receive a reset workbench permutation space, with worker folding collections excluded from
	`state.boxOfFolding`. Use `collectAlbum` to keep the foldings.

	Concurrency
	-----------
	You run tasks through `concurrent.futures.ProcessPoolExecutor` and wait for every task to finish.
	You receive any task failure as an exception.

	Parameters
	----------
	state : StateElimination
		Elimination state containing the map shape and optional disjoint search spaces.
	workersMaximum : int
		Positive maximum number of worker processes.

	Returns
	-------
	state : StateElimination
		The same state with task counts accumulated, multipliers copied from task results, and active spaces
		cleared.

	"""
	if not state.boxOfPermutationSpace:
		state.boxOfPermutationSpace = _makeStateWithTasks(state.mapShape, workersMaximum).boxOfPermutationSpace

	state.permutationSpace = PermutationSpace()
	boxOfPermutationSpace: list[PermutationSpace] = state.boxOfPermutationSpace
	state.boxOfPermutationSpace = []

	for sherpa in tqdm(solvePermutationSpaces(state.mapShape, boxOfPermutationSpace, workersMaximum), desc='PermutationSpace'):
		state.groupsOfFolds += sherpa.groupsOfFolds
		state.Theorem2aMultiplier = sherpa.Theorem2aMultiplier
		state.Theorem2Multiplier = sherpa.Theorem2Multiplier
		state.Theorem3Multiplier = sherpa.Theorem3Multiplier
		state.Theorem4Multiplier = sherpa.Theorem4Multiplier

	return state
