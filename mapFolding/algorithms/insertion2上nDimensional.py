"""Expand smaller-map albums into constrained higher-dimensional search spaces.

(AI generated docstring)

You can read an album for a map with one fewer dimension, build constrained elimination branches
for a map whose dimension lengths are all two, and save the completed foldings as an album.

Contents
--------
Functions
    doTheNeedful
        Extend the album of a smaller map and write an album.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from humpy_cytoolz import keyfilter as filterPile
from itertools import cycle, pairwise, repeat
from mapFolding import 一, 二, 零
from mapFolding.algorithms.eliminationCrease import doTheNeedful as eliminateFolds
from mapFolding.beDRY import defineProcessorLimit, makeMapShapeAnte, validateMapShape
from mapFolding.choicesLeaf import makeAntiChoicesLeaf
from mapFolding.dataBaskets import PermutationSpace, StateElimination
from mapFolding.filters import 是valid
from mapFolding.kitFilesystem import makePathFilenameFolds, streamAlbum, writeAlbum
from mapFolding.kitHuggingFace import downloadPathAbsent, locatePathFAILearly
from mapFolding.leafDomains import getDomainLeaf
from mapFolding.pinIt import atPileExcludeLeaf, excludeLeaf_rBeforeLeaf_k, pinLeavesDimension二, pinPilesAtEnds
from mapFolding.reduceIt import boxOfFunctionsReduction2上nDimensional, reduceLeafSpace
from mapFolding.theSSOT import settingsPackage
from pathlib import PurePosixPath
from tqdm.auto import tqdm
from typing import TYPE_CHECKING
from Z0Z_tools import DOTitems

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from hunterMakesPy import ConcurrencyLimit
    from mapFolding.theTypes import ChoicesLeaf, Folding, Leaf, Pile
    from pathlib import Path

def _makeDescendants(diagram: Folding, mapShape: tuple[int, ...], position: int) -> StateElimination:
    """I use this operation to build constrained target-map branches from one smaller-map folding.

    (AI generated docstring)

    The leaf order in `diagram` restricts the target map. I try possible piles for the final leaf in
    `diagram`, pin end piles, and reduce the resulting branches.

    Parameters
    ----------
    diagram : Folding
        Source folding from the album for a map with one fewer dimension.
    mapShape : tuple[int, ...]
        Dimension lengths of the target map, each equal to two.
    position : int
        Progress-display row assigned to this source folding.

    Returns
    -------
    state : StateElimination
        New state with accumulated constrained permutation spaces, without a count of all descendants.
    """
    state: StateElimination = StateElimination(mapShape, boxOfFunctionsReduction=boxOfFunctionsReduction2上nDimensional)
    leaf一: Leaf = diagram[-1]
    domain一: range = getDomainLeaf(state, leaf一)
    leaves: tuple[Leaf, ...] = tuple(reversed(diagram[2:-1]))
    antiChoicesLeaf: ChoicesLeaf = makeAntiChoicesLeaf(state.totalLeaves, leaves)
    boxOfPermutationSpace: list[PermutationSpace] = []
    for pile in tqdm(domain一, total=len(domain一), disable=False, position=position, leave=False, desc=f"for pile in domain一 of diagram {diagram[2:6]}"):
        boxOfPermutationSpace.extend(state.boxOfPermutationSpace)
        state.boxOfPermutationSpace = []

        state = pinPilesAtEnds(state, 0, CPUlimit=True)
        state.pile = pile

        permutationSpace: PermutationSpace = state.boxOfPermutationSpace.pop()
        permutationSpace = permutationSpace.atPilePinLeaf(state.pile, leaf一)
        permutationSpace = reduceLeafSpace(permutationSpace, DOTitems(filterPile(state.pile.__lt__, permutationSpace.undeterminedPiles())), antiChoicesLeaf)
        state.boxOfPermutationSpace.append(permutationSpace)
        state.removeCreaseViolations().reduceAllPermutationSpace()

        leaves二: list[int] = [二 + 一, 二 + 一 + 零, 二 + 零, 二]  # [6, 7, 5, 4]
        for 次, (r, k) in enumerate(pairwise(leaves), start=1):
            if r == 2:
                continue
            if r in leaves二:
                leaves二.remove(r)
                if not leaves二:
                    state = pinLeavesDimension二(state, CPUlimit=True)

            domain_r: Iterable[Pile] = tuple(filter(state.pile.__gt__, getDomainLeaf(state, r)))
            pilesForOthers: set[Pile] = set(range(len(diagram) - state.pile - 次)).intersection(domain_r)
            for pileSacrifice in pilesForOthers:
                state.boxOfPermutationSpace = 是valid(atPileExcludeLeaf(state.boxOfPermutationSpace, pileSacrifice, r))

            domain_k: Iterable[Pile] = tuple(filter(state.pile.__gt__, getDomainLeaf(state, k)))

            state = excludeLeaf_rBeforeLeaf_k(state, k, r, domain_k, set(domain_r).difference(pilesForOthers))

        state.removeCreaseViolations().reduceAllPermutationSpace()

    state.boxOfPermutationSpace.extend(boxOfPermutationSpace)
    return state

def doTheNeedful(mapShape: tuple[int, ...], CPUlimit: ConcurrencyLimit = None) -> Path:
    """Extend the album of a map with one fewer dimension and write an album.

    (AI generated docstring)

    You can constrain the target map with each folding in the smaller album, complete the remaining
    branches with `mapFolding.algorithms.eliminationCrease`, and save the foldings in ascending order with
    `mapFolding.kitFilesystem.writeAlbum`. You use the shared `settingsPackage.pathAlbum` as the output
    directory. You receive progress output.

    Parameters
    ----------
    mapShape : tuple[int, ...]
        At least three dimension lengths, each equal to two. The album of the map with one fewer
        dimension must exist in `settingsPackage.pathAlbum` or in `settingsPackage.repo_idAlbum`.
    CPUlimit : ConcurrencyLimit = None
        Processor limit interpreted by `mapFolding.beDRY.defineProcessorLimit`. `None`, `False`, and `0`
        use available processors; `True` selects one. Positive values limit usage and negative values reserve
        processors.

    Returns
    -------
    pathFilenameAlbum : Path
        Path of the album written for `mapShape`.

    See Also
    --------
    `mapFolding.algorithms.insertion.doTheNeedful`
        Make the same album by inserting leaves.

    Existing Album
    --------------
    Before computing, `mapFolding.kitHuggingFace.locatePathFAILearly` raises `FileExistsError` if the album of
    `mapShape` exists in `settingsPackage.pathAlbum` or in `settingsPackage.repo_idAlbum`. Asking the
    repository requires a connection unless you set the environment variable `HF_HUB_OFFLINE` to `1`.

    Examples
    --------
    The `easyRun.insertion` module selects this function when `mapShape` satisfies
    `mapFolding.beDRY.mapShapeIs2上nDimensions`.

        ```python
        pathFilenameAlbum = doTheNeedful(mapShape, CPUlimit)
        ```

    """
    mapShape = validateMapShape(mapShape)

    pathFilenameAlbum: Path = locatePathFAILearly(makePathFilenameFolds(mapShape, PurePosixPath(), suffix='.album')
        , settingsPackage.pathAlbum, settingsPackage.repo_idAlbum)
    workersMaximum: int = defineProcessorLimit(CPUlimit)

    relativePathAnte: PurePosixPath = makePathFilenameFolds(makeMapShapeAnte(mapShape), PurePosixPath(), suffix='.album')
    diagrams: tuple[Folding, ...] = tuple(streamAlbum(downloadPathAbsent(relativePathAnte, settingsPackage.pathAlbum, settingsPackage.repo_idAlbum)))
    state: StateElimination = StateElimination(mapShape, boxOfFunctionsReduction=boxOfFunctionsReduction2上nDimensional)

    with ExitStack() as resourceManager:
        mapDiagrams: Callable[[Callable[[Folding, tuple[int, ...], int], StateElimination], Iterable[Folding], Iterable[tuple[int, ...]], Iterable[int]]
            , Iterable[StateElimination]] = map
        if 1 < workersMaximum:
            concurrencyManager: ProcessPoolExecutor = resourceManager.enter_context(ProcessPoolExecutor(workersMaximum))
            mapDiagrams = concurrencyManager.map
        for sherpa in tqdm(mapDiagrams(_makeDescendants, diagrams, repeat(mapShape), cycle(range(1, workersMaximum + 1)))
                , total=len(diagrams), disable=False, desc='for diagram in diagrams'):
            state.boxOfPermutationSpace.extend(sherpa.boxOfPermutationSpace)
            state.boxOfFolding.extend(sherpa.boxOfFolding)

    state.moveToBoxOfFolding()
    if state.boxOfPermutationSpace:
        state = eliminateFolds(state, workersMaximum)
    return writeAlbum(sorted(state.boxOfFolding), pathFilenameAlbum)
