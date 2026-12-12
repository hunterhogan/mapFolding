"""Count meanders with a dictionary of packed arch states and their multiplicities.

(AI generated docstring)

You can advance a prepared `mapFolding.dataBaskets.StateMeanders` through its remaining
crossings. Each transfer combines counts for identical arch states in `state.lookupMeanders`.

Contents
--------
Functions
    count
        Advance the transfer until no boundary crossings remain.
    doTheNeedful
        Run the dictionary transfer for a prepared meander state.
    walkDyckPath
        Locate the endpoint bit needed to join two arches.
"""
from __future__ import annotations

from functools import cache
from mapFolding.dataBaskets import StateMeanders
from operator import neg

@cache
def walkDyckPath(intWithExtra_0b1: int) -> int:
    """Locate the first Dyck-balance failure bit in `intWithExtra_0b1`.

    (AI generated docstring)

    You can use `walkDyckPath` to find the bit that must be toggled when an arc-joining transition in
    the meander transfer matrix closes a mismatched pair [1]. The `intWithExtra_0b1` value stores one
    side of the packed boundary state with parity bits at even positions.

    Parameters
    ----------
    intWithExtra_0b1 : int
        Packed bit pattern for one half of the current meander boundary state.

    Returns
    -------
    flipExtra_0b1_Here : int
        Bit mask `2^(2k)` at the first even-bit position where the prefix balance becomes negative.

    Bit Search
    ----------
    The scan advances by shifting `flipExtra_0b1_Here` left by `2` each step. The scan adds `1` when
    the bit is `0` and subtracts `1` when the bit is `1`. The function returns immediately at the
    first index where the running balance is negative in the Dyck-prefix sense.

    Mathematics
    -----------
    first negative prefix : equation
        ```text
        Let  x ≜ `intWithExtra_0b1`,  bᵢ ≜ bit(x, 2i),  sₖ ≜ ∑ᵢ₌₀ᵏ (1 if bᵢ = 0 else −1)

        k* ≜ min { k ∈ ℕ : sₖ < 0 }
        `flipExtra_0b1_Here` = 2^(2k*)
        ```

    References
    ----------
    [1] Jensen, I. (2000). A transfer matrix approach to the enumeration of plane meanders.
        Journal of Physics A: Mathematical and General, 33(34), 5953-5963.
        https://dx.doi.org/10.1088/0305-4470/33/34/301
    """
    findTheExtra_0b1: int = 0
    flipExtra_0b1_Here: int = 1
    while 0 <= findTheExtra_0b1:
        flipExtra_0b1_Here <<= 2
        if intWithExtra_0b1 & flipExtra_0b1_Here == 0:
            findTheExtra_0b1 += 1
        else:
            findTheExtra_0b1 += neg(1)
    return flipExtra_0b1_Here

def count[形StateMeanders: StateMeanders](state: 形StateMeanders) -> 形StateMeanders:
    """Advance one meander transfer-matrix computation until `state.boundary` reaches zero.

    (AI generated docstring)

    You can use `count` to apply all transition rules for each boundary layer in `state` and update
    `state.lookupMeanders` in place. The transition set includes new-arc insertion, left-right
    crossing moves, and Dyck-path-based arc joining through `walkDyckPath`.

    Parameters
    ----------
    state : StateMeanders
        The algorithm state.

    Returns
    -------
    state : StateMeanders
        The same `state` instance after all boundary layers have been processed.

    Transfer Steps
    --------------
    The function decrements `state.boundary`, consumes each previous `arcCode`, and accumulates the
    next boundary dictionary. The transition for joining arches conditionally flips one Dyck-matched
    endpoint bit before packing the next `arcCode`.

    """
    while 0 < state.boundary:
        def analyzeArcCode(arcCode: int, meanders: int, state: StateMeanders = state) -> None:
            """Accumulate the allowed successors of one packed meander arch state.

            (AI generated docstring)

            Input Mutation
            --------------
            `state.lookupMeanders` receives `meanders` for each allowed successor below
            `state.arcCodeMaximum`. Existing successor counts increase by that amount.

            Parameters
            ----------
            arcCode : int
                Packed arch state before the transfer step.
            meanders : int
                Number of partial meanders represented by `arcCode`.
            state : StateMeanders
                Enclosing transfer state by default, with the boundary already reduced.
            """
            bitsAlfa: int = arcCode & state.bitsLocator
            bitsAlfaHasArcs: bool = 1 < bitsAlfa
            bitsAlfaIsEven: int = bitsAlfa & 1 ^ 1

            bitsZulu: int = arcCode >> 1 & state.bitsLocator
            bitsZuluHasArcs: bool = 1 < bitsZulu
            bitsZuluIsEven: int = bitsZulu & 1 ^ 1

            arcCodeAnalysis: int = (bitsZulu << 1 | bitsAlfa) << 2 | 3  # No stack required. Evaluate formula step-wise left to right: (parentheses) override precedence.
            if arcCodeAnalysis < state.arcCodeMaximum:
                state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders

            if bitsAlfaHasArcs:
                arcCodeAnalysis = bitsAlfaIsEven << 1 | bitsAlfa >> 2 | bitsZulu << 3  # Stack of 1: `bitsAlfaIsEven` has `bitsAlfa` in it.
                if arcCodeAnalysis < state.arcCodeMaximum:
                    state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders

            if bitsZuluHasArcs:
                arcCodeAnalysis = bitsZuluIsEven | bitsAlfa << 2 | bitsZulu >> 1  # Stack of 1: `bitsZuluIsEven` has `bitsZulu` in it.
                if arcCodeAnalysis < state.arcCodeMaximum:
                    state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders

            if bitsAlfaHasArcs and bitsZuluHasArcs and (bitsAlfaIsEven or bitsZuluIsEven):  # Stack of 1 if repeat bitsLocator operations. Lots of stacks to avoid duplicate work.
                # This analysis might modify `bitsAlfa` or `bitsZulu`, so it should be last.
                if bitsAlfaIsEven and not bitsZuluIsEven:
                    bitsAlfa ^= walkDyckPath(bitsAlfa)
                elif bitsZuluIsEven and not bitsAlfaIsEven:
                    bitsZulu ^= walkDyckPath(bitsZulu)

                arcCodeAnalysis = (bitsZulu >> 2 << 3 | bitsAlfa) >> 2  # No stack required. Evaluate formula step-wise left to right: (parentheses) override precedence.
                if arcCodeAnalysis < state.arcCodeMaximum:
                    state.lookupMeanders[arcCodeAnalysis] = state.lookupMeanders.get(arcCodeAnalysis, 0) + meanders

        state.reduceBoundary()

        lookupArcCodeMeanders: dict[int, int] = state.lookupMeanders.copy()
        state.lookupMeanders = {}

        tuple(map(analyzeArcCode, lookupArcCodeMeanders.keys(), lookupArcCodeMeanders.values(), strict=True))

    return state

def doTheNeedful(state: StateMeanders) -> StateMeanders:
    """Compute the total meander count encoded in `state.lookupMeanders`.

    You can use `doTheNeedful` as the meander transfer-matrix entry point for the `matrixMeanders`
    flow selected by `mapFolding.basecamp.countMeanders`. The function runs `count(state)` and
    returns the final state for the semi-meander and meandric counting context
    documented in OEIS entries A000682 and A005316 [1][2], the Jensen transfer-matrix method [3],
    and implementation lineages by Howroyd and Irvine [4][5].

    Parameters
    ----------
    state : StateMeanders
        The algorithm state.

    Returns
    -------
    state : StateMeanders
        The completed meander transfer state.

    See Also
    --------
    `mapFolding.basecamp.countMeanders`
        Resolve the meander family and select the counting implementation.

    References
    ----------
    [1] OEIS A000682, Semi-meanders.
        https://oeis.org/A000682
    [2] OEIS A005316, Meandric numbers.
        https://oeis.org/A005316
    [3] Jensen, I. (2000). A transfer matrix approach to the enumeration of plane meanders.
        Journal of Physics A: Mathematical and General, 33(34), 5953-5963.
        https://dx.doi.org/10.1088/0305-4470/33/34/301
    [4] Howroyd, A. (2015). C# Software for the Enumeration of Meanders.
        https://oeis.org/A005316/a005316.cs.txt
    [5] Irvine, S. A. (Java port). `A005316.java` in `archmageirvine/joeis`.
        https://github.com/archmageirvine/joeis/blob/5dc2148344bf/src/irvine/oeis/a005/A005316.java
    """
    return count(state)
