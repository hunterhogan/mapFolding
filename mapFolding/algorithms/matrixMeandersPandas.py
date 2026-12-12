"""Count meanders with pandas tables of packed arch states and their multiplicities.

(AI generated docstring)

You can combine counts for identical successor states in a table and resume with Python
integers when fixed-width integers cannot hold the next step. The entry point accepts and
returns a dictionary-backed `mapFolding.dataBaskets.StateMeanders`.

Contents
--------
Functions
    count
        Advance transfers while the pandas integer capacity permits.
    doTheNeedful
        Complete a count with pandas transfers and Python-integer transfers as needed.
"""
from __future__ import annotations

from gc import collect as goByeBye
from mapFolding.algorithms.matrixMeandersShare import getTotalBuckets, integersWide吗
from mapFolding.synthesized.matrixMeanders.matrixMeandersShare import countBigInt, flipDyckEndpoint, integersWidePandas吗
from mapFolding.theTypes import 形ArcCode, 形Meanders
from typing import TYPE_CHECKING
from warnings import warn
import pandas

if TYPE_CHECKING:
    from mapFolding.dataBaskets import StateMeanders

def count(state: StateMeanders) -> StateMeanders:
    """Count meanders with matrix transfer algorithm using pandas DataFrame.

    Parameters
    ----------
    state : StateMeanders
        The algorithm state containing current `boundary`, `lookupMeanders`, and thresholds.

    Returns
    -------
    state : StateMeanders
        Updated state with new `boundary` and `lookupMeanders`.
    """
    dataframeAnalyzed = pandas.DataFrame({
        'arcCodeAnalysis': pandas.Series(name='arcCodeAnalysis', data=state.lookupMeanders.keys(), copy=False, dtype=形ArcCode)
        , 'meanders': pandas.Series(name='meanders', data=state.lookupMeanders.values(), copy=False, dtype=形Meanders)
        }
    )
    state.lookupMeanders.clear()

    while 0 < state.boundary and not integersWidePandas吗(state, dataframeAnalyzed):

        def aggregateArcCodes()  -> None:
            """Combine recorded successor counts for each distinct arch code.

            (AI generated docstring)

            Transfer Table
            --------------
            The enclosing `dataframeAnalyzed` is replaced with one row per arch code and
            its summed count. Only the first `state.次Target` records participate, and
            arch codes retain their order of first appearance.
            """
            nonlocal dataframeAnalyzed
            dataframeAnalyzed = dataframeAnalyzed.iloc[0:state.次Target].groupby('arcCodeAnalysis', sort=False)['meanders'].aggregate('sum').reset_index()

        def insertArcPair(dataframeMeanders: pandas.DataFrame) -> pandas.DataFrame:
            """Compute arcCode with the 'simple' formula.

            Formula
            -------
            ```python
                arcCode = ((bitsAlfa | (bitsZulu << 1)) << 2) | 3
            ```

            Notes
            -----
            Using `+= 3` instead of `|= 3` is valid in this specific case. Left shift by two means the
            last bits are '0b00'. '0 + 3' is '0b11', and '0b00 | 0b11' is also '0b11'.
            """
            dataframeMeanders['arcCodeAnalysis'] = dataframeMeanders['arcCode']
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] &= state.bitsLocator

            bitsZulu: pandas.Series = dataframeMeanders['arcCode'].copy()
            bitsZulu //= 2**1
            bitsZulu &= state.bitsLocator 									# `bitsZulu`

            bitsZulu *= 2**1 												# (bitsZulu << 1)

            dataframeMeanders.loc[:, 'arcCodeAnalysis'] |= bitsZulu 				# ((bitsAlfa | (bitsZulu ...))

            del bitsZulu

            dataframeMeanders.loc[:, 'arcCodeAnalysis'] *= 2**2 					# (... << 2)
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] += 3 						# (...) | 3
            dataframeMeanders.loc[state.arcCodeMaximum <= dataframeMeanders['arcCodeAnalysis'], 'arcCodeAnalysis'] = 0

            return dataframeMeanders

        def joinArcs(dataframeMeanders: pandas.DataFrame) -> pandas.DataFrame:
            """Compute `arcCode` from `bitsAlfa` and `bitsZulu` if at least one is an even number.

            Before computing `arcCode`, some values of `bitsAlfa` and `bitsZulu` are modified.

            Warning
            -------
            This function deletes rows from `dataframeMeanders`. Always run this analysis last.

            Formula
            -------
            ```python
                if 1 < bitsAlfa and 1 < bitsZulu and (bitsAlfaIsEven or bitsZuluIsEven):
                    arcCode = (bitsAlfa >> 2) | ((bitsZulu >> 2) << 1)
            ```
            """
            #--------- Step 1 drop unqualified rows ---------------------------
            dataframeMeanders['arcCodeAnalysis'] = dataframeMeanders['arcCode'].copy()
            dataframeMeanders['arcCodeAnalysis'] &= state.bitsLocator       				# `bitsAlfa`

            dataframeMeanders['arcCodeAnalysis'] = dataframeMeanders['arcCodeAnalysis'].gt(1)		# `if bitsAlfaHasArcs`

            bitsZulu: pandas.Series = dataframeMeanders['arcCode'].copy()
            bitsZulu //= 2**1
            bitsZulu &= state.bitsLocator											# `bitsZulu`

            dataframeMeanders['arcCodeAnalysis'] *= bitsZulu
            del bitsZulu
            dataframeMeanders = dataframeMeanders.loc[(1 < dataframeMeanders['arcCodeAnalysis'])]  # `if (bitsAlfaHasArcs and bitsZuluHasArcs)`

            dataframeMeanders.loc[:, 'arcCodeAnalysis'] = dataframeMeanders['arcCode'].copy()
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] &= state.bitsLocator				# `bitsAlfa`

            dataframeMeanders.loc[:, 'arcCodeAnalysis'] &= 1								# One step of `bitsAlfaIsEven`.

            bitsZulu: pandas.Series = dataframeMeanders['arcCode'].copy()
            bitsZulu //= 2**1
            bitsZulu &= state.bitsLocator											# `bitsZulu`

            dataframeMeanders.loc[:, 'arcCodeAnalysis'] &= bitsZulu						# One step of `bitsZuluIsEven`.
            del bitsZulu
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] ^= 1								# Combined second step for `bitsAlfaIsEven` and `bitsZuluIsEven`.

            dataframeMeanders = dataframeMeanders.loc[(0 < dataframeMeanders['arcCodeAnalysis'])]  # `if (bitsAlfaIsEven or bitsZuluIsEven)`

            #-------- Step 2 modify rows --------------------------------------
            # Make a selector for bitsZuluAtOdd, so you can modify bitsAlfa
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] = dataframeMeanders['arcCode'].copy()
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] //= 2**1        					# Truncated conversion to `bitsZulu`
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] &= 1         						# `selectorBitsZuluAtOdd`

            bitsAlfa = dataframeMeanders['arcCode'].copy()
            bitsAlfa &= state.bitsLocator            								# `bitsAlfa`

            # `if bitsAlfaIsEven and not bitsZuluIsEven`, modify `bitsAlfaPairedToOdd`
            bitsAlfa.loc[(0 < dataframeMeanders['arcCodeAnalysis'])] = (
                flipDyckEndpoint(bitsAlfa.loc[(0 < dataframeMeanders['arcCodeAnalysis'])]).astype(形ArcCode)
            )

            dataframeMeanders.loc[:, 'arcCodeAnalysis'] = dataframeMeanders['arcCode'].copy()
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] //= 2**1
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] &= state.bitsLocator     			# `bitsZulu`

            # `if bitsZuluIsEven and not bitsAlfaIsEven`, modify `bitsZuluPairedToOdd`
            dataframeMeanders.loc[(0 < (dataframeMeanders.loc[:, 'arcCode'] & 1)), 'arcCodeAnalysis'] = (
                flipDyckEndpoint(dataframeMeanders.loc[(0 < (dataframeMeanders.loc[:, 'arcCode'] & 1)), 'arcCodeAnalysis']).astype(形ArcCode)
            )

            #--------- Step 3 compute `arcCode` -------------------------------
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] //= 2**2 							# (bitsZulu >> 2)
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] *= 2**3 							# (... << 3)
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] |= bitsAlfa						# (... | bitsAlfa)
            del bitsAlfa
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] //= 2**2 							# ... >> 2

            dataframeMeanders.loc[state.arcCodeMaximum <= dataframeMeanders['arcCodeAnalysis'], 'arcCodeAnalysis'] = 0

            return dataframeMeanders

        def analyzeBitsAlfa(dataframeMeanders: pandas.DataFrame) -> pandas.DataFrame:
            """Compute `arcCode` from `bitsAlfa`.

            Formula
            -------
            ```python
                if 1 < bitsAlfa:
                    arcCode = ((1 - (bitsAlfa & 1)) << 1) | (bitsZulu << 3) | (bitsAlfa >> 2)
                # `(1 - (bitsAlfa & 1)` is an evenness test.
            ```
            """
            dataframeMeanders['arcCodeAnalysis'] = dataframeMeanders['arcCode']					# Truncated creation of `bitsAlfa`
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] &= 1 										# (bitsAlfa & 1)
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] = 1 - dataframeMeanders.loc[:, 'arcCodeAnalysis']  # (1 - (bitsAlfa ...))

            dataframeMeanders.loc[:, 'arcCodeAnalysis'] *= 2**1 									# ((bitsAlfa ...) << 1)

            bitsZulu: pandas.Series = dataframeMeanders['arcCode'].copy()
            bitsZulu //= 2**1
            bitsZulu &= state.bitsLocator 												# `bitsZulu`

            bitsZulu *= 2**3																# (bitsZulu << 3)
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] |= bitsZulu 								# ... | (bitsZulu ...)

            del bitsZulu
            """NOTE In this code block, I rearranged the "formula" to use `bitsAlfa` for two goals.
            1. `(bitsAlfa >> 2)`.
            2. `if 1 < bitsAlfa`. The trick is in the equivalence of v1 and v2.

            v1: BITScow | (BITSwalk >> 2)
            v2: ((BITScow << 2) | BITSwalk) >> 2

            The "formula" calls for v1, but by using v2, `bitsAlfa` is not changed. Therefore,
            I can use `bitsAlfa` for goal 2, `if 1 < bitsAlfa`.
            """
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] *= 2**2									# ... | (bitsAlfa >> 2)

            bitsAlfa = dataframeMeanders['arcCode'].copy()
            bitsAlfa &= state.bitsLocator 												# `bitsAlfa`

            dataframeMeanders.loc[:, 'arcCodeAnalysis'] |= bitsAlfa 								# ... | (bitsAlfa)
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] //= 2**2 									# (... >> 2)

            dataframeMeanders.loc[(bitsAlfa <= 1), 'arcCodeAnalysis'] = 0 						# if 1 < bitsAlfa

            del bitsAlfa

            dataframeMeanders.loc[state.arcCodeMaximum <= dataframeMeanders['arcCodeAnalysis'], 'arcCodeAnalysis'] = 0

            return dataframeMeanders

        def analyzeBitsZulu(dataframeMeanders: pandas.DataFrame) -> pandas.DataFrame:
            """Compute `arcCode` from `bitsZulu`.

            Formula
            -------
            ```python
                if 1 < bitsZulu:
                    arcCode = (1 - (bitsZulu & 1)) | (bitsAlfa << 2) | (bitsZulu >> 1)
            ```
            """
            # `(1 - (bitsZulu & 1))` is an evenness test: we want a single bit as the answer.
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] = dataframeMeanders['arcCode']
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] //= 2**1
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] &= 1 										# Truncated creation of `bitsZulu`.
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] &= 1 										# (bitsZulu & 1)
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] = 1 - dataframeMeanders.loc[:, 'arcCodeAnalysis']  # (1 - (bitsZulu ...))

            bitsAlfa: pandas.Series = dataframeMeanders['arcCode'].copy()
            bitsAlfa &= state.bitsLocator 												# `bitsAlfa`

            bitsAlfa *= 2**2 																# (bitsAlfa << 2)
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] |= bitsAlfa 								# ... | (bitsAlfa ...)
            del bitsAlfa

            # Same trick as in `analyzeBitsAlfa`.
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] *= 2**1 									# (... << 1)

            bitsZulu = dataframeMeanders['arcCode'].copy()
            bitsZulu //= 2**1
            bitsZulu &= state.bitsLocator 												# `bitsZulu`

            dataframeMeanders.loc[:, 'arcCodeAnalysis'] |= bitsZulu 								# ... | (bitsZulu)
            dataframeMeanders.loc[:, 'arcCodeAnalysis'] //= 2**1 									# (... >> 1)

            dataframeMeanders.loc[bitsZulu <= 1, 'arcCodeAnalysis'] = 0 							# if 1 < bitsZulu
            del bitsZulu

            dataframeMeanders.loc[state.arcCodeMaximum <= dataframeMeanders['arcCodeAnalysis'], 'arcCodeAnalysis'] = 0

            return dataframeMeanders

        def recordArcCodes(dataframeMeanders: pandas.DataFrame) -> pandas.DataFrame:
            """Abstraction makes it easier to do things such as write to disk."""
            nonlocal dataframeAnalyzed

            次StopAnalyzed: int = state.次Target + int((0 < dataframeMeanders['arcCodeAnalysis']).sum())

            if state.次Target < 次StopAnalyzed:
                if len(dataframeAnalyzed.index) < 次StopAnalyzed:
                    warn(f"Lengthened `dataframeAnalyzed` from {len(dataframeAnalyzed.index)} to {次StopAnalyzed=}; n={state.n}, {state.boundary=}.", stacklevel=2)
                    dataframeAnalyzed = dataframeAnalyzed.reindex(index=pandas.RangeIndex(次StopAnalyzed), fill_value=0)

                dataframeAnalyzed.loc[state.次Target:次StopAnalyzed - 1, ['arcCodeAnalysis']] = (
                    dataframeMeanders.loc[(0 < dataframeMeanders['arcCodeAnalysis']), ['arcCodeAnalysis']
                                ].to_numpy(dtype=形ArcCode, copy=False)
                )

                dataframeAnalyzed.loc[state.次Target:次StopAnalyzed - 1, ['meanders']] = (
                    dataframeMeanders.loc[(0 < dataframeMeanders['arcCodeAnalysis']), ['meanders']
                                ].to_numpy(dtype=形Meanders, copy=False)
                )

                state.次Target = 次StopAnalyzed

            del 次StopAnalyzed

            return dataframeMeanders

        dataframeMeanders: pandas.DataFrame = pandas.DataFrame({
            'arcCode': pandas.Series(name='arcCode', data=dataframeAnalyzed['arcCodeAnalysis'], copy=False, dtype=形ArcCode)
            , 'arcCodeAnalysis': pandas.Series(name='arcCodeAnalysis', data=0, dtype=形ArcCode)
            , 'meanders': pandas.Series(name='meanders', data=dataframeAnalyzed['meanders'], copy=False, dtype=形Meanders)
            }
        )

        del dataframeAnalyzed
        goByeBye()

        state.bitWidthArcCode = int(dataframeMeanders['arcCode'].max()).bit_length()
        state.setBitsLocator()
        length: int = getTotalBuckets(state, len(dataframeMeanders.index))
        dataframeAnalyzed = pandas.DataFrame({
            'arcCodeAnalysis': pandas.Series(name='arcCodeAnalysis', data=0, index=pandas.RangeIndex(length), dtype=形ArcCode)
            , 'meanders': pandas.Series(name='meanders', data=0, index=pandas.RangeIndex(length), dtype=形Meanders)
            }, index=pandas.RangeIndex(length)
        )

        state.boundary -= 1
        state.set_arcCodeMaximum()

        state.次Target = 0

        dataframeMeanders = insertArcPair(dataframeMeanders)
        dataframeMeanders = recordArcCodes(dataframeMeanders)

        dataframeMeanders = analyzeBitsAlfa(dataframeMeanders)
        dataframeMeanders = recordArcCodes(dataframeMeanders)

        dataframeMeanders = analyzeBitsZulu(dataframeMeanders)
        dataframeMeanders = recordArcCodes(dataframeMeanders)

        dataframeMeanders = joinArcs(dataframeMeanders)
        dataframeMeanders = recordArcCodes(dataframeMeanders)
        del dataframeMeanders
        goByeBye()

        aggregateArcCodes()

    state.lookupMeanders = dict(zip(map(int, dataframeAnalyzed['arcCodeAnalysis']), map(int, dataframeAnalyzed['meanders']), strict=True))
    del dataframeAnalyzed
    return state

def doTheNeedful(state: StateMeanders) -> StateMeanders:
    """Compute `meanders` with a transfer matrix algorithm implemented in pandas.

    Parameters
    ----------
    state : StateMeanders
        The algorithm state.

    Returns
    -------
    state : StateMeanders
        The completed meander transfer state.
    """
    while 0 < state.boundary:
        if integersWide吗(state):
            state = countBigInt(state)
        else:
            state = count(state)
    return state
