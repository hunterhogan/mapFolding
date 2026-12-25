"""Count meanders with Polars queries that stream packed arch states between Parquet files.

(AI generated docstring)

You can count meanders whose transfer tables are larger than memory. Between boundaries, the arch
codes and their counts are Parquet files in a temporary directory. Each transfer streams the files
through Polars expressions, and the aggregation holds the distinct successors of one hash partition
at a time. The entry point accepts and returns a dictionary-backed
`mapFolding.dataBaskets.StateMeanders`, and the transfer records `state.lookupBoundaryValues`.

Contents
--------
Functions
	count
		Advance transfers while 128-bit integers hold the next step.
	doTheNeedful
		Complete a count with Polars transfers and Python-integer transfers as needed.
	flipDyckEndpoint
		Flip the matched endpoint of the first unbalanced arch.
	getDatatype
		Select the narrowest unsigned Polars integer for a bit width.
	integersWidePolars吗
		Determine whether the next transfer exceeds 128-bit integers.
	makeBuckets
		Make the successor arch codes and their counts before aggregation.
	transferArcCodes
		Aggregate the successors of one boundary into Parquet files and measure them.

Settings
	groupsPerPartition
		Limit the distinct arch codes that one aggregation holds in memory.
"""
from __future__ import annotations

from mapFolding.kitFilesystem import makeDirectoryTemporary, makePathFilename
from mapFolding.synthesized.matrixMeanders.matrixMeandersShare import countBigInt, integersWide吗
from mapFolding.theTypes import 形BoundaryValues
from mapFolding.theWidths import 工ceilingArcCode, 工ceilingArrayArcCode
from pathlib import Path
from tqdm.auto import tqdm
from typing import TYPE_CHECKING
import polars

if TYPE_CHECKING:
	from mapFolding.dataBaskets import StateMeanders
	from mapFolding.theTypes import 形DatatypePolars
	from os import PathLike
	from tempfile import TemporaryDirectory
	from typing import Never

"""Transfer flow, for each boundary:
1. Scan `arcCode` and `meanders` from the Parquet files of the boundary.
2. Make up to four successor `arcCode` from each `arcCode`; keep each successor below `arcCodeMaximum`. These are the buckets.
3. Measure the buckets: their quantity, the sum of their `meanders`, and the estimated quantity of distinct `arcCode`.
4. For each hash partition of the successor `arcCode`, sum `meanders` of each distinct `arcCode` and write a Parquet file.
5. Measure the distinct `arcCode`: their quantity, the largest `arcCode`, the largest `meanders`, and the sum of `meanders`.
6. If the sum of `meanders` differs from the sum in step 3, a sum wrapped around: repeat steps 4 and 5 with 128-bit `meanders`.

No step holds a table of the boundary in memory: each query streams, and step 4 holds the distinct `arcCode` of one partition.
"""

groupsPerPartition: int = 2**26
"""Polars needs about 60 bytes for each distinct `arcCode` in an aggregation, so 2**26 is about 4 GB."""

def count(state: StateMeanders, pathParent: PathLike[str] | None = None) -> StateMeanders:
	"""Count meanders with a transfer matrix algorithm implemented in Polars.

	Parameters
	----------
	state : StateMeanders
		The algorithm state.
	pathParent : PathLike[str] | None = None
		Directory for the temporary Parquet files. `None` selects the temporary directory of Python's
		`tempfile` module.

	Returns
	-------
	state : StateMeanders
		Updated state with `boundary`, `lookupMeanders`, and `lookupBoundaryValues`.
	"""
	directoryArcCodes: TemporaryDirectory[str] = makeDirectoryTemporary(pathParent)
	totalMeanders: int = sum(state.lookupMeanders.values())
	datatypeMeanders: 形DatatypePolars = getDatatype(max(state.lookupMeanders.values()).bit_length())

	polars.DataFrame({
		'arcCode': polars.Series(values=state.lookupMeanders.keys(), dtype=getDatatype(state.bitWidthArcCode))
		, 'meanders': polars.Series(values=state.lookupMeanders.values(), dtype=datatypeMeanders)
		}).write_parquet(makePathFilename(Path(directoryArcCodes.name), 'arcCodes', suffix='.parquet'))

	if state.boundary + 1 == state.n:
		state.lookupBoundaryValues[state.n] = 形BoundaryValues(
			buckets=0
			, arcCodes=len(state.lookupMeanders)
			, bitWidthArcCode=state.bitWidthArcCode
			, bitWidthMeanders=max(state.lookupMeanders.values()).bit_length()
		)
	state.lookupMeanders = {}

	tqdmBoundary: tqdm[Never] = tqdm(total=state.n, initial=state.n - state.boundary, postfix={'boundary': state.boundary}, disable=state.n < 28)
	while 0 < state.boundary and not integersWidePolars吗(state, totalMeanders):
		state.setBitsLocator()
		state.boundary -= 1
		state.set_arcCodeMaximum()
		tqdmBoundary.set_postfix(boundary=state.boundary)

		directoryAnalyzed, boundaryValues, totalMeandersBuckets, totalMeandersAnalyzed = transferArcCodes(directoryArcCodes, state, datatypeMeanders, pathParent)
		if totalMeandersAnalyzed != totalMeandersBuckets:
			directoryAnalyzed.cleanup()
			datatypeMeanders = polars.UInt128
			directoryAnalyzed, boundaryValues, totalMeandersBuckets, totalMeandersAnalyzed = transferArcCodes(directoryArcCodes, state, datatypeMeanders, pathParent)

		directoryArcCodes.cleanup()
		directoryArcCodes = directoryAnalyzed
		totalMeanders = totalMeandersAnalyzed
		state.bitWidthArcCode = boundaryValues.bitWidthArcCode
		state.lookupBoundaryValues[state.boundary + 1] = boundaryValues
		if not totalMeanders:
			state.boundary = 0
		tqdmBoundary.update()

	tqdmBoundary.close()

	state.lookupMeanders = dict(polars.read_parquet(Path(directoryArcCodes.name)).iter_rows())
	directoryArcCodes.cleanup()
	return state

def flipDyckEndpoint(bits: polars.Expr, bitWidthArcCode: int, datatypeArcCode: 形DatatypePolars) -> polars.Expr:
	"""Flip the matched endpoint of the first unbalanced arch in `bits`.

	(AI generated docstring)

	`bits` holds one side of a packed arch state at the even bit positions. Starting at bit 2, each
	clear even bit adds one to a running balance and each set even bit subtracts one. The expression
	flips the even bit at which the balance first becomes negative. The balance after `k` steps is
	`k - 2 * popcount(bits & mask_k)`, where `mask_k` selects bits 2, 4, ..., 2k, so the balance first
	becomes negative at the smallest `k` with `2 * popcount(bits & mask_k) == k + 1`, which is odd.
	Each `k` is an independent expression, and `polars.coalesce` selects the smallest.

	Parameters
	----------
	bits : polars.Expr
		One side of a packed arch state. Every value must have a matched endpoint.
	bitWidthArcCode : int
		Bit length of the largest packed arch state, which bounds the search.
	datatypeArcCode : 形DatatypePolars
		Integer type of `bits`.

	Returns
	-------
	bitsFlipped : polars.Expr
		`bits` with the matched endpoint flipped.

	See Also
	--------
	`mapFolding.synthesized.matrixMeanders.matrixMeandersShare.flipDyckEndpoint`
		The NumPy ufunc for the same flip.
	"""
	def flipAtBalanceNegative(次step: int) -> polars.Expr:
		return polars.when((bits & ((4 ** (次step + 1) - 4) // 3)).bitwise_count_ones() * 2 == 次step + 1).then(polars.lit(4 ** 次step, dtype=datatypeArcCode))
	return bits ^ polars.coalesce(map(flipAtBalanceNegative, range(1, bitWidthArcCode // 2 + 2, 2)))

def getDatatype(bitWidth: int) -> 形DatatypePolars:
	"""Select the narrowest unsigned Polars integer that holds `bitWidth` bits.

	Parameters
	----------
	bitWidth : int
		Bits that each value needs.

	Returns
	-------
	datatype : 形DatatypePolars
		`polars.UInt64` for at most 64 bits; otherwise `polars.UInt128`.
	"""
	datatype: 形DatatypePolars = polars.UInt64
	if 64 < bitWidth:
		datatype = polars.UInt128
	return datatype

def integersWidePolars吗(state: StateMeanders, totalMeanders: int) -> bool:
	"""Determine whether the next transfer step exceeds 128-bit integers.

	(AI generated docstring)

	The successor formulas need up to four bits beyond the widest `arcCode`. Each input produces at
	most four contributions, so four times `totalMeanders` bounds every aggregated count in the next
	step. Polars sums 64-bit counts that might wrap around, and `count` detects a wrapped sum, so this
	bound limits only the 128-bit integers.

	Parameters
	----------
	state : StateMeanders
		The algorithm state. `state.bitWidthLimit` counts the usable bits.
	totalMeanders : int
		Sum of the counts of the current boundary.

	Returns
	-------
	integersWide : bool
		Whether the next transfer needs more bits than `state.bitWidthLimit`.
	"""
	state.meandersActive = totalMeanders
	return state.bitWidthLimit < 工ceilingArrayArcCode(state).bit_length()

def makeBuckets(lazyArcCodes: polars.LazyFrame, state: StateMeanders) -> polars.LazyFrame:
	"""Make the successor `arcCode` of each `arcCode` with its `meanders`, before aggregation.

	(AI generated docstring)

	Each `arcCode` has up to four successors. A successor that does not apply is null, and the
	query keeps only successors below `state.arcCodeMaximum`. The query is lazy and streams in
	batches, so no table of successors exists in memory.

	Parameters
	----------
	lazyArcCodes : polars.LazyFrame
		Columns `arcCode` and `meanders` of the boundary before the transfer. The query widens
		`arcCode` to hold four more bits.
	state : StateMeanders
		The algorithm state, with the boundary already reduced and `bitsLocator` set.

	Returns
	-------
	lazyBuckets : polars.LazyFrame
		Columns `arcCode` and `meanders`, with repeated `arcCode`.

	Formulas
	--------
	```python
		arcCode = ((bitsZulu << 1) | bitsAlfa) << 2 | 3
		if 1 < bitsAlfa:
			arcCode = (bitsAlfaIsEven << 1) | (bitsAlfa >> 2) | (bitsZulu << 3)
		if 1 < bitsZulu:
			arcCode = bitsZuluIsEven | (bitsAlfa << 2) | (bitsZulu >> 1)
		if 1 < bitsAlfa and 1 < bitsZulu and (bitsAlfaIsEven or bitsZuluIsEven):
			arcCode = (((bitsZulu >> 2) << 3) | bitsAlfa) >> 2, after flipping the matched endpoint of
			`bitsAlfa` if only `bitsAlfa` is even, or of `bitsZulu` if only `bitsZulu` is even.
	```
	"""
	datatypeArcCode: 形DatatypePolars = getDatatype(工ceilingArcCode(state).bit_length())
	bitsAlfa: polars.Expr = polars.col('arcCode') & state.bitsLocator
	bitsZulu: polars.Expr = polars.col('arcCode') // 2 & state.bitsLocator
	bitsAlfaIsEven: polars.Expr = bitsAlfa & 1 ^ 1
	bitsZuluIsEven: polars.Expr = bitsZulu & 1 ^ 1
	bitsAlfaHasArcs: polars.Expr = 1 < bitsAlfa
	bitsZuluHasArcs: polars.Expr = 1 < bitsZulu

	return lazyArcCodes.with_columns(polars.col('arcCode').cast(datatypeArcCode)).select(
		polars.col('meanders')
		, arcCodeInsertArcPair=(bitsZulu * 2 | bitsAlfa) * 4 | 3
		, arcCodeDragBitsAlfa=polars.when(bitsAlfaHasArcs).then(bitsAlfaIsEven * 2 | bitsAlfa // 4 | bitsZulu * 8)
		, arcCodeDragBitsZulu=polars.when(bitsZuluHasArcs).then(bitsZuluIsEven | bitsAlfa * 4 | bitsZulu // 2)
		, arcCodeJoinArcs=polars.when(bitsAlfaHasArcs & bitsZuluHasArcs & (0 < (bitsAlfaIsEven | bitsZuluIsEven))).then(
			((polars.when(bitsZuluIsEven > bitsAlfaIsEven).then(flipDyckEndpoint(bitsZulu, state.bitWidthArcCode, datatypeArcCode)).otherwise(bitsZulu) // 4 * 8)
			| polars.when(bitsAlfaIsEven > bitsZuluIsEven).then(flipDyckEndpoint(bitsAlfa, state.bitWidthArcCode, datatypeArcCode)).otherwise(bitsAlfa)
			) // 4)
	).unpivot(index='meanders', value_name='arcCode').select('arcCode', 'meanders').filter(polars.col('arcCode') < state.arcCodeMaximum)

def transferArcCodes(directoryArcCodes: TemporaryDirectory[str], state: StateMeanders, datatypeMeanders: 形DatatypePolars, pathParent: PathLike[str] | None) -> tuple[TemporaryDirectory[str], 形BoundaryValues, int, int]:
	"""Aggregate the successors of the boundary in `directoryArcCodes` into a new directory.

	(AI generated docstring)

	A first streaming query measures the buckets. The estimated quantity of distinct successors
	selects the quantity of hash partitions, so that one aggregation holds at most about
	`groupsPerPartition` distinct `arcCode`. Each partition then streams every bucket, keeps the
	successors of its partition, sums their `meanders`, and writes one Parquet file. A last
	streaming query measures the distinct `arcCode`.

	Parameters
	----------
	directoryArcCodes : TemporaryDirectory[str]
		Parquet files with columns `arcCode` and `meanders` of the boundary before the transfer.
	state : StateMeanders
		The algorithm state, with the boundary already reduced.
	datatypeMeanders : 形DatatypePolars
		Integer type for `meanders` and their sums. A 64-bit sum can wrap around.
	pathParent : PathLike[str] | None
		Directory for the new temporary directory.

	Returns
	-------
	directoryAnalyzed : TemporaryDirectory[str]
		Parquet files with each distinct successor `arcCode` and its summed `meanders`.
	boundaryValues : 形BoundaryValues
		The size of the transfer.
	totalMeandersBuckets : int
		Sum of `meanders` of the successors before aggregation.
	totalMeandersAnalyzed : int
		Sum of the summed `meanders` in `directoryAnalyzed`. It differs from `totalMeandersBuckets`
		only if a 64-bit sum wrapped around.
	"""
	lazyBuckets: polars.LazyFrame = makeBuckets(polars.scan_parquet(Path(directoryArcCodes.name)).with_columns(
		polars.col('meanders').cast(datatypeMeanders)), state)

	measurementBuckets: dict[str, int] = lazyBuckets.select(
		polars.len().alias('buckets')
		, polars.col('meanders').cast(polars.UInt128).sum().alias('totalMeanders')
		, polars.col('arcCode').approx_n_unique().alias('arcCodes')
	).collect(engine='streaming').row(0, named=True)

	directoryAnalyzed: TemporaryDirectory[str] = makeDirectoryTemporary(pathParent)
	totalPartitions: int = measurementBuckets['arcCodes'] // groupsPerPartition + 1
	次partition: int = 0
	while 次partition < totalPartitions:
		(lazyBuckets.filter(polars.col('arcCode').hash() % totalPartitions == 次partition)
			.group_by('arcCode').agg(polars.col('meanders').sum())
			.sink_parquet(makePathFilename(Path(directoryAnalyzed.name), 'arcCodes', str(次partition), suffix='.parquet')))
		次partition += 1

	measurementAnalyzed: dict[str, int] = polars.scan_parquet(Path(directoryAnalyzed.name)).select(
		polars.len().alias('arcCodes')
		, polars.col('arcCode').max().fill_null(0)
		, polars.col('meanders').max().fill_null(0)
		, polars.col('meanders').cast(polars.UInt128).sum().alias('totalMeanders')
	).collect(engine='streaming').row(0, named=True)

	return (directoryAnalyzed
		, 形BoundaryValues(
			buckets=measurementBuckets['buckets']
			, arcCodes=measurementAnalyzed['arcCodes']
			, bitWidthArcCode=measurementAnalyzed['arcCode'].bit_length()
			, bitWidthMeanders=measurementAnalyzed['meanders'].bit_length())
		, measurementBuckets['totalMeanders']
		, measurementAnalyzed['totalMeanders'])

def doTheNeedful(state: StateMeanders, pathParent: PathLike[str] | None = None) -> StateMeanders:
	"""Compute `meanders` with a transfer matrix algorithm implemented in Polars.

	Polars stores `arcCode` and `meanders` in 64-bit or 128-bit unsigned integers, so the state uses
	a `bitWidthLimit` of 128. A transfer that needs more bits runs with Python integers.

	Parameters
	----------
	state : StateMeanders
		The algorithm state.
	pathParent : PathLike[str] | None = None
		Directory for the temporary Parquet files. `None` selects the temporary directory of Python's
		`tempfile` module.

	Returns
	-------
	state : StateMeanders
		The completed meander transfer state.
	"""
	state.bitWidthLimit = polars.select(polars.UInt128.max()).item().bit_length()
	while 0 < state.boundary:
		if integersWide吗(state):
			state = countBigInt(state)
		else:
			state = count(state, pathParent)
	return state
