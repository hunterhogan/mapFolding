"""Record the transfer sizes of matrix meander counts in `research/matrixMeanders/data/nBoundaryArc.csv`."""
from __future__ import annotations

from mapFolding.theSSOT import settingsPackage
from mapFolding.theTypes import 形BoundaryValues
from typing import TYPE_CHECKING
import polars

if TYPE_CHECKING:
	from mapFolding.dataBaskets import StateMeanders
	from pathlib import Path

pathFilenameBoundaryValues: Path = settingsPackage.pathPackage.parent / 'research' / 'matrixMeanders' / 'data' / 'nBoundaryArc.csv'

def writeBoundaryValues(state: StateMeanders, pathFilename: Path = pathFilenameBoundaryValues) -> None:
	"""Replace the rows of `state.kind` and `state.n` in `pathFilename` with `state.lookupBoundaryValues`.

	Parameters
	----------
	state : StateMeanders
		A completed count from `mapFolding.algorithms.matrixMeandersPolars`, which records every boundary.
	pathFilename : Path = pathFilenameBoundaryValues
		CSV file with the columns `kind`, `n`, `boundary`, and the fields of `形BoundaryValues`.
	"""
	boundaryValues: polars.DataFrame = polars.DataFrame(
		data=list(state.lookupBoundaryValues.values()), schema=list(形BoundaryValues._fields), orient='row'
	).select(
		kind=polars.lit(state.kind)
		, n=polars.lit(state.n)
		, boundary=polars.Series(values=state.lookupBoundaryValues.keys())
		, buckets='buckets'
		, arcCodes='arcCodes'
		, bitWidthArcCode='bitWidthArcCode'
		, bitWidthMeanders='bitWidthMeanders'
	)
	tableBoundaryValues: polars.DataFrame = polars.read_csv(pathFilename, schema=boundaryValues.schema)
	#=SIN= sort: the file groups rows by `kind` ('semi' before 'meanders'), then ascending `n`, then descending `boundary`.
	polars.concat([
		tableBoundaryValues.filter((polars.col('kind') != state.kind) | (polars.col('n') != state.n))
		, boundaryValues
	]).sort(['kind', 'n', 'boundary'], descending=[True, False, True], maintain_order=True).write_csv(pathFilename)
