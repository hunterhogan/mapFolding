"""Hand-made algorithms and formulas.

Modules
-------
daoOfMapFolding
	Count multidimensional map foldings with insertion search.
foldsSymmetric
	Count rotationally symmetric stamp foldings.
iff
	Check leaf arrangements for forbidden crease crossings.
insertion
	Generate and save arch-diagram representatives by inserting leaves.
matrixAxis
	Supply the novel functions from which the axis-meander modules are synthesized.
matrixMeanders
	Count meanders with dictionary-based transfer states.
matrixMeandersNumPy
	Count meanders with NumPy array storage.
matrixMeandersPandas
	Count meanders with Pandas table storage.
matrixMeandersPolars
	Count meanders with Polars queries that stream Parquet storage.
matrixMeandersShare
	Initialize meander states, check integer capacity, and prune dictionary states.
permutations
	Generate stamp-folding and meander permutations.
permutationsBilateral
	Count ordinary or symmetric semi-meanders with bilateral search.
permutationsBilateralConcurrent
	Count ordinary or symmetric semi-meanders with bilateral search in worker processes.
catalanArch
	Enumerate arch codes and count successive endpoint removals.
"""

from __future__ import annotations
