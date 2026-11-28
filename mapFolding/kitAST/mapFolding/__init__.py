"""Generate multidimensional map-folding source variants.

(AI generated docstring)

You can use this package to regenerate sequential, parallel, initialization, and Theorem 2
counting modules from the configured source algorithm.

Modules
-------
makeModules
	Coordinate regeneration of multidimensional counting modules.
"""

from __future__ import annotations

from mapFolding.kitAST.mapFolding._count import (
	makeInlineNumba as makeInlineNumba, makeInlineParallelNumba as makeInlineParallelNumba, makeTheorem2 as makeTheorem2,
	makeTheorem2Numba as makeTheorem2Numba, trimTheorem2 as trimTheorem2)
from mapFolding.kitAST.mapFolding._doTheNeedful import makeInitializeState as makeInitializeState
