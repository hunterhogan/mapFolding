"""Generate synchronous, asynchronous, and pruning symmetric counting modules.

(AI generated docstring)

You can use this package to add symmetry filtering to map-folding source, derive counting
variants, move filtering into queued workers, and prune the search. The raw syntax module provides
reusable nodes.

Modules
-------
makeModules
	Generate synchronous symmetric counting and Theorem 2 modules.
makeModulesAsynchronous
	Generate queued background symmetry filtering.
makeModulesPrune
	Generate counting modules that discard asymmetric foldings during the search.
rawMaterials
	Expose symmetry-filter call and count-adjustment syntax.
"""
