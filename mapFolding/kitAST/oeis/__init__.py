"""Generate OEIS formula modules, their tests, and their reference samples.

(AI generated docstring)

You can use this package to regenerate `mapFolding.oeis.byFormula` and the tests of its formulas
from the symbolic relations in `mapFolding.oeis`. The transformations use `astToolkit` to build
Python syntax.

Modules
-------
makeModules
	Regenerate the formula module, its tests, and their samples.
_byFormula
	Generate the functions of `mapFolding.oeis.byFormula` from the solved relations.
_formulaDefault
	Select the formulas that compute a sequence when no selector applies.
_parametersTest
	Select the parameters of the tests of the formulas and of the triangle relations.
_tests
	Generate the test modules and the samples that they read.
"""

from __future__ import annotations
