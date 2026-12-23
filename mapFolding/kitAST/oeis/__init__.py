"""Generate OEIS formula modules, their tests, and their reference samples.

(AI generated docstring)

You can use this package to regenerate `mapFolding.oeis.byFormula` and the tests of its formulas
from the symbolic relations in `mapFolding.oeis`, and to export functions to the package
`oeis_tools`. The transformations use `astToolkit` to build Python syntax.

Modules
-------
makeModules
	Regenerate the formula module, its tests, and their samples.
_byFormula
	Generate the functions of `mapFolding.oeis.byFormula` from the solved relations.
_exportFunctions
	Export OEIS functions of mapFolding, and their tests, to `oeis_tools`.
_exportSettings
	Supply the settings and the documentation of the exported modules.
_formulaDefault
	Select the formulas that compute a sequence when no selector applies.
_parametersTest
	Select the parameters of the tests of the formulas and of the triangle relations.
_tests
	Generate the test modules and the samples that they read.
"""

from __future__ import annotations
