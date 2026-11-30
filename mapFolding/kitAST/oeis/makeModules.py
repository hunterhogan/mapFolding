"""Regenerate `mapFolding.oeis.byFormula`, the tests of its formulas and of the triangle relations, and their samples.

(AI generated docstring)

You can regenerate the modules after changing the symbolic relations in `mapFolding.oeis`.

Contents
--------
Functions
	makeModulesOEIS
		Regenerate the formula module, its tests, and their samples.
"""
from __future__ import annotations

from mapFolding.kitAST.oeis._byFormula import makeByFormula, makeLookupSolutions
from mapFolding.kitAST.oeis._parametersTest import makeParametersFormula, makeParametersRelation, makeReferences
from mapFolding.kitAST.oeis._tests import makeSamples, makeTestsByFormula, makeTestsTriangle
from mapFolding.kitAST.theSSOT import defaultOEIS
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from mapFolding.kitAST.oeis._byFormula import 形Solution
	from mapFolding.kitAST.oeis._parametersTest import 形ParameterFormula, 形ParameterRelation
	from mapFolding.oeis import OEISid

def makeModulesOEIS() -> None:
	"""Regenerate the formula module, its tests, and their samples.

	(AI generated docstring)

	The same solved relations supply the generated functions and the tests of their formulas. The samples module keeps
	its recorded values and gains each value that a new test reads. The function uses
	`mapFolding.kitAST.theSSOT.defaultOEIS` for the identifiers and destinations, and it overwrites the four modules.

	See Also
	--------
	`mapFolding.oeis._symbolic.makeSolutionsSymbolic`
		Obtain the sequence formulas and their applicability conditions.
	"""
	lookupSolutions: dict[OEISid, tuple[形Solution, ...]] = makeLookupSolutions()
	makeByFormula(lookupSolutions, defaultOEIS)
	boxOfParametersFormula: tuple[形ParameterFormula, ...] = makeParametersFormula(lookupSolutions)
	boxOfParametersRelation: tuple[形ParameterRelation, ...] = makeParametersRelation()
	makeSamples(makeReferences(boxOfParametersFormula, boxOfParametersRelation), defaultOEIS)
	makeTestsByFormula(boxOfParametersFormula, defaultOEIS)
	makeTestsTriangle(boxOfParametersRelation, defaultOEIS)

if __name__ == '__main__':
	makeModulesOEIS()
