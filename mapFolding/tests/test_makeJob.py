"""Generated Numba counting jobs, `mapFolding.kitAST.numba.makeJob.makeJobNumba`, and the datatype conversions in the source of a
Codon counting job, `mapFolding.kitAST.codon.makeJob.variableCompatibility`.
"""
from __future__ import annotations

from astToolkit import Make
from hunterMakesPy import raiseIfNone
from mapFolding.kitAST import IngredientsFunction
from mapFolding.kitAST.codon.makeJob import variableCompatibility
from mapFolding.kitAST.numba.kitNumba import parametersNumbaDefault
from mapFolding.kitAST.numba.makeJob import makeJobNumba
from mapFolding.kitFilesystem import readText
from mapFolding.tests import assertEqualTo
from pathlib import Path
from typing import TYPE_CHECKING
import ast
import pytest
import runpy

if TYPE_CHECKING:
	from mapFolding.kitAST.RecipeJob import RecipeJobTheorem2
	from mapFolding.oeis import OEISid

@pytest.mark.parametrize('useNumbaProgressBar', (False, True))
@pytest.mark.parametrize('job, oeisID, n', (
	pytest.param((2, 4), 'A001415', 4, id='p2x4-A001415-4')
	, pytest.param((3, 3, 3), 'A195646', 3, id='p3x3x3-A195646-3')
), indirect=['job'])
def test_makeJobNumba(job: RecipeJobTheorem2, useNumbaProgressBar: bool, oeisID: OEISid, n: int, expected: int) -> None:
	"""Running the generated module writes the folding count to the count file of `job`. (3, 3, 3) needs offsets of 16 bits."""
	runpy.run_path(str(makeJobNumba(job, useNumbaProgressBar=useNumbaProgressBar, parametersNumba=parametersNumbaDefault)), run_name='__main__')
	assertEqualTo(readText(Path(raiseIfNone(job.pathFilenameTotalFolds))).strip(), str(expected), makeJobNumba.__name__, job.state.mapShape
		, useNumbaProgressBar=useNumbaProgressBar)

@pytest.mark.parametrize('job', ((2, 4),), indirect=True, ids=['p2x4'])
@pytest.mark.parametrize('source, expected', (
	pytest.param('leaf1ndex < 4', 'leaf1ndex < 形TotalLeaves(4)', id='leaf1ndexLessThanFour'),
	pytest.param('4 < leaf1ndex', '形TotalLeaves(4) < leaf1ndex', id='fourLessThanLeaf1ndex'),
	pytest.param('gap1ndexCeiling < 4', 'gap1ndexCeiling < 形MaximumGaps(4)', id='gap1ndexCeilingLessThanFour'),
	pytest.param('4 < gap1ndexCeiling', '形MaximumGaps(4) < gap1ndexCeiling', id='fourLessThanGap1ndexCeiling'),
	pytest.param('chicken < leaf1ndex', 'chicken < leaf1ndex', id='chickenLessThanLeaf1ndex'),
	pytest.param('chicken - 4 < leaf1ndex', 'chicken - 4 < leaf1ndex', id='chickenLess4LessThanLeaf1ndex'),
	pytest.param('leaf1ndex < gap1ndexCeiling', 'leaf1ndex < 形TotalLeaves(gap1ndexCeiling)', id='leaf1ndexLessThanGap1ndexCeiling'),
	pytest.param('4 < chicken', '4 < chicken', id='fourLessThanChicken'),
))
def test_variableCompatibilityCompare(job: RecipeJobTheorem2, source: str, expected: str) -> None:
	"""`leaf1ndex` and `gap1ndexCeiling` are fields of the state, and `chicken` is not. A field that is the left operand converts the right
	operand, whether or not it is a constant. A field that is the right operand converts only a constant.

	(AI generated docstring)
	"""
	ingredientsFunction: IngredientsFunction = variableCompatibility(IngredientsFunction(Make.FunctionDef('hen', body=ast.parse(source).body)), job)
	assertEqualTo(ast.unparse(ast.fix_missing_locations(ingredientsFunction.astFunctionDef)), f'def hen():\n    {expected}', variableCompatibility.__name__, source)
