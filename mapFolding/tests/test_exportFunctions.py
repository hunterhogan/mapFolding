"""The transformations that export functions of mapFolding to `oeis_tools`, `mapFolding.kitAST.oeis._exportFunctions`.

The `testing` dependency group does not install the `export` group, so without `astToolFactory`, `conftest.py` excludes this module.
"""
from __future__ import annotations

from astToolFactory.documentation import aDocument, Docstring
from astToolkit import Be, Make
from humpy_cytoolz import compose_left
from hunterMakesPy import raiseIfNone
from importlib.util import module_from_spec, spec_from_file_location
from mapFolding.kitAST.oeis._exportFunctions import (
	addParameterTerms, conformPython, exportCallables, exportRecipe, makeLookupSnakeCase, makeLookupTypes, renameIdentifiers, setDocstring, substituteNames)
from mapFolding.kitAST.oeis._exportSettings import boxOfRecipes, defaultExport, headerHARDCODED
from mapFolding.tests import assertEqualTo
from mapFolding.tests.dataSamples.sourcesPython import sourceReceiverTriangles
from operator import attrgetter
from typing import Any, TYPE_CHECKING
import ast
import pytest

if TYPE_CHECKING:
	from collections.abc import Mapping
	from mapFolding.kitAST.oeis._exportSettings import RecipeExport
	from pathlib import Path
	from types import ModuleType

@pytest.fixture
def receiver() -> dict[str, Any]:
	"""Namespace of the receiving module after its functions gain the parameter for terms."""
	astModule: ast.Module = ast.parse(sourceReceiverTriangles)
	addParameterTerms(astModule, defaultExport)
	namespace: dict[str, Any] = {}
	#=SIN= `exec`: only a run shows that a changed function has the intended behavior.
	exec(ast.unparse(ast.fix_missing_locations(astModule)), namespace)  # ruff: ignore[exec]
	return namespace

@pytest.mark.parametrize('identifier, arguments', (
	pytest.param('get_triangle', (), id='get_triangle'),
	pytest.param('get_triangle_cells', (), id='get_triangle_cells'),
	pytest.param('get_triangle_diagonal', (1,), id='get_triangle_diagonal'),
))
def test_addParameterTerms(receiver: dict[str, Any], identifier: str, arguments: tuple[int, ...]) -> None:
	"""Supplied terms replace the download, and they can start after the offset. The ID must be valid even with supplied terms."""
	assertEqualTo(receiver[identifier]('A400429', *arguments, terms={5: 19}), (2, {5: 19}), addParameterTerms.__name__, identifier)
	assertEqualTo(receiver[identifier]('A400429', *arguments, terms={}), (2, {}), addParameterTerms.__name__, identifier)
	assertEqualTo(receiver[identifier]('A400429', *arguments, 3), (3, {3: 13, 4: 17}), addParameterTerms.__name__, identifier)
	with pytest.raises(ValueError, match='offset'):
		receiver[identifier]('A400429', *arguments)
	with pytest.raises(ValueError, match='invalid'):
		receiver[identifier]('B400429', *arguments, 3, {5: 19})

@pytest.mark.parametrize('source, expected', (
	pytest.param('def north[T: int](east: T) -> T:\n    return east', 'def north(east: T) -> T:\n    return east', id='typeParameters'),
	pytest.param('dict(map(zip, map(south, east), west, strict=True))', 'dict(map(zip, map(south, east), west))', id='mapStrict'),
	pytest.param('zip(east, west, strict=True)', 'zip(east, west, strict=True)', id='zipStrict'),
	pytest.param('formatOEISid(oeisID)', 'oeisID', id='formatOEISid'),
	pytest.param('sorted(DOTitems(east))', 'sorted(east.items())', id='DOTitems'),
	pytest.param("makePathFilename(east / 'seq', north)", "east / 'seq' / north", id='makePathFilename'),
	pytest.param("makePathFilename(east / 'seq', north, suffix='.seq')", "east / 'seq' / (north + '.seq')", id='makePathFilename-suffix'),
	pytest.param('readText(east)', "east.read_text(encoding='utf-8')", id='readText'),
	pytest.param("readText(east, default='')", "readText(east, default='')", id='readText-default'),
	pytest.param('writeText(west, east)', "east.parent.mkdir(parents=True, exist_ok=True)\neast.write_text(west, encoding='utf-8')", id='writeText'),
	pytest.param('assertEqualTo(north(east), west, north.__name__, east)', 'assert north(east) == west', id='assertEqualTo'),
	pytest.param('getTriangle(oeisID)', 'getTriangle(oeisID, terms=valuesKnown)', id='getTriangle'),
	pytest.param("pytest.mark.parametrize('valuesKnown, west', east, indirect=['valuesKnown'])", "pytest.mark.parametrize('valuesKnown, west', east)"
		, id='indirect-valuesKnown'),
	pytest.param("pytest.mark.parametrize('pathTerms, west', east, indirect=['pathTerms'])"
		, "pytest.mark.parametrize('pathTerms, west', east, indirect=['pathTerms'])", id='indirect-pathTerms'),
))
def test_conformPython(source: str, expected: str) -> None:
	astModule: ast.Module = ast.parse(source)
	conformPython(astModule, defaultExport)
	assertEqualTo(ast.unparse(astModule), expected, conformPython.__name__, source)

@pytest.mark.parametrize('source, lookupIdentifiers, expected', (
	pytest.param('def goNorth(eastWest, Path, 次diagonal):\n    return goNorth(eastWest=eastWest.goSouth)', {'次diagonal': 'diagonal_index'}
		, 'def go_north(east_west, Path, diagonal_index):\n    return go_north(east_west=east_west.goSouth)', id='function'),
	pytest.param("pytest.mark.parametrize('oeisID, eastWest', (('oeisID, southward', 1),), indirect=['oeisID'])\ndef test(oeisID, eastWest):\n    pass"
		, {'oeisID': 'oeis_id'}, "pytest.mark.parametrize('oeis_id, east_west', (('oeisID, southward', 1),), indirect=['oeis_id'])\n"
		'\ndef test(oeis_id, east_west):\n    pass', id='parametrize'),
	pytest.param("pytest.mark.parametrize('oeisID', east, indirect=True)", {'oeisID': 'oeis_id'}
		, "pytest.mark.parametrize('oeis_id', east, indirect=True)", id='indirectTrue'),
))
def test_renameIdentifiers(source: str, lookupIdentifiers: Mapping[str, str], expected: str) -> None:
	"""An attribute, a class, and a string that is not the names of parameters keep their spelling."""
	astModule: ast.Module = ast.parse(source)
	renameIdentifiers(astModule, makeLookupSnakeCase(astModule, lookupIdentifiers))
	assertEqualTo(ast.unparse(astModule), expected, renameIdentifiers.__name__, source, lookupIdentifiers)

@pytest.mark.parametrize('source', ('def north():\n    """Go."""\n    return 13', 'def north():\n    return 13'), ids=['present', 'absent'])
def test_setDocstring(source: str) -> None:
	"""The function keeps every statement that is not its docstring."""
	astModule: ast.Module = ast.parse(source)
	setDocstring(astModule, Docstring('north', aDocument('Go north.')))
	assertEqualTo(ast.unparse(astModule), 'def north():\n    """Go north."""\n    return 13', setDocstring.__name__, source)

def test_substituteNames() -> None:
	"""A type alias becomes its value, and a type that the receiver lacks becomes the name of its replacement."""
	astModule: ast.Module = ast.parse('def north(east: cobra, west: OEISid) -> None: ...')
	substituteNames(astModule, makeLookupTypes(ast.parse('type cobra = Mapping[int, int]'), {'OEISid': 'str'}))
	assertEqualTo(ast.unparse(astModule), 'def north(east: Mapping[int, int], west: str) -> None:\n    ...', substituteNames.__name__)

@pytest.mark.parametrize('recipe', boxOfRecipes, ids=attrgetter('名Module'))
def test_exportRecipe(tmp_path: Path, recipe: RecipeExport) -> None:
	"""Each module has the license, a docstring, and the functions of its recipe, and it does not depend on mapFolding."""
	pathFilename: Path = tmp_path.joinpath(*recipe.logicalPathInfix.split('.'), f'{recipe.名Module}.py')
	pathFilename.parent.mkdir(parents=True)
	pathFilename.write_text(sourceReceiverTriangles, encoding='utf-8')
	assertEqualTo(exportRecipe(recipe, pathRoot=tmp_path), pathFilename, exportRecipe.__name__, recipe.名Module)
	source: str = pathFilename.read_text(encoding='utf-8')
	astModule: ast.Module = ast.parse(source)
	boxOfFunctions: list[str] = [*map(attrgetter('name'), filter(Be.FunctionDef, astModule.body))]
	assert source.startswith(headerHARDCODED), f'{recipe.名Module} lacks the license.'
	assert ast.get_docstring(astModule), f'{recipe.名Module} lacks a docstring.'
	assert 'mapFolding' not in source, f'{recipe.名Module} mentions mapFolding.'
	assertEqualTo(len(boxOfFunctions), len(set(boxOfFunctions)), exportRecipe.__name__, recipe.名Module)
	assert {*map(attrgetter('identifier'), recipe.boxOfDocstrings)}.issubset(boxOfFunctions), f'{recipe.名Module} lacks {boxOfFunctions = }.'

def test_exportCallables(tmp_path: Path) -> None:
	"""The exported functions keep a store of terms without mapFolding."""
	recipe, = filter(compose_left(attrgetter('名Module'), 'terms'.__eq__), boxOfRecipes)
	pathFilename: Path = exportCallables(Make.Module([Make.Expr(Make.Constant('Keep terms.'))]), recipe, pathFilename=tmp_path / 'terms.py')
	specification = raiseIfNone(spec_from_file_location('oeis_tools.terms', pathFilename))
	terms: ModuleType = module_from_spec(specification)
	raiseIfNone(specification.loader).exec_module(terms)
	assertEqualTo(terms.update_terms('A400429', {3: 13, 2: 11}, tmp_path), tmp_path / 'files' / 'A400' / 'b400429.txt', exportCallables.__name__)
	terms.update_terms('A400429', {2: 719, 4: 17}, tmp_path)
	assertEqualTo(terms.read_terms('A400429', tmp_path), {2: 11, 3: 13, 4: 17}, exportCallables.__name__)
