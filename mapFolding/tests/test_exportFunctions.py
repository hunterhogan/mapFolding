"""The transformations in `mapFolding.kitAST.oeis._exportFunctions`, and the modules that they write for `oeis_tools`.

(AI generated docstring)

The dependency group `testing` does not install the group `export`, so without pydantic, `conftest.py` excludes this module.
`ast.unparse` formats every expected source of a transformation of syntax.
"""
from __future__ import annotations

from astToolkit import Be, Make, NodeTourist, Then
from mapFolding.kitAST.oeis._exportFunctions import (
	assertPlainly, conformCase, exportCallables, makeModulesExport, removeMapStrict, substituteNames, wrapDocstrings)
from mapFolding.kitAST.oeis._exportSettings import defaultExport, docstringModule, docstringTests, headerExport
from mapFolding.kitFilesystem import readText
from mapFolding.tests import assertEqualTo
from mapFolding.tests.dataSamples.sourcesPython import sourceImportsMapFolding
from mapFolding.tests.dataSamples.triangles import triangleDense
from pathlib import Path
from runpy import run_path
from typing import TYPE_CHECKING
import ast
import pytest

if TYPE_CHECKING:
	from collections.abc import Callable, Mapping
	from mapFolding.theTypes import Default, DefaultOverride
	from typing import Any, TypeIs

markParametrizeIdentifiers: pytest.MarkDecorator = pytest.mark.parametrize('identifiers', (pytest.param(defaultExport, id='defaultExport'),), indirect=True)
markParametrizeTriangleIndex: pytest.MarkDecorator = pytest.mark.parametrize('identifiers, expected', (
	pytest.param({**defaultExport, 'module': {**defaultExport['module'], 'triangleIndex': 'compass'}}, 'src/oeis_tools/compass.py', id='triangleIndex'),
), indirect=['identifiers'])

@pytest.mark.parametrize('source, 名Callable, expected', (
	pytest.param('assertEqualTo(north(east), west, north.__name__, east)', 'assertEqualTo', 'assert north(east) == west', id='argumentsExtra'),
	pytest.param('def test_north():\n    assertEqualTo(north(13), 17)\n    assertEqualTo(north(19), 23)', 'assertEqualTo'
		, 'def test_north():\n    assert north(13) == 17\n    assert north(19) == 23', id='insideFunction'),
	pytest.param('assertEqualTo(north, south)\nassertAlike(east, west)', 'assertAlike', 'assertEqualTo(north, south)\nassert east == west'
		, id='callableOther'),
))
def test_assertPlainly(source: str, 名Callable: str, expected: str) -> None:
	astModule: ast.Module = ast.parse(source)
	assertPlainly(astModule, 名Callable)
	assertEqualTo(ast.unparse(astModule), expected, assertPlainly.__name__, source, 名Callable)

@pytest.mark.parametrize('source, expected', (
	pytest.param('map(north, east, west, strict=True)', 'map(north, east, west)', id='map'),
	pytest.param('map(north, east)', 'map(north, east)', id='strictAbsent'),
	pytest.param('zip(map(north, east, strict=True), west, strict=True)', 'zip(map(north, east), west, strict=True)', id='mapInsideZip'),
	pytest.param('map(north, map(south, east, west, strict=True), strict=True)', 'map(north, map(south, east, west))', id='mapInsideMap'
		, marks=pytest.mark.xfail(strict=True, reason='`NodeChanger` does not descend into a `map` that has `strict`, so an inner `map` keeps the parameter.')),
))
def test_removeMapStrict(source: str, expected: str) -> None:
	astModule: ast.Module = ast.parse(source)
	removeMapStrict(astModule)
	assertEqualTo(ast.unparse(astModule), expected, removeMapStrict.__name__, source)

@pytest.mark.parametrize('source, lookupReplacements, expected', (
	pytest.param('def north(east: OEISid, west: 形Triangle) -> OEISid:\n    return east'
		, {'OEISid': Make.Name('str'), '形Triangle': Make.Subscript(Make.Name('list'), Make.Name('int'))}
		, 'def north(east: str, west: list[int]) -> str:\n    return east', id='annotations'),
	pytest.param('north = primes[primes[0]]', {'primes': Make.Tuple([Make.Constant(2), Make.Constant(3)])}, 'north = (2, 3)[(2, 3)[0]]', id='nested'),
	pytest.param("compass.primes(primes='primes')", {'primes': Make.Constant(13)}, "compass.primes(primes='primes')", id='notNames'),
))
def test_substituteNames(source: str, lookupReplacements: Mapping[str, ast.expr], expected: str) -> None:
	"""An attribute, a keyword, and a string are not names, so they do not change.

	(AI generated docstring)
	"""
	astModule: ast.Module = ast.parse(source)
	substituteNames(astModule, lookupReplacements)
	assertEqualTo(ast.unparse(astModule), expected, substituteNames.__name__, source)

@pytest.mark.parametrize('pythonSource, expected', (
	pytest.param('goNorth(eastWest=rowLength)', 'go_north(east_west=row_length)', id='identifiers'),
	pytest.param('goNorth(oeisID)', 'go_north(oeis_id)', id='acronym'),
	pytest.param('compass.goNorth()', 'compass.go_north()', id='attribute'),
	pytest.param("'goNorth, eastWest'", "'go_north, east_west'", id='string'),
	pytest.param('TypeAlias(PurePath)', 'TypeAlias(PurePath)', id='uppercaseFirst'),
	pytest.param('go_north(compass)', 'go_north(compass)', id='snakeCase'),
))
def test_conformCase(pythonSource: str, expected: str) -> None:
	assertEqualTo(conformCase(pythonSource), expected, conformCase.__name__, pythonSource)

@pytest.mark.parametrize('pythonSource, expected', (
	pytest.param('"""Go north.\n\nThe compass has four cardinal directions: north, east, south, and west, and\nfour\nordinal directions.\n\nTurn\nsouth.\n"""'
		, '"""Go north.\n\nThe compass has four cardinal directions: north, east, south, and west,\nand four ordinal directions.\n\nTurn south.\n"""'
		, id='module'),
	pytest.param('def north():\n    """Go north.\n\n    The compass has four cardinal directions: north, east, south, and west, and\n    four ordinal directions.\n    """'
		, 'def north():\n    """Go north.\n\nThe compass has four cardinal directions: north, east, south, and\nwest, and four ordinal directions.\n"""', id='function'),
	pytest.param('def north(east):\n    """Go north.\n\n    Parameters\n    ----------\n    east : int\n        Steps\n        to the east.\n    west : int\n        Steps.\n    """'
		, 'def north(east):\n    """Go north.\n\nParameters\n----------\neast : int\n    Steps to the east.\nwest : int\n    Steps.\n"""', id='parameters'),
	pytest.param('def north():\n    """Go north."""', 'def north():\n    """Go north."""', id='oneLine'),
	pytest.param("compass = 'north\\n\\neast\\nwest'", "compass = 'north\\n\\neast\\nwest'", id='stringNotDocstring'),
))
def test_wrapDocstrings(pythonSource: str, expected: str) -> None:
	"""A line ends at or before column 72, which includes the indentation of the function.

	(AI generated docstring)

	`ruff format` indents the lines of a docstring after this function returns, so the expected lines do not have the indentation.
	"""
	assertEqualTo(wrapDocstrings(pythonSource), expected, wrapDocstrings.__name__, pythonSource)

@markParametrizeIdentifiers
@pytest.mark.parametrize('boxOfCallables, docstring, expected', (
	pytest.param(('sumRow', 'addRows', 'findRow'), 'Use the rows of a triangle.', '''"""Use the rows of a triangle."""
from __future__ import annotations
from operator import add
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

def sum_row() -> int:
    return sum({2: (503,), 3: (509,), 4: (521, 523), 5: (541,)}[4])

def add_rows(row_north: list[int], row_south: list[int]) -> list[int]:
    return list(map(add, row_north, row_south))

def find_row(triangle: Mapping[int, Sequence[int]]) -> int:
    """Find the first row.

    The rows of a triangle can have gaps, so the first row is the
    smallest key.

    Parameters
    ----------
    triangle : Mapping[int, Sequence[int]]
        Rows by number.
    """
    return min(triangle)''', id='sourceImportsMapFolding'),
	pytest.param(('makeTriangleDense',), 'Make a triangle.', '''"""Make a triangle."""
from __future__ import annotations

def make_triangle_dense(row_total: int) -> list[range]:
    triangle_dense = [*map(range, range(row_total))]
    return triangle_dense''', id='makeTriangleDense'),
))
def test_exportCallables(identifiers: Default, boxOfCallables: tuple[str, ...], docstring: str, expected: str) -> None:
	"""The module has the header, and only the functions in `boxOfCallables`, in that order, with the imports that they need.

	(AI generated docstring)

	Only a name that the source module imports from mapFolding changes to its value.
	"""
	source: str = readText(Path(exportCallables(ast.parse(sourceImportsMapFolding), boxOfCallables, docstring, identifiers)))
	assert source.startswith(headerExport), f'{exportCallables.__name__}(...) wrote a module that does not start with {headerExport!r}.'
	assertEqualTo(ast.unparse(ast.parse(source)), expected, exportCallables.__name__, boxOfCallables, docstring)

@markParametrizeTriangleIndex
def test_exportCallablesIdentifiers(identifiers: Default, expected: str) -> None:
	assertEqualTo(exportCallables(ast.parse(sourceImportsMapFolding), ('addRows',), 'Add.', identifiers)
		, identifiers['filesystem']['pathRoot'] / expected, exportCallables.__name__, identifiers['module'])

@markParametrizeIdentifiers
@pytest.mark.parametrize('override, expected', (
	pytest.param({}, 'src/oeis_tools/triangle_index.py', id='overrideAbsent'),
	pytest.param({'名Module': 'compass'}, 'src/oeis_tools/compass.py', id='名Module'),
	pytest.param({'logicalPathInfix': 'north.east'}, 'north/east/triangle_index.py', id='logicalPathInfix'),
	pytest.param({'fileExtension': '.pyi'}, 'src/oeis_tools/triangle_index.pyi', id='fileExtension'),
))
def test_exportCallablesOverride(identifiers: Default, override: DefaultOverride, expected: str) -> None:
	pathFilename: Path = Path(exportCallables(ast.parse(sourceImportsMapFolding), ('addRows',), 'Add.', identifiers, **override))
	assertEqualTo(pathFilename, identifiers['filesystem']['pathRoot'] / expected, exportCallables.__name__, **override)
	assert 'def add_rows(' in readText(pathFilename), f'{exportCallables.__name__}(...) did not write `add_rows` in {pathFilename}.'

@markParametrizeIdentifiers
@pytest.mark.parametrize('pathFilename', (None,), ids=['pathFilenameAbsent'], indirect=True)
def test_exportCallablesPath(identifiers: Default, pathFilename: Path) -> None:
	"""`pathFilename` precedes every other override, and `pathRoot` precedes the root in `defaultExport`.

	(AI generated docstring)

	The calls omit `identifiers`, so they use `defaultExport`, whose root the fixture changes. A defect then writes nothing outside
	the directory of the test.
	"""
	assertEqualTo(exportCallables(ast.parse(sourceImportsMapFolding), ('addRows',), 'Add.', pathRoot=pathFilename.parent)
		, pathFilename.parent / 'src/oeis_tools/triangle_index.py', exportCallables.__name__, pathRoot=pathFilename.parent)
	assertEqualTo(exportCallables(ast.parse(sourceImportsMapFolding), ('addRows',), 'Add.', pathFilename=pathFilename, 名Module='compass')
		, pathFilename, exportCallables.__name__, pathFilename=pathFilename, 名Module='compass')
	assert 'def add_rows(' in readText(pathFilename), f'{exportCallables.__name__}(...) did not write `add_rows` in {pathFilename}.'

@markParametrizeIdentifiers
@pytest.mark.parametrize('pathFilename', (None,), ids=['pathFilenameAbsent'], indirect=True)
def test_makeModulesExportPath(identifiers: Default, pathFilename: Path) -> None:
	"""`pathRoot` applies to both modules.

	(AI generated docstring)

	The call omits `identifiers`, so it uses `defaultExport`, whose root the fixture changes. A defect then writes nothing outside
	the directory of the test.
	"""
	assertEqualTo(makeModulesExport(pathRoot=pathFilename.parent), (pathFilename.parent / 'src/oeis_tools/triangle_index.py'
		, pathFilename.parent / 'tests/test_triangle_index.py'), makeModulesExport.__name__, pathRoot=pathFilename.parent)

@markParametrizeIdentifiers
@pytest.mark.parametrize('identifier, arguments, expected', (
	pytest.param('flatten_triangle', (triangleDense, int, 2, 1), {1: 11, 2: 13, 3: 17, 4: 19, 5: 23, 10: 29}, id='flatten_triangle'),
	pytest.param('locate_index', (5, int, 2, 1), (3, 2), id='locate_index'),
	pytest.param('locate_row', (4, int, 2, 1), range(6, 10), id='locate_row'),
))
def test_makeModulesExport(identifiers: Default, identifier: str, arguments: tuple[Any, ...], expected: object) -> None:
	"""The exported function works without mapFolding.

	(AI generated docstring)
	"""
	pathFilename: Path = Path(makeModulesExport(identifiers)[0])
	assert 'mapFolding' not in readText(pathFilename), f'{makeModulesExport.__name__}(...) wrote `mapFolding` in {pathFilename}.'
	assertEqualTo(run_path(str(pathFilename))[identifier](*arguments), expected, identifier, *arguments)

@markParametrizeTriangleIndex
@pytest.mark.parametrize('expectedImport', (
	pytest.param('from oeis_tools.compass import flatten_triangle, locate_index, locate_row', id='importCompass'),
))
def test_makeModulesExportIdentifiers(identifiers: Default, expected: str, expectedImport: str) -> None:
	"""`triangleIndex` names the exported module, and the exported tests import the functions from that module.

	(AI generated docstring)
	"""
	pathFilename, pathFilenameTests = makeModulesExport(identifiers)
	assertEqualTo(pathFilename, identifiers['filesystem']['pathRoot'] / expected, makeModulesExport.__name__, identifiers['module'])
	boxOf_ast_stmt: list[ast.stmt] = []
	NodeTourist(Be.ImportFrom, Then.appendTo(boxOf_ast_stmt)).visit(ast.parse(readText(Path(pathFilenameTests))))
	assert expectedImport in map(ast.unparse, boxOf_ast_stmt), f'{makeModulesExport.__name__}(...) did not write {expectedImport!r} in {pathFilenameTests}.'

@markParametrizeIdentifiers
@pytest.mark.parametrize('次Module, expected', (
	pytest.param(0, docstringModule.splitlines()[0], id='triangle_index'),
	pytest.param(1, docstringTests, id='test_triangle_index'),
))
def test_makeModulesExportDocstring(identifiers: Default, 次Module: int, expected: str) -> None:
	"""The header and the first line of the docstring begin each module. The export wraps the other lines.

	(AI generated docstring)
	"""
	source: str = readText(Path(makeModulesExport(identifiers)[次Module]))
	assert source.startswith(f'{headerExport}"""{expected}'), f'{makeModulesExport.__name__}(...)[{次Module}] does not start with the header and {expected!r}.'

@markParametrizeIdentifiers
@pytest.mark.parametrize('findThis, expected', (
	pytest.param(Be.Assert, ['assert flatten_triangle(triangle, row_length, row_start, offset) == expected'
		, 'assert locate_index(index, row_length, row_start, offset) == expected', 'assert locate_row(n, row_length, row_start, offset) == expected']
		, id='assertions'),
	pytest.param(Be.ImportFrom, ['from __future__ import annotations', 'from typing import TYPE_CHECKING'
		, 'from oeis_tools.triangle_index import flatten_triangle, locate_index, locate_row'
		, 'from collections.abc import Callable, Mapping, Sequence'], id='imports'),
))
def test_makeModulesExportTests(identifiers: Default, findThis: Callable[[ast.AST], TypeIs[ast.stmt]], expected: list[str]) -> None:
	"""The exported tests assert plainly, and import the functions from the receiving package.

	(AI generated docstring)
	"""
	boxOf_ast_stmt: list[ast.stmt] = []
	NodeTourist(findThis, Then.appendTo(boxOf_ast_stmt)).visit(ast.parse(readText(Path(makeModulesExport(identifiers)[1]))))
	assertEqualTo([*map(ast.unparse, boxOf_ast_stmt)], expected, makeModulesExport.__name__)
