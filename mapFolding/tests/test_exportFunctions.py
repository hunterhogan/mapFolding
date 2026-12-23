"""The transformations that export modules to `oeis_tools`, applied to small modules in the style of the receiving package."""
from __future__ import annotations

from astToolkit import Be, Make, NodeChanger, NodeTourist, Then
from inspect import cleandoc
from mapFolding.kitAST.oeis._exportData import aDocument, defaultExport, Docstring
from mapFolding.kitAST.oeis._exportFunctions import addParameterTerms, conformModule, conformTests, make1docstring, spliceSource
from mapFolding.tests import assertEqualTo
import ast
import pytest

moduleComments: str = '''\
# License of the module

import os  # why


# Above alfa.
def alfa(n):
    # Inside alfa.
    message = ("first "
               "second")
    return n, message

# Above zulu.
@decorator
def zulu(n):
    """Return n."""

    # Above the result.
    return n
'''
"""Each comment, blank line, and split string is one that `ast.unparse` discards."""

docstringWrapped: str = """\
Add terms.

One two three four.

Five.

Parameters
----------
terms : dict[int, int]
    Alfa bravo
    charlie delta.

Raises
------
ValueError
    If.
"""

moduleTriangles: str = '''\
def _resolve(oeis_id, layout):
    """Return both."""
    if layout is None:
        layout = LAYOUTS[oeis_id]
    terms = get_triangle_terms(oeis_id)
    if terms and min(terms) != layout.offset:
        raise ValueError(oeis_id)
    return layout, terms

def get_triangle(oeis_id, layout=None):
    """Read rows.

    Parameters
    ----------
    layout : TriangleLayout or None
        Layout.

    Returns
    -------
    triangle : dict
        Rows.
    """
    return _resolve(oeis_id, layout)

def get_triangle_terms(oeis_id):
    return {1: 11}

def _normalize_id(oeis_id):
    return oeis_id.upper()
'''

def test_spliceSourceUnchanged() -> None:
	assertEqualTo(spliceSource(ast.parse(moduleComments), moduleComments).rstrip(), moduleComments.rstrip(), spliceSource.__name__)

def test_spliceSource() -> None:
	"""Only the header of a changed function is unparsed, and a statement that moves to a deeper block keeps its comment."""
	astModule: ast.Module = ast.parse(moduleComments)
	NodeChanger(Be.FunctionDef, NodeChanger(Be.arg, Then.insertThisBelow([Make.arg('k')])).visit).visit(astModule)
	boxOfReturn: list[ast.stmt] = []
	NodeTourist(Be.Return.valueIs(Be.Name), Then.appendTo(boxOfReturn)).visit(astModule)
	NodeChanger(Be.Return.valueIs(Be.Name), Then.replaceWith(Make.If(Make.Name('n'), boxOfReturn))).visit(astModule)
	contents: str = spliceSource(astModule, moduleComments)
	assertEqualTo(contents.count('def alfa(n, k):') + contents.count('def zulu(n, k):'), 2, spliceSource.__name__)
	assertEqualTo('    message = ("first "\n               "second")\n' in contents, True, spliceSource.__name__)
	assertEqualTo('        # Above the result.\n        return n' in contents, True, spliceSource.__name__)

def test_make1docstring() -> None:
	"""Wrap each paragraph and entry, and omit a section without entries."""
	docstring = Docstring(aDocument('Add terms.'), aDocument('One two three four.\nFive.')
		, {'terms': aDocument('Alfa bravo charlie delta.', 'dict[int, int]')}, Raises={'ValueError': aDocument('If.')})
	assertEqualTo(make1docstring(docstring, 20), docstringWrapped, make1docstring.__name__, 20)
	assertEqualTo(make1docstring(Docstring(aDocument('Add.')), 20), 'Add.', make1docstring.__name__, 20)

def test_addParameterTerms() -> None:
	"""The offset is compared only for downloaded terms, and the ID is checked in both cases."""
	astModule: ast.Module = ast.parse(moduleTriangles)
	addParameterTerms(astModule, defaultExport)
	namespace: dict[str, object] = {}
	#=SIN= `exec`: only running the transformed module shows when it compares the offset.
	# ruff: ignore[exec]
	exec(compile('from __future__ import annotations\nfrom types import SimpleNamespace\nLAYOUTS = {"A1": SimpleNamespace(offset=2)}\n'
		+ ast.unparse(ast.fix_missing_locations(astModule)), 'moduleTriangles', 'exec'), namespace)
	getTriangle = namespace['get_triangle']
	assert callable(getTriangle)
	assertEqualTo(getTriangle('a1', terms={5: 19})[1], {5: 19}, addParameterTerms.__name__)
	with pytest.raises(ValueError, match='A1'):
		getTriangle('a1')
	assertEqualTo(cleandoc(str(getTriangle.__doc__)).splitlines()[4:10], ['layout : TriangleLayout or None', '    Layout.', 'terms : Mapping[int, int] or None'
		, '    Terms keyed by b-file index. By default, the downloaded ones.', '', 'Returns'], addParameterTerms.__name__)

@pytest.mark.parametrize('source, expected', (
	pytest.param('def f(rowLength: int) -> OEISid:\n\treturn DOTitems(rowLength)', 'def f(row_length: int) -> str:\n    return row_length.items()', id='DOTitems')
	, pytest.param("makePathFilename(path / 'seq', oeisID, suffix='.seq')", "path / 'seq' / (oeis_id + '.seq')", id='makePathFilename')
	, pytest.param('readText(pathFilename)', "path_filename.read_text(encoding='utf-8')", id='readText')
	, pytest.param("readText(pathFilename, default='')", "_read_text(path_filename, default='')", id='readTextDefault')
	, pytest.param('map(f, a, b, strict=True)', 'map(f, a, b)', id='mapStrict')
	, pytest.param('from re import findall, sub\nif TYPE_CHECKING:\n\tfrom pathlib import Path\nsub', 'from re import sub\nsub', id='importsUnused')
	, pytest.param('import re as regex\nregex.sub', 'import re\nre.sub', id='alias')
))
def test_conformModule(source: str, expected: str) -> None:
	astModule: ast.Module = ast.parse(source)
	conformModule(astModule, defaultExport)
	assertEqualTo(ast.unparse(ast.fix_missing_locations(astModule)), expected, conformModule.__name__, source)

def test_conformTests() -> None:
	"""A test that shares known values supplies them as `terms`, and only its own fixture stops being indirect."""
	astModule: ast.Module = ast.parse('''\
@pytest.mark.parametrize('valuesKnown', (sequenceHalf,), indirect=True)
@pytest.mark.parametrize('pathTerms', (None,), indirect=True)
def test_getTriangle(valuesKnown, pathTerms, oeisID):
	"""Fill rows.

	(AI generated docstring)
	"""
	assertEqualTo(getTriangle(formatOEISid(oeisID)), 11, 'getTriangle')
''')
	conformTests(astModule, defaultExport)
	assertEqualTo(ast.unparse(ast.fix_missing_locations(astModule)), """\
@pytest.mark.parametrize('terms', ({2: 601, 3: 607, 4: 613, 5: 617, 6: 619},))
@pytest.mark.parametrize('path_terms', (None,), indirect=True)
def test_get_triangle_supplied(terms, path_terms, oeis_id):
    \"\"\"Fill rows.\"\"\"
    assert get_triangle(oeis_id, terms=terms) == 11""", conformTests.__name__)
