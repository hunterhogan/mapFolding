"""Python source texts, each named by the statements it holds, for the transformations in `mapFolding.kitAST`.

Each text is formatted as `ast.unparse` formats it, so a transformation that changes nothing returns the text unchanged.
Consumers parse a text into a new tree before transforming it, and do not mutate the texts.
"""
from __future__ import annotations

sourceFunctionsChicken: str = """def chicken(egg):
    return chicken.feathers + rooster.chicken + egg

def coop():

    def chicken():
        return 13
    return chicken"""
"""A module-level function and a nested function share the identifier `chicken`, which is also a name and an attribute."""

sourceImportsTopLevel: str = """from __future__ import annotations
from collections import deque
from typing import TYPE_CHECKING
import numpy
if TYPE_CHECKING:
    from pathlib import Path
if sys.version_info >= (3, 14):
    import tomllib

def chicken(egg: Path):
    import math
    return deque((math.pi, egg))"""
"""Top-level imports, an import-only `TYPE_CHECKING` block, a conditional import, and an import inside a function."""

sourceReceiverTriangles: str = '''"""Look up triangles."""
def _normalize_id(oeis_id):
	if not oeis_id.strip().startswith('A'):
		raise ValueError('invalid')
	return oeis_id.strip()
def get_triangle_layout(oeis_id):
	return 2
def get_triangle_terms(oeis_id):
	return {3: 13, 4: 17}
def _resolve(oeis_id, layout):
	"""Return the offset and the terms."""
	if layout is None:
		layout = get_triangle_layout(oeis_id)
	terms = get_triangle_terms(oeis_id)
	if terms and min(terms) != layout:
		raise ValueError('offset')
	return layout, terms
def get_triangle(oeis_id: str, layout: int | None = None):
	return _resolve(oeis_id, layout)
def get_triangle_cells(oeis_id: str, layout: int | None = None):
	return _resolve(oeis_id, layout)
def get_triangle_diagonal(oeis_id: str, diagonal_index: int, layout: int | None = None):
	return get_triangle(oeis_id, layout)
'''
"""The structure of the triangle functions of `oeis_tools`. The registered layout has the offset 2, and the downloaded terms start at 3."""
