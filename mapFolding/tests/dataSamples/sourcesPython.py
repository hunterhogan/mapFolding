"""Python source texts, each named by the statements it holds, for the transformations in `mapFolding.kitAST`.

Each text is formatted as `ast.unparse` formats it, so a transformation that changes nothing returns the text unchanged.
Consumers parse a text into a new tree before transforming it, and do not mutate the texts.
"""
from __future__ import annotations

sourceDocstringModule: str = '''"""Raise chickens."""
from __future__ import annotations
import numpy

def chicken(egg):

    def hen():
        return numpy.sqrt(egg)
    return hen()

def hen(egg):
    return egg'''
"""A module docstring, an import from `__future__`, and a nested function and a module-level function that share the identifier `hen`.

(AI generated docstring)
"""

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

sourceImportsMapFolding: str = '''from __future__ import annotations
from mapFolding.tests.dataSamples.triangles import triangleHalf
from mapFolding.theTypes import 形Triangle
from operator import add
import math

def findRow(triangle: 形Triangle) -> int:
	"""Find the first row.

	(AI generated docstring)

	The rows of a triangle can have gaps, so the first row is the smallest
	key.

	Parameters
	----------
	triangle : 形Triangle
		Rows by number.
	"""
	return min(triangle)

def addRows(rowNorth: list[int], rowSouth: list[int]) -> list[int]:
	return list(map(add, rowNorth, rowSouth, strict=True))

def sumRow() -> int:
	return sum(triangleHalf[4])

def makeTriangleDense(rowTotal: int) -> list[range]:
	triangleDense = [*map(range, range(rowTotal))]
	return triangleDense

def computeArea(radius: int) -> float:
	return math.pi * radius ** 2'''
"""Functions that use a variable and a type alias of mapFolding, and a function, `computeArea`, that alone uses `math`.

(AI generated docstring)

`makeTriangleDense` has a local variable with the identifier of a variable in the module of `triangleHalf`, which this text does not
import.

Tabs indent this text, as in the modules of the package, so it is not in the format of `ast.unparse`.
"""
