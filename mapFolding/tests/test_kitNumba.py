"""The compiler calls, decorators, and modules of `mapFolding.kitAST.numba.kitNumba`.

(AI generated docstring)

`ast.unparse` formats every expected source.
"""
from __future__ import annotations

from astToolkit import Make
from mapFolding.kitAST import astModuleToIngredientsFunction
from mapFolding.kitAST.numba.kitNumba import decorateCallableWithNumba, make_jit_module, makeNumbaCall, makeNumbaModule
from mapFolding.kitFilesystem import readText
from mapFolding.tests import assertEqualTo
from mapFolding.tests.dataSamples.sourcesPython import sourceDocstringModule
from pathlib import Path
from typing import TYPE_CHECKING
import ast
import pytest

if TYPE_CHECKING:
	from mapFolding.kitAST import IngredientsFunction
	from mapFolding.kitAST.numba.kitNumba import ParametersNumba

@pytest.mark.parametrize('parametersNumba, expected', (
	pytest.param({}, 'jit()', id='parametersAbsent'),
	pytest.param({'cache': True, 'error_model': 'numpy'}, "jit(cache=True, error_model='numpy')", id='literals'),
	pytest.param({'cache': True, 'signature_or_function': 'int64(int64)'}, "jit('int64(int64)', cache=True)", id='signature'),
	pytest.param({'signature_or_function': ['int8(int8)', 'int64(int64)']}, "jit(['int8(int8)', 'int64(int64)'])", id='signatures'),
	pytest.param({'locals': {'egg': Make.Name('uint8')}}, "jit(locals={'egg': uint8})", id='locals'),
	pytest.param({'parallel': Make.Name('chicken')}, 'jit(parallel=chicken)', id='expression'),
))
def test_makeNumbaCall(parametersNumba: ParametersNumba, expected: str) -> None:
	"""The call does not change `parametersNumba`.

	(AI generated docstring)
	"""
	parametersNumbaOriginal: ParametersNumba = parametersNumba.copy()
	assertEqualTo(ast.unparse(makeNumbaCall('jit', parametersNumba)), expected, makeNumbaCall.__name__, 'jit', parametersNumba)
	assertEqualTo(parametersNumba, parametersNumbaOriginal, makeNumbaCall.__name__, 'jit', parametersNumbaOriginal)

@pytest.mark.parametrize('source, expected', (
	pytest.param('def chicken():\n    return 13', '@njit(cache=True)\ndef chicken():\n    return 13', id='decoratorAbsent'),
	pytest.param('@hen\n@rooster(13)\ndef chicken():\n    return 13', '@njit(cache=True)\n@hen\n@rooster(13)\ndef chicken():\n    return 13'
		, id='decoratorsOther'),
	pytest.param('@hen\n@njit\ndef chicken():\n    return 13', '@njit(cache=True)\n@hen\ndef chicken():\n    return 13', id='compilerName'),
	pytest.param('@njit(cache=False)\n@hen\ndef chicken():\n    return 13', '@njit(cache=True)\n@hen\ndef chicken():\n    return 13'
		, id='compilerCall'),
))
def test_decorateCallableWithNumba(source: str, expected: str) -> None:
	"""The compiler decorator is first, replaces a decorator of the same compiler, and arrives with its import.

	(AI generated docstring)
	"""
	ingredientsFunction: IngredientsFunction = decorateCallableWithNumba(astModuleToIngredientsFunction(ast.parse(source), 'chicken'), parametersNumba={'cache': True}, logicalPathNumba='coop', 名CallableDecorator='njit')
	assertEqualTo(ast.unparse(ingredientsFunction.astFunctionDef), expected, decorateCallableWithNumba.__name__, source)
	assertEqualTo([*map(ast.unparse, ingredientsFunction.imports.makeList_ast())], ['from coop import njit'], decorateCallableWithNumba.__name__, source)

@pytest.mark.parametrize('pathFilename', (None,), ids=['pathFilenameAbsent'], indirect=True)
@pytest.mark.parametrize('boxOfCallable, expected', (
	pytest.param(('chicken', 'hen'), """from __future__ import annotations
from numba import jit
import numpy

@jit(cache=True)
def chicken(egg):

    def hen():
        return numpy.sqrt(egg)
    return hen()

@jit(cache=True)
def hen(egg):
    return egg""", id='chicken_and_hen'),
	pytest.param(('hen',), """from __future__ import annotations
from numba import jit
import numpy

def chicken(egg):

    @jit(cache=True)
    def hen():
        return numpy.sqrt(egg)
    return hen()

@jit(cache=True)
def hen(egg):
    return egg""", id='hen'),
))
def test_makeNumbaModule(pathFilename: Path, boxOfCallable: tuple[str, ...], expected: str) -> None:
	"""A function inside a selected function does not receive a decorator, even if `boxOfCallable` has its identifier.

	(AI generated docstring)
	"""
	assertEqualTo(ast.unparse(ast.parse(readText(Path(makeNumbaModule(ast.parse(sourceDocstringModule), boxOfCallable, pathFilename=pathFilename
		, parametersNumba={'cache': True}))))), expected, makeNumbaModule.__name__, boxOfCallable)

@pytest.mark.parametrize('pathFilename', (None,), ids=['pathFilenameAbsent'], indirect=True)
@pytest.mark.parametrize('parametersNumba, expected', (
	pytest.param({'cache': True, 'signature_or_function': 'int64(int64)'}, """from __future__ import annotations
from numba import jit_module
import numpy

def chicken(egg):

    def hen():
        return numpy.sqrt(egg)
    return hen()

def hen(egg):
    return egg
jit_module(cache=True)""", id='signature'),
))
def test_make_jit_module(pathFilename: Path, parametersNumba: ParametersNumba, expected: str) -> None:
	"""The compiler call is the last statement, and it does not have the signature.

	(AI generated docstring)
	"""
	assertEqualTo(ast.unparse(ast.parse(readText(Path(make_jit_module(ast.parse(sourceDocstringModule), pathFilename=pathFilename
		, parametersNumba=parametersNumba))))), expected, make_jit_module.__name__, parametersNumba)
