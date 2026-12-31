"""The containers, transformations, predicates, and paths that the module generators in `mapFolding.kitAST` compose.

A defect in one of these reaches every synthesized module, so each target is tested here, before it is nine steps removed from a
malformed module. `ast.unparse` formats every expected source.
"""
from __future__ import annotations

from astToolkit import Make
from collections import Counter
from functools import partial
from humpyToolz import compose_left
from mapFolding.kitAST import (
	annexFunctions, astModuleToIngredientsFunction, IfThis, IngredientsFunction, IngredientsModule, LedgerOfImports, makeStateTransition,
	removeDocstringModule, removeFunctionDef, renameFunctionDef, renameName, setDatatypeViaImport, Settings形)
from mapFolding.kitAST.mapFolding.makeModules import makeModulesMapFolding
from mapFolding.kitAST.mapFoldingSymmetric.makeModules import makeModulesFoldsSymmetric
from mapFolding.kitAST.mapFoldingSymmetric.makeModulesAsynchronous import makeModulesFoldsSymmetricAsynchronous
from mapFolding.kitAST.mapFoldingSymmetric.makeModulesPrune import makeModulesFoldsSymmetricPrune
from mapFolding.kitAST.matrixMeanders.makeModules import makeModulesMeanders
from mapFolding.kitAST.matrixMeanders.makeModulesAxis import makeModulesAxis
from mapFolding.kitAST.paths import getLogicalPath, makePathFilenameModule
from mapFolding.kitFilesystem import readText
from mapFolding.tests import assertEqualTo
from mapFolding.tests.dataSamples.sourcesPython import sourceFunctionsChicken, sourceImportsTopLevel
from operator import methodcaller
from pathlib import Path, PurePath
from typing import TYPE_CHECKING
import ast
import pytest

if TYPE_CHECKING:
	from collections.abc import Callable
	from hunterMakesPy import CallableFunction
	from typing import TypeIs

@pytest.mark.parametrize('source, expected', (
	pytest.param(sourceImportsTopLevel, Counter(('from __future__ import annotations', 'from collections import deque'
		, 'from typing import TYPE_CHECKING', 'import numpy', 'import tomllib', 'import math', 'if TYPE_CHECKING:\n    from pathlib import Path'))
		, id='sourceImportsTopLevel'),
	pytest.param('from collections import deque\nfrom collections import Counter\nfrom collections import deque\nimport numpy\nimport numpy\n'
		'if TYPE_CHECKING:\n    import numpy\n    from pathlib import Path', Counter(('from collections import Counter, deque', 'import numpy'
		, 'from typing import TYPE_CHECKING', 'if TYPE_CHECKING:\n    from pathlib import Path')), id='importsRepeated'),
))
def test_LedgerOfImportsMakeList_ast(source: str, expected: Counter[str]) -> None:
	"""The ledger records every import in `source`, at any depth; each recorded import appears in exactly one statement, a type-only
	import that is also a runtime import appears only at runtime, and the `TYPE_CHECKING` block arrives with its own import. The
	docstring states no order between statements, so the statements are compared as a collection.
	"""
	assertEqualTo(Counter(map(ast.unparse, LedgerOfImports(ast.parse(source)).makeList_ast())), expected, LedgerOfImports.makeList_ast.__name__, source)

@pytest.mark.parametrize('source, expectedBody, expectedImports', (
	pytest.param(sourceImportsTopLevel, 'if sys.version_info >= (3, 14):\n    import tomllib\n\ndef chicken(egg: Path):\n    import math\n'
		'    return deque((math.pi, egg))', Counter(('from __future__ import annotations', 'from collections import deque'
		, 'from typing import TYPE_CHECKING', 'import numpy', 'if TYPE_CHECKING:\n    from pathlib import Path')), id='sourceImportsTopLevel'),
	pytest.param('import numpy\nif TYPE_CHECKING:\n    from pathlib import Path\n    Chicken = Path', 'if TYPE_CHECKING:\n'
		'    from pathlib import Path\n    Chicken = Path', Counter(('import numpy',)), id='typeCheckingWithAssignment'),
))
def test_LedgerOfImportsExtractImports(source: str, expectedBody: str, expectedImports: Counter[str]) -> None:
	"""The module keeps every statement except the top-level imports and import-only `TYPE_CHECKING` blocks, which the ledger records."""
	astModule: ast.Module = ast.parse(source)
	ledger = LedgerOfImports()
	ledger.extractImports(astModule)
	assertEqualTo(ast.unparse(astModule), expectedBody, LedgerOfImports.extractImports.__name__, source)
	assertEqualTo(Counter(map(ast.unparse, ledger.makeList_ast())), expectedImports, LedgerOfImports.extractImports.__name__, source)

@pytest.mark.parametrize('dotModule, name, asName, expected', (
	pytest.param('coop', None, None, Counter(('from barn import hen', 'import numpy')), id='module'),
	pytest.param('coop', 'hen', None, Counter(('from barn import hen', 'from coop import chicken as rooster, egg, rooster as hen', 'import numpy'))
		, id='name'),
	pytest.param('coop', 'rooster', None, Counter(('from barn import hen', 'from coop import chicken as rooster, egg, hen, rooster as hen'
		, 'import numpy')), id='nameHasAlias'),
	pytest.param('coop', 'rooster', 'hen', Counter(('from barn import hen', 'from coop import chicken as rooster, egg, hen', 'import numpy'))
		, id='nameAndAlias'),
	pytest.param('coop', None, 'hen', Counter(('from barn import hen', 'from coop import chicken as rooster, egg', 'import numpy')), id='alias'),
	pytest.param('numpy', None, None, Counter(('from barn import hen', 'from coop import chicken as rooster, egg, hen, rooster as hen'))
		, id='moduleImport'),
))
def test_LedgerOfImportsRemoveImportFrom(dotModule: str, name: str | None, asName: str | None, expected: Counter[str]) -> None:
	"""`name` without `asName` keeps an import that has an alias, and `asName` without `name` removes each import that binds `asName`.

	(AI generated docstring)
	"""
	ledger = LedgerOfImports(ast.parse('from barn import hen\nfrom coop import chicken as rooster, egg, hen, rooster as hen\nimport numpy'))
	ledger.removeImportFrom(dotModule, name, asName)
	assertEqualTo(Counter(map(ast.unparse, ledger.makeList_ast())), expected, LedgerOfImports.removeImportFrom.__name__, dotModule, name, asName)

@pytest.mark.parametrize('identifier, expectedFunctionDef, expectedImports', (
	pytest.param('chicken', 'def chicken(egg: Path):\n    import math\n    return deque((math.pi, egg))', Counter((
		'from __future__ import annotations', 'from collections import deque', 'from typing import TYPE_CHECKING', 'import numpy'
		, 'import tomllib', 'import math', 'if TYPE_CHECKING:\n    from pathlib import Path')), id='chicken'),
))
def test_astModuleToIngredientsFunction(identifier: str, expectedFunctionDef: str, expectedImports: Counter[str]) -> None:
	"""The function arrives with every import of `sourceImportsTopLevel`, wherever the module declares it."""
	ingredientsFunction: IngredientsFunction = astModuleToIngredientsFunction(ast.parse(sourceImportsTopLevel), identifier)
	assertEqualTo(ast.unparse(ingredientsFunction.astFunctionDef), expectedFunctionDef, astModuleToIngredientsFunction.__name__, identifier)
	assertEqualTo(Counter(map(ast.unparse, ingredientsFunction.imports.makeList_ast())), expectedImports
		, astModuleToIngredientsFunction.__name__, identifier)

@pytest.mark.parametrize('launcher, expected', (
	pytest.param('print(13)', "if __name__ == '__main__':\n    print(13)", id='launcherBare'),
	pytest.param("if __name__ == '__main__':\n    print(13)", "if __name__ == '__main__':\n    print(13)", id='launcherGuarded'),
	pytest.param("if __name__ == '__main__':\n    if egg:\n        print(13)", "if __name__ == '__main__':\n    if egg:\n        print(13)"
		, id='launcherGuardedConditional'),
))
def test_IngredientsModuleBody(launcher: str, expected: str) -> None:
	"""The body holds the imports, the prologue, the functions, the epilogue, and the launcher inside one `__main__` guard, in order."""
	ingredientsFunction = IngredientsFunction(Make.FunctionDef('hen', body=[Make.Return(Make.Name('chicken'))]))
	ingredientsFunction.imports.addImport_asStr('numpy')
	ingredientsModule = IngredientsModule(ingredientsFunction)
	ingredientsModule.appendPrologue(ast.parse('chicken = 13'))
	ingredientsModule.appendEpilogue(ast.parse('rooster = hen()'))
	ingredientsModule.appendLauncher(ast.parse(launcher))
	assertEqualTo(ast.unparse(ast.fix_missing_locations(Make.Module(ingredientsModule.body))), f'import numpy\nchicken = 13\n\ndef hen():\n    return chicken\nrooster = hen()\n{expected}'
		, 'IngredientsModule.body', launcher)

@pytest.mark.parametrize('source', (
	pytest.param('chicken = 13  # type: ignore[assignment]', marks=pytest.mark.xfail(strict=True
		, reason='`IngredientsModule.type_ignores` extends `_supplemental_type_ignores` in place, so each read adds the directives again.')
		, id='typeIgnoreAssignment'),
))
def test_IngredientsModuleTypeIgnores(source: str) -> None:
	"""Reading `type_ignores` again returns the same directives."""
	ingredientsModule = IngredientsModule()
	ingredientsModule.appendPrologue(ast.parse(source, type_comments=True))
	assertEqualTo(len(ingredientsModule.type_ignores), len(ingredientsModule.type_ignores), 'IngredientsModule.type_ignores', source)

@pytest.mark.parametrize('source, sourceAnnex, expected', (
	pytest.param('def hatch(): return 13\ndef brood(): return hatch()', 'def hatch(): return 17'
		, 'def brood():\n    return hatch()\n\ndef hatch():\n    return 17', id='replace')
	, pytest.param('def hatch(): return 13', 'def molt(): return 17', 'def hatch():\n    return 13\n\ndef molt():\n    return 17', id='add')
	, pytest.param('def hatch(): return 13', 'from chicken import hatch\ndef molt(): return hatch()'
		, 'def hatch():\n    return 13\n\ndef molt():\n    return hatch()', id='importOfFunction')
	, pytest.param('def hatch(): return 13', 'from chicken import egg, hatch\ndef molt(): return hatch(egg)'
		, 'from chicken import egg\n\ndef hatch():\n    return 13\n\ndef molt():\n    return hatch(egg)', id='importOfVariable')
	, pytest.param('egg = 13\ndef hatch(): return egg', 'from chicken import hatch as hatchSlowly\ndef hatch(): return hatchSlowly()'
		, 'from chicken import hatch as hatchSlowly\negg = 13\n\ndef hatch():\n    return hatchSlowly()', id='importRenamed')
	, pytest.param('type 形Egg = int\ntype 形Hen = str\ndef hatch(egg: 形Egg): return egg', 'type 形Egg = float\ndef molt(egg: 形Egg): return egg'
		, 'type 形Hen = str\n\ndef hatch(egg: 形Egg):\n    return egg\ntype 形Egg = float\n\ndef molt(egg: 形Egg):\n    return egg', id='replaceTypeAlias')
	, pytest.param('type 形Egg = int\ndef hatch(egg: 形Egg): return egg', 'from chicken import 形Egg\ndef molt(egg: 形Egg): return egg'
		, 'type 形Egg = int\n\ndef hatch(egg: 形Egg):\n    return egg\n\ndef molt(egg: 形Egg):\n    return egg', id='importOfTypeAlias')
	, pytest.param('from chicken import egg, hen\ndef hatch(): return egg(hen)', 'from duck import egg\ndef molt(): return egg()'
		, 'from chicken import hen\nfrom duck import egg\n\ndef hatch():\n    return egg(hen)\n\ndef molt():\n    return egg()', id='replaceImport')
	, pytest.param('from chicken import egg\ndef hatch(): return egg()', 'from duck import egg as eggOfDuck\ndef molt(): return eggOfDuck()'
		, 'from chicken import egg\nfrom duck import egg as eggOfDuck\n\ndef hatch():\n    return egg()\n\ndef molt():\n    return eggOfDuck()'
		, id='importOfBoth')
))
def test_annexFunctions(source: str, sourceAnnex: str, expected: str) -> None:
	"""The annex defines `hatch`, `molt`, or `形Egg`, and it can import the functions and type aliases that `source` defines."""
	assertEqualTo(ast.unparse(ast.fix_missing_locations(ast.Module(annexFunctions(ast.parse(source), ast.parse(sourceAnnex)).body, [])))
		, expected, annexFunctions.__name__, source, sourceAnnex)

@pytest.mark.parametrize('名Callable, 名DataclassInstance, expected', (pytest.param('hatch', 'egg', 'egg = hatch(egg)', id='hatch-egg'),))
def test_makeStateTransition(名Callable: str, 名DataclassInstance: str, expected: str) -> None:
	assertEqualTo(ast.unparse(ast.fix_missing_locations(makeStateTransition(名Callable, 名DataclassInstance))), expected
		, makeStateTransition.__name__, 名Callable, 名DataclassInstance)

@pytest.mark.parametrize('source, expected', (
	pytest.param('"""Raise chickens."""\nchicken = 13', 'chicken = 13', id='docstring'),
	pytest.param("chicken = 13\n'hen'", "chicken = 13\n'hen'", id='stringNotFirst'),
	pytest.param('13\nchicken = 13', '13\nchicken = 13', id='integerFirst'),
	pytest.param('def hen():\n    """Lay an egg."""', 'def hen():\n    """Lay an egg."""', id='docstringFunction'),
))
def test_removeDocstringModule(source: str, expected: str) -> None:
	astModule: ast.Module = ast.parse(source)
	removeDocstringModule(astModule)
	assertEqualTo(ast.unparse(astModule), expected, removeDocstringModule.__name__, source)

@pytest.mark.parametrize('identifier, expected', (
	pytest.param('chicken', 'def coop():\n    return chicken', id='chicken'),
	pytest.param('rooster', sourceFunctionsChicken, id='rooster'),
))
def test_removeFunctionDef(identifier: str, expected: str) -> None:
	astModule: ast.Module = ast.parse(sourceFunctionsChicken)
	removeFunctionDef(identifier, astModule)
	assertEqualTo(ast.unparse(astModule), expected, removeFunctionDef.__name__, identifier)

@pytest.mark.parametrize('identifier, identifierNew, expected', (
	pytest.param('chicken', 'hen', 'def hen(egg):\n    return chicken.feathers + rooster.chicken + egg\n\ndef coop():\n\n    def hen():\n'
		'        return 13\n    return chicken', id='chicken-hen'),
))
def test_renameFunctionDef(identifier: str, identifierNew: str, expected: str) -> None:
	astModule: ast.Module = ast.parse(sourceFunctionsChicken)
	renameFunctionDef(identifier, identifierNew, astModule)
	assertEqualTo(ast.unparse(astModule), expected, renameFunctionDef.__name__, identifier, identifierNew)

@pytest.mark.parametrize('identifier, identifierNew, expected', (
	pytest.param('chicken', 'hen', 'def chicken(egg):\n    return hen.feathers + rooster.chicken + egg\n\ndef coop():\n\n    def chicken():\n'
		'        return 13\n    return hen', id='chicken-hen'),
))
def test_renameName(identifier: str, identifierNew: str, expected: str) -> None:
	astModule: ast.Module = ast.parse(sourceFunctionsChicken)
	renameName(identifier, identifierNew, astModule)
	assertEqualTo(ast.unparse(astModule), expected, renameName.__name__, identifier, identifierNew)

@pytest.mark.parametrize('source, boxOfSettings形, expected', (
	pytest.param('from coop import egg, 形Chicken', [Settings形('形Chicken', 'numpy', 'uint8', '形Chicken')]
		, Counter(('from coop import egg', 'from numpy import uint8 as 形Chicken')), id='typeAlias'),
	pytest.param('from numpy import uint8 as 形Chicken', [Settings形('形Chicken', 'numpy', 'uint16', '形Chicken')]
		, Counter(('from numpy import uint16 as 形Chicken',)), id='typeAliasAgain'),
	pytest.param('from coop import 形Chicken, 形Hen', [Settings形('形Chicken', 'numpy', 'uint8', '形Chicken'), Settings形('形Hen', 'numba', 'uint16', '形Hen')]
		, Counter(('from numba import uint16 as 形Hen', 'from numpy import uint8 as 形Chicken')), id='typeAliases'),
))
def test_setDatatypeViaImport(source: str, boxOfSettings形: list[Settings形], expected: Counter[str]) -> None:
	"""The function and the module lose each import that binds the abstract name, and the function gains the import of the datatype.

	(AI generated docstring)
	"""
	ingredientsFunction, ingredientsModule = setDatatypeViaImport(IngredientsFunction(Make.FunctionDef('hen'), LedgerOfImports(ast.parse(source)))
		, IngredientsModule(imports=LedgerOfImports(ast.parse('from barn import 形Chicken\nimport numpy'))), boxOfSettings形)
	assertEqualTo(Counter(map(ast.unparse, ingredientsFunction.imports.makeList_ast())), expected, setDatatypeViaImport.__name__, source, boxOfSettings形)
	assertEqualTo([*map(ast.unparse, ingredientsModule.imports.makeList_ast())], ['import numpy'], setDatatypeViaImport.__name__, source, boxOfSettings形)

@pytest.mark.parametrize('identifierPackage, logicalPathInfix, identifierModule, expected', (
	pytest.param('mapFolding', 'kitAST.numba', ('makeJob',), 'mapFolding.kitAST.numba.makeJob', id='packageInfixModule'),
	pytest.param(None, None, ('chicken',), 'chicken', id='moduleOnly'),
	pytest.param('mapFolding', '', ('synthesized', 'theorem2'), 'mapFolding.synthesized.theorem2', id='infixEmpty'),
))
def test_getLogicalPath(identifierPackage: str | None, logicalPathInfix: str | None, identifierModule: tuple[str, ...], expected: str) -> None:
	assertEqualTo(getLogicalPath(identifierPackage, logicalPathInfix, *identifierModule), expected, getLogicalPath.__name__
		, identifierPackage, logicalPathInfix, *identifierModule)

@pytest.mark.parametrize('pathRoot, logicalPathInfix, identifierModule, fileExtension, expected', (
	pytest.param(None, None, 'chicken', '.py', PurePath('chicken.py'), id='moduleOnly'),
	pytest.param(PurePath('coop'), 'synthesized.matrixMeanders', 'prune', '.py', PurePath('coop/synthesized/matrixMeanders/prune.py'), id='rootInfix'),
	pytest.param(PurePath('coop'), None, 'jobNumba', '.pyi', PurePath('coop/jobNumba.pyi'), id='rootStub'),
))
def test_getPathFilename(pathRoot: PurePath | None, logicalPathInfix: str | None, identifierModule: str, fileExtension: str, expected: PurePath) -> None:
	assertEqualTo(makePathFilenameModule(pathRoot, logicalPathInfix, identifierModule, fileExtension), expected, makePathFilenameModule.__name__
		, pathRoot, logicalPathInfix, identifierModule, fileExtension)

@pytest.mark.parametrize('node, expected', (
	pytest.param('chicken', True, id='inside'),
	pytest.param('chick', True, id='equal'),
	pytest.param('egg', False, id='absent'),
	pytest.param(['chick'], False, id='listOfStr'),
	pytest.param(13, False, id='integer'),
))
def test_IfThisIsStrContaining(node: object, expected: bool) -> None:
	assert IfThis.isStrContaining('chick')(node) is expected, f'{IfThis.isStrContaining.__name__}(chick)({node!r}) is not {expected}.'

@pytest.mark.parametrize('predicate, source, expected', (
	pytest.param(IfThis.is0LessThanAttributeNamespaceIdentifier, '0 < state.leaf', True, id='is0LessThan-zeroLessThanLeaf'),
	pytest.param(IfThis.is0LessThanAttributeNamespaceIdentifier, 'state.leaf > 0', False, id='is0LessThan-leafGreaterThanZero'),
	pytest.param(IfThis.is0LessThanAttributeNamespaceIdentifier, '0 < state.pile', False, id='is0LessThan-zeroLessThanPile'),
	pytest.param(IfThis.is0LessThanAttributeNamespaceIdentifier, '0 <= state.leaf', False, id='is0LessThan-zeroLessThanOrEqualLeaf'),
	pytest.param(IfThis.isAttributeNamespaceIdentifierGreaterThan0, 'state.leaf > 0', True, id='isGreaterThan0-leafGreaterThanZero'),
	pytest.param(IfThis.isAttributeNamespaceIdentifierGreaterThan0, '0 < state.leaf', False, id='isGreaterThan0-zeroLessThanLeaf'),
	pytest.param(IfThis.isAttributeNamespaceIdentifierGreaterThan0, 'state.leaf > 1', False, id='isGreaterThan0-leafGreaterThanOne'),
	pytest.param(IfThis.isAttributeNamespaceIdentifierGreaterThan0, 'leaf.state > 0', False, id='isGreaterThan0-namespaceSwapped'),
	pytest.param(IfThis.isAttributeNamespaceIdentifierLessThanOrEqual0, 'state.leaf <= 0', True, id='isLessThanOrEqual0-leafLessThanOrEqualZero'),
	pytest.param(IfThis.isAttributeNamespaceIdentifierLessThanOrEqual0, 'state.leaf < 0', False, id='isLessThanOrEqual0-leafLessThanZero'),
	pytest.param(IfThis.isAttributeNamespaceIdentifierLessThanOrEqual0, '0 >= state.leaf', False, id='isLessThanOrEqual0-zeroGreaterThanOrEqualLeaf'),
))
def test_IfThisCompare(predicate: CallableFunction[[str, str], Callable[[ast.AST], TypeIs[ast.Compare]]], source: str, expected: bool) -> None:
	"""`isAttributeNamespaceIdentifierLessThanOrEqual0` documents its left operand and first operator, and no comparator."""
	assert predicate('state', 'leaf')(ast.parse(source, mode='eval').body) is expected, f'{predicate.__name__}(state, leaf)({source!r}) is not {expected}.'

@pytest.mark.parametrize('source', (
	pytest.param('if 0 < state.leaf:\n    pass', id='ifZeroLessThanLeaf'),
	pytest.param('if state.leaf > 0:\n    pass', id='ifLeafGreaterThanZero'),
	pytest.param('while 0 < state.leaf:\n    pass', id='whileZeroLessThanLeaf'),
	pytest.param('while state.leaf > 0:\n    pass', id='whileLeafGreaterThanZero'),
))
@pytest.mark.parametrize('predicate, sourceMatching', (
	pytest.param(IfThis.isIf0LessThanAttributeNamespaceIdentifier, 'if 0 < state.leaf:\n    pass', id='isIf0LessThan'),
	pytest.param(IfThis.isIfAttributeNamespaceIdentifierGreaterThan0, 'if state.leaf > 0:\n    pass', id='isIfGreaterThan0'),
	pytest.param(IfThis.isWhile0LessThanAttributeNamespaceIdentifier, 'while 0 < state.leaf:\n    pass', id='isWhile0LessThan'),
	pytest.param(IfThis.isWhileAttributeNamespaceIdentifierGreaterThan0, 'while state.leaf > 0:\n    pass', id='isWhileGreaterThan0'),
))
def test_IfThisStatement(predicate: CallableFunction[[str, str], Callable[[ast.AST], bool]], sourceMatching: str, source: str) -> None:
	"""Each predicate matches the statement of its own kind and comparison, and none of the others."""
	assert predicate('state', 'leaf')(ast.parse(source).body[0]) is (source == sourceMatching), f'{predicate.__name__}(state, leaf)({source!r})'

@pytest.mark.parametrize('makeModules, expected', (
	pytest.param(makeModulesMapFolding, ('synthesized/countParallelNumba.py', 'synthesized/daoOfMapFoldingNumba.py', 'synthesized/initializeState.py'
		, 'synthesized/inlineNumba.py', 'synthesized/pNxN.py', 'synthesized/pNxNNumba.py', 'synthesized/theorem2.py'
		, 'synthesized/theorem2Numba.py'), id='makeModulesMapFolding'),
	pytest.param(makeModulesFoldsSymmetric, ('synthesized/mapFoldingSymmetric/algorithm.py', 'synthesized/mapFoldingSymmetric/algorithmNumba.py'
		, 'synthesized/mapFoldingSymmetric/initializeState.py', 'synthesized/mapFoldingSymmetric/theorem2.py'
		, 'synthesized/mapFoldingSymmetric/theorem2Numba.py'), id='makeModulesFoldsSymmetric'),
	pytest.param(makeModulesFoldsSymmetricPrune, ('synthesized/mapFoldingSymmetric/prune.py', 'synthesized/mapFoldingSymmetric/pruneTheorem2.py'
		, 'synthesized/mapFoldingSymmetric/pruneTheorem2Numba.py'), id='makeModulesFoldsSymmetricPrune'),
	pytest.param(makeModulesFoldsSymmetricAsynchronous, ('synthesized/mapFoldingSymmetric/asynchronous.py',), id='makeModulesFoldsSymmetricAsynchronous'),
	pytest.param(makeModulesMeanders, ('synthesized/matrixMeanders/matrixMeandersShare.py', 'synthesized/matrixMeanders/prune.py'
		, 'synthesized/matrixMeanders/pruneNumPy.py', 'synthesized/matrixMeanders/prunePandas.py'), id='makeModulesMeanders'),
	pytest.param(makeModulesAxis, ('synthesized/matrixMeanders/matrixAxisPile.py', 'synthesized/matrixMeanders/matrixAxisPileDeadEnd.py'
		, 'synthesized/matrixMeanders/matrixAxisPileDeadEndOrbit.py', 'synthesized/matrixMeanders/matrixAxisPileNumPy.py'
		, 'synthesized/matrixMeanders/matrixAxisPileOrbit.py', 'synthesized/matrixMeanders/matrixAxisStrip.py'
		, 'synthesized/matrixMeanders/matrixAxisStripGap.py', 'synthesized/matrixMeanders/matrixAxisStripGapOrbit.py'
		, 'synthesized/matrixMeanders/matrixAxisStripOrbit.py', 'synthesized/matrixMeanders/matrixAxisStripOrbitNumba.py'), id='makeModulesAxis'),
))
def test_makeModules(pathRoot: Path, pathPackage: Path, makeModules: CallableFunction[[], PurePath | None], expected: tuple[str, ...]) -> None:
	"""The synthesizers write exactly the modules that the package ships, with the same code.

	(AI generated docstring)

	The comparison omits docstrings, because their line width depends on the version of `hunterMakesPy`.

	`makeModulesOEIS` is absent: the term order of its formulas depends on the version of `sympy`, and the order of its samples
	depends on the hash seed.
	"""
	makeModules()
	boxOfPathFilenames: tuple[Path, ...] = tuple(pathRoot.rglob('*.py'))
	readCode: Callable[[Path], str] = compose_left(readText, partial(ast.parse, optimize=2), ast.unparse)
	assertEqualTo(dict(zip(map(Path.as_posix, map(methodcaller('relative_to', pathRoot), boxOfPathFilenames)), map(readCode, boxOfPathFilenames), strict=True))
		, dict(zip(expected, map(readCode, map(pathPackage.joinpath, expected)), strict=True)), makeModules.__name__)
