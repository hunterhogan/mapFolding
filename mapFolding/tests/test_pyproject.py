"""The dependencies that `pyproject.toml` declares, compared with the imports of the package.

`importModules.py` writes the source line of each import that failed, which pytest shows as "Captured stderr call".

An installation of the wheel in a new environment, without extras and with each extra in this module, had the same modules that
do not import, and the same import names that they lack, as `commandImport`.
"""
from __future__ import annotations

from mapFolding.tests import assertEqualTo
from typing import TYPE_CHECKING
import json
import pytest
#=SIN= `subprocess`: only a new interpreter has not already imported the optional dependencies.
# ruff: ignore[suspicious-subprocess-import]
import subprocess

if TYPE_CHECKING:
	from collections.abc import Mapping

@pytest.mark.parametrize('extra, expected', (
	pytest.param('', {
		'mapFolding.algorithms.matrixMeandersPandas': 'pandas',
		'mapFolding.algorithms.matrixMeandersPolars': 'polars',
		'mapFolding.kitAST.linux': 'lief',
		'mapFolding.kitAST.oeis._exportFunctions': 'pydantic',
		'mapFolding.kitGit': 'dulwich',
		'mapFolding.synthesized.matrixMeanders.prunePandas': 'pandas',
		'mapFolding.tests': 'pytest',
	}, id='extraNone'),
))
def test_dependencies(commandImport: list[str], extra: str, expected: Mapping[str, str]) -> None:
	"""After `pip install mapFolding`, only the modules in `expected` do not import, and each lacks the import name beside it."""
	assertEqualTo(json.loads(subprocess.run(commandImport, check=True, stdout=subprocess.PIPE).stdout), expected
		, 'import_module', extra=extra)

@pytest.mark.parametrize('extra, boxOfModule', (
	pytest.param('export', {'mapFolding.kitAST.oeis._exportFunctions'}, id='export'),
	pytest.param('oeisdata', {'mapFolding.kitGit'}, id='oeisdata'),
	pytest.param('pandas', {'mapFolding.algorithms.matrixMeandersPandas', 'mapFolding.synthesized.matrixMeanders.prunePandas'}, id='pandas'),
	pytest.param('polars', {'mapFolding.algorithms.matrixMeandersPolars'}, id='polars'),
	pytest.param('testing', {'mapFolding.tests', 'mapFolding.tests.conftest'}, id='testing'),
))
def test_optionalDependencies(commandImport: list[str], extra: str, boxOfModule: set[str]) -> None:
	"""After `pip install mapFolding[extra]`, each module in `boxOfModule` imports.

	An extra can supply a distribution of another extra, as `testing` supplies `pandas`, so this test ignores other modules.
	`testing` also supplies the plugin `mapFolding.tests.conftest`, which another package's tests import.

	Gap: the `testing` dependency group does not install the distributions of the `codon` extra. No module imports `polars`.
	"""
	assertEqualTo(boxOfModule.intersection(json.loads(subprocess.run(commandImport, check=True, stdout=subprocess.PIPE).stdout))
		, set(), 'import_module', extra=extra)
