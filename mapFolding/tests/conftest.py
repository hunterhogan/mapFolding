"""Fixtures that own temporary files, package state, the processor total, a command, and expensive immutable objects.

Another package that counts with `mapFolding` receives these fixtures by registering this module as a plugin in a `conftest.py`
that pytest loads at startup, such as the one in the tests directory that its `testpaths` names:
`pytest_plugins = ('mapFolding.tests.conftest',)`.
"""
from __future__ import annotations

from contextlib import ExitStack
from datasets import load_dataset
from functools import partial
from humpyToolz import compose_left, filterValue
from hunterMakesPy import raiseIfNone
from hunterMakesPy.parseParameters import defineConcurrencyLimit
from importlib.metadata import packages_distributions, requires
from importlib.util import find_spec
from itertools import chain, product as CartesianProduct, repeat
from mapFolding import kitFilesystem
from mapFolding.algorithms import permutationsMeanders
from mapFolding.beDRY import makeIdentifierMap
from mapFolding.dataBaskets import StateMapFolding
from mapFolding.dataStructures import makeTableFoldings
from mapFolding.kitAST.RecipeJob import RecipeJobTheorem2
from mapFolding.kitAST.theSSOT import (
	default, defaultMapFolding, defaultMapFoldingNxN, defaultMapFoldingSymmetric, defaultMatrixAxis, defaultMatrixMeanders, defaultOEIS)
from mapFolding.kitFilesystem import readText, writeText
from mapFolding.oeis import configureStorage, getMetadata, getTriangle, getValuesKnown, settingsOEIS
from mapFolding.oeis._beDRY import formatOEISid
from mapFolding.oeis._kitFilesystem import makePathFilename_bFile
from mapFolding.synthesized.initializeState import transitionOnGroupsOfFolds
from mapFolding.synthesized.permutations import permutationsSemi, permutationsStamps
from mapFolding.theSSOT import settingsPackage
from more_itertools import consume
from numba import get_num_threads, set_num_threads
#pyrefly: ignore[missing-module-attribute] # ty: ignore[missing-module-member] #=SIN= `numba.core.config` creates `NUMBA_NUM_THREADS` at runtime.
from numba.core.config import NUMBA_NUM_THREADS
from operator import add, itemgetter
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pathlib import Path, PurePosixPath
from pyarrow.parquet import write_table
from typing import TYPE_CHECKING
from unittest.mock import patch
import numpy
import pytest
import sys
import tomllib

if TYPE_CHECKING:
	from collections.abc import Iterator
	from mapFolding.oeis import OEISid
	from mapFolding.theTypes import Default, Folding, 形Triangle
	from typing import Any

collect_ignore: list[str] = []
"""Test modules that need the dependency group `export`, which the group `testing` does not install.

(AI generated docstring)
"""
if find_spec('pydantic') is None:
	collect_ignore.append('test_exportFunctions.py')

@pytest.fixture
def boxOfIdentifiers() -> tuple[Default, ...]:
	"""Each `Default` of the package whose module generators are under test. A package that builds on `mapFolding` replaces this fixture."""
	return (default, defaultMapFolding, defaultMapFoldingNxN, defaultMapFoldingSymmetric, defaultMatrixAxis, defaultMatrixMeanders, defaultOEIS)

@pytest.fixture
def expected(oeisID: OEISid, n: int) -> int:
	"""a(n) of `oeisID` in the OEIS b-file that `mapFolding.oeis` stores."""
	return getValuesKnown(oeisID)[n]

@pytest.fixture
def cellsKnown(oeisID: OEISid, n: int) -> list[int]:
	"""The cells T(n, k), for every k, of the triangle `oeisID` in the OEIS b-file that `mapFolding.oeis` stores."""
	return getTriangle(oeisID)[n]

@pytest.fixture(scope='session')
def semiMeandersByWinding() -> 形Triangle:
	"""The A400429 triangle, each row followed by one zero cell.

	Row n has floor(n/2) cells because no semi-meander with n crossings has a winding number above n - 2. The zero cell supplies
	T(2,2) = 0, which the A077460 identity reads at n = 2. Row 46 is partial, so its zero cell is not a count. Consumers do not
	mutate the triangle.
	"""
	triangleRows: dict[int, list[int]] = getTriangle('A400429')
	return dict(zip(triangleRows, map(add, triangleRows.values(), repeat([0])), strict=True))

@pytest.fixture
def pathRootJobDEFAULT(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
	"""Default job directory, owned by one test, in place of the user's data directory."""
	pathRootJobDEFAULT: Path = tmp_path / 'jobs'
	pathRootJobDEFAULT.mkdir()
	monkeypatch.setattr(kitFilesystem, 'getPathRootJobDEFAULT', partial(Path, pathRootJobDEFAULT))
	return pathRootJobDEFAULT

@pytest.fixture
def pathLikeWrite(request: pytest.FixtureRequest, pathRootJobDEFAULT: Path) -> Path:
	"""The relative path in `request.param` joined to `pathRootJobDEFAULT`.

	The path is absolute: the target resolves an existing relative directory, such as `'.'`, against the working directory.
	"""
	return pathRootJobDEFAULT / request.param

@pytest.fixture
def repositoryDataRoot(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
	"""Directory with the layout of the dataset, owned by one test, in place of `settingsPackage.repositoryDataRoot`.

	(AI generated docstring)

	`request.param` has the foldings of each `mapShape`. Each map has only the split `leavesOrdered`, so a consumer that asks for another
	split fails. At least one map is necessary, because `datasets` raises `EmptyDatasetError` for a directory without data.
	"""
	pathRepository: Path = tmp_path / 'mapFolding'
	boxOfIdentifierMap: tuple[str, ...] = tuple(map(makeIdentifierMap, request.param))
	consume(map(partial(Path.mkdir, parents=True), map(pathRepository.joinpath, boxOfIdentifierMap)))
	consume(map(write_table, map(makeTableFoldings, map(partial(numpy.array, dtype=numpy.uint8), request.param.values()))
		, map(pathRepository.joinpath, map('{}/leavesOrdered-00000-of-00001.parquet'.format, boxOfIdentifierMap)), strict=True))
	writeText('\n'.join(('---', 'configs:', *map(
		'- config_name: {0}\n  data_files:\n  - split: leavesOrdered\n    path: {0}/leavesOrdered-*'.format, boxOfIdentifierMap), '---', ''))
		, pathRepository / 'README.md')
	monkeypatch.setattr(settingsPackage, 'repositoryDataRoot', str(pathRepository))
	return pathRepository

@pytest.fixture(scope='session')
def albumKnown(request: pytest.FixtureRequest) -> tuple[Folding, ...]:
	"""The split `leavesOrdered` of the `mapShape` in `request.param` in `dataSamples`, or no foldings if `request.param` is `None`."""
	albumKnown: tuple[Folding, ...] = ()
	if request.param is not None:
		albumKnown = tuple(map(tuple, map(dict.values, load_dataset(str(settingsPackage.pathTestsDataSamples), makeIdentifierMap(request.param)
			, split='leavesOrdered', streaming=True))))
	return albumKnown

@pytest.fixture
def valuesKnown(request: pytest.FixtureRequest, oeisID: OEISid) -> Iterator[dict[int, int]]:
	"""The shared known values of `oeisID`, whose contents are `request.param` for one test.

	The contents change in place, because `getValuesKnown` caches the shared dictionary. The known values and the rest of the
	metadata of `oeisID` are restored after the test.
	"""
	with patch.dict(getMetadata(oeisID)), patch.dict(getValuesKnown(oeisID), request.param, clear=True):
		yield getValuesKnown(oeisID)

@pytest.fixture
def pathTerms(request: pytest.FixtureRequest, oeisID: OEISid, tmp_path: Path) -> Path:
	"""Terms directory, owned by one test, holding the b-file of `oeisID` with the contents in `request.param`, or no b-file if `request.param` is `None`."""
	if request.param is not None:
		pathFilename: Path = makePathFilename_bFile(formatOEISid(oeisID), tmp_path)
		writeText(request.param, pathFilename)
	return tmp_path

@pytest.fixture
def storageTerms() -> Iterator[None]:
	"""The computed-term storage, which one test configures. The settings and the known values are restored after the test.

	(AI generated docstring)
	"""
	pathTermsComputed: Path = settingsPackage.pathTermsComputed
	boxOfPathsTerms: tuple[Path, ...] = settingsOEIS.boxOfPathsTerms
	yield
	configureStorage(pathTermsComputed, boxOfPathsTerms=boxOfPathsTerms)

@pytest.fixture
def pathFilename(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
	"""Path, in a directory owned by one test, of a file containing `request.param`, or of no file if `request.param` is `None`."""
	pathFilename: Path = tmp_path / 'nested' / 'chicken.txt'
	if request.param is not None:
		writeText(request.param, pathFilename)
	return pathFilename

@pytest.fixture
def job(request: pytest.FixtureRequest, tmp_path: Path) -> RecipeJobTheorem2:
	"""Recipe for a Numba counting job for the `mapShape` in `request.param`, whose module and count file belong to one test."""
	state: StateMapFolding = transitionOnGroupsOfFolds(StateMapFolding(request.param))
	return RecipeJobTheorem2(state, pathModule=PurePosixPath(tmp_path), identifierModule='jobNumba'
		, pathFilenameTotalFolds=PurePosixPath(tmp_path, 'jobNumba.totalFolds'), totalFoldsMultiplier=state.totalLeaves)

@pytest.fixture
def identifiers(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Default]:
	"""The `Default` in `request.param`, whose `pathRoot` is a directory owned by one test.

	`pathRoot` changes in place, so a generator that reads the same `Default` from its package also writes there. `pathRoot` is
	restored after the test.
	"""
	with patch.dict(request.param['filesystem'], pathRoot=PurePosixPath(tmp_path)):
		yield request.param

@pytest.fixture
def pathPackage() -> Path:
	"""Directory of the package whose module generators are under test. A package that builds on `mapFolding` replaces this fixture."""
	return settingsPackage.pathPackage

@pytest.fixture
def pathRoot(tmp_path: Path, boxOfIdentifiers: tuple[Default, ...]) -> Iterator[Path]:
	"""Directory, owned by one test, in place of the `pathRoot` of every `Default` in `boxOfIdentifiers`.

	(AI generated docstring)

	Each `pathRoot` changes in place, so a module synthesizer that reads its `Default` from its package writes in the directory. Each
	`pathRoot` is restored after the test.
	"""
	with ExitStack() as stackOfPatches:
		consume(map(stackOfPatches.enter_context, map(partial(patch.dict, pathRoot=PurePosixPath(tmp_path)), map(itemgetter('filesystem'), boxOfIdentifiers))))
		yield tmp_path

@pytest.fixture
def cpuTotal(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
	"""Processor total `request.param` for `defineConcurrencyLimit` and the Numba thread count; the Numba thread count is restored after the test."""
	threadsNumba: int = get_num_threads()
	monkeypatch.setitem(raiseIfNone(defineConcurrencyLimit.__kwdefaults__), 'cpuTotal', request.param)
	#=SIN= Type-checker suppression: `numba.core.config` creates `NUMBA_NUM_THREADS` at runtime through `globals()`, so its type is unknown.
	set_num_threads(min(request.param, NUMBA_NUM_THREADS))
	yield request.param
	set_num_threads(threadsNumba)

@pytest.fixture
def nConcurrency(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
	"""Least index `request.param` for which each enumerator of permutations starts worker processes.

	(AI generated docstring)
	"""
	monkeypatch.setattr(permutationsMeanders, 'nConcurrency', request.param)
	monkeypatch.setattr(permutationsSemi, 'nConcurrency', request.param)
	monkeypatch.setattr(permutationsStamps, 'nConcurrency', request.param)
	return request.param

@pytest.fixture
def commandImport(extra: str, pytestconfig: pytest.Config) -> list[str]:
	"""Command that imports each module in a new interpreter, which lacks what `pip install mapFolding[extra]` does not install.

	`pyproject.toml` supplies the requirements of the package, because the metadata of an editable installation can be out of
	date. The metadata of each other distribution supplies its requirements. An import name is absent if every distribution that
	supplies the name is one that the installation does not need. An empty `extra` is an installation without extras.
	"""
	project: dict[str, Any] = tomllib.loads(readText(raiseIfNone(pytestconfig.inipath)))['project']
	boxOfDistribution: set[str] = {canonicalize_name(project['name'])}
	boxOfRequirement: set[tuple[str, str]] = set()
	boxOfPending: set[tuple[str, str]] = set(zip(
		chain(project['dependencies'], {'': (), **project['optional-dependencies']}[extra]), repeat('')))
	while boxOfPending:
		boxOfRequirement.update(boxOfPending)
		specifier, extraRequired = boxOfPending.pop()
		requirement: Requirement = Requirement(specifier)
		if requirement.marker is None or requirement.marker.evaluate({'extra': extraRequired}):
			boxOfDistribution.add(canonicalize_name(requirement.name))
			boxOfPending.update(set(CartesianProduct(requires(requirement.name) or (), ('', *requirement.extras))) - boxOfRequirement)
	return [sys.executable, '-X', 'utf8', str(settingsPackage.pathPackage / 'tests' / 'importModules.py')
		, str(settingsPackage.pathPackage.parent), settingsPackage.identifierPackage
		, *filterValue(compose_left(partial(map, canonicalize_name), boxOfDistribution.isdisjoint), packages_distributions())]
