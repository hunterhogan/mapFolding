"""Fixtures that own temporary files, package state, the processor total, a command, and expensive immutable objects.

Another package that counts with `mapFolding` receives these fixtures by registering this module as a plugin in a `conftest.py`
that pytest loads at startup, such as the one in the tests directory that its `testpaths` names:
`pytest_plugins = ('mapFolding.tests.conftest',)`.
"""
from __future__ import annotations

from contextlib import closing, ExitStack
from functools import partial
from humpy_cytoolz import compose_left, valfilter
from hunterMakesPy import raiseIfNone
from hunterMakesPy.parseParameters import defineConcurrencyLimit
from importlib.metadata import packages_distributions, requires
from itertools import chain, product as CartesianProduct, repeat
from mapFolding import kitFilesystem
from mapFolding.dataBaskets import StateElimination, StateMapFolding
from mapFolding.kitAST.RecipeJob import RecipeJobTheorem2
from mapFolding.kitAST.theSSOT import (
	default, defaultMapFolding, defaultMapFoldingNxN, defaultMapFoldingSymmetric, defaultMatrixAxis, defaultMatrixMeanders, defaultOEIS)
from mapFolding.kitFilesystem import getDataFrameFoldings, makePathFilenameFolds, readAlbum, readText, writeAlbum, writeText
from mapFolding.oeis import getMetadata, getTriangle, getValuesKnown
from mapFolding.oeis._beDRY import formatOEISid
from mapFolding.oeis._kitFilesystem import makePathFilename_bFile
from mapFolding.synthesized.initializeState import transitionOnGroupsOfFolds
from mapFolding.tests.dataSamples.repositories import lookupFilesOEISdataCloned, lookupFilesOEISdataLatest, lookupFilesOEISdataLFS
from mapFolding.theSSOT import settingsPackage
from more_itertools import consume
from numba import get_num_threads, set_num_threads
#pyrefly: ignore[missing-module-attribute] # ty: ignore[missing-module-member] #=SIN= `numba.core.config` creates `NUMBA_NUM_THREADS` at runtime.
from numba.core.config import NUMBA_NUM_THREADS
from operator import add, attrgetter, itemgetter
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pathlib import Path, PurePosixPath
from stat import S_ISDIR
from typing import TYPE_CHECKING
from unittest.mock import patch
import numpy
import pytest
import sys
import tomllib

if TYPE_CHECKING:
	from collections.abc import Iterator
	from dulwich.objects import Commit
	from dulwich.repo import Repo
	from mapFolding.oeis import OEISid
	from mapFolding.theTypes import Default, Folding, 形Triangle
	from numpy.typing import NDArray
	from typing import Any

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
def arrayFoldings(mapShape: tuple[int, ...]) -> NDArray[numpy.uint8]:
	"""The enumerated foldings of the 2^n-dimensional `mapShape`: one row per folding, and the leaf at each pile in its column."""
	return getDataFrameFoldings(StateElimination(mapShape)).to_numpy(dtype=numpy.uint8)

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
def pathAlbum(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
	"""Album directory, owned by one test, in place of `settingsPackage.pathAlbum`.

	The directory holds a copy of the sample album of the `mapShape` in `request.param`, or no album if `request.param` is `None`.
	"""
	pathAlbum: Path = tmp_path / 'albums'
	pathAlbum.mkdir()
	if request.param is not None:
		writeAlbum(readAlbum(makePathFilenameFolds(request.param, settingsPackage.pathDataSamples, suffix='.album'))
			, makePathFilenameFolds(request.param, pathAlbum, suffix='.album'))
	monkeypatch.setattr(settingsPackage, 'pathAlbum', pathAlbum)
	return pathAlbum

@pytest.fixture(scope='session')
def albumKnown(request: pytest.FixtureRequest) -> tuple[Folding, ...]:
	"""The sample album of the `mapShape` in `request.param`, or no foldings if `request.param` is `None`."""
	albumKnown: tuple[Folding, ...] = ()
	if request.param is not None:
		albumKnown = readAlbum(makePathFilenameFolds(request.param, settingsPackage.pathDataSamples, suffix='.album'))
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
		writeText(request.param, makePathFilename_bFile(formatOEISid(oeisID), tmp_path))
	return tmp_path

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
def pathRoot(tmp_path: Path) -> Iterator[Path]:
	"""Directory, owned by one test, in place of the `pathRoot` of every `Default` in `mapFolding.kitAST.theSSOT`.

	(AI generated docstring)

	Each `pathRoot` changes in place, so a module synthesizer that reads its `Default` from `mapFolding.kitAST.theSSOT` writes in the
	directory. Each `pathRoot` is restored after the test.
	"""
	with ExitStack() as stackOfPatches:
		consume(map(stackOfPatches.enter_context, map(partial(patch.dict, pathRoot=PurePosixPath(tmp_path)), map(itemgetter('filesystem')
			, (default, defaultMapFolding, defaultMapFoldingNxN, defaultMapFoldingSymmetric, defaultMatrixAxis, defaultMatrixMeanders, defaultOEIS)))))
		yield tmp_path

@pytest.fixture
def urlRepository(tmp_path: Path) -> str:
	"""URL of a Git repository, owned by one test, whose branch `main` has the files of `dataSamples.repositories` in two commits.

	(AI generated docstring)

	The first commit holds `lookupFilesOEISdataCloned`, a Git LFS pointer for each file of `lookupFilesOEISdataLFS`, and a
	`.lfsconfig` that names the Git LFS store of the repository. The second commit, the head of `main`, adds or replaces the files
	of `lookupFilesOEISdataLatest`.
	"""
	#=SIN= Import inside a function: `dulwich` is optional, and another package's tests import this module.
	from dulwich import porcelain
	from dulwich.lfs import LFSPointer, LFSStore
	from dulwich.refs import Ref

	pathRepository: Path = tmp_path / 'remote'
	signature: bytes = b'mapFolding tests <tests@mapFolding.invalid>'
	with closing(porcelain.init(pathRepository)) as repoRemote:
		repoRemote.refs.set_symbolic_ref(Ref(b'HEAD'), Ref(b'refs/heads/main'))
		lookupFiles: dict[str, str] = {'.lfsconfig': f'[lfs]\n\turl = {(pathRepository / '.git' / 'lfs').as_uri()}\n'
			, **lookupFilesOEISdataCloned
			, **dict(zip(lookupFilesOEISdataLFS, map(compose_left(LFSPointer.to_bytes, bytes.decode), map(LFSPointer
				, map(LFSStore.from_repo(repoRemote, create=True).write_object, zip(map(str.encode, lookupFilesOEISdataLFS.values()), strict=True))
				, map(len, map(str.encode, lookupFilesOEISdataLFS.values())), strict=True)), strict=True))}
		consume(map(writeText, lookupFiles.values(), map(pathRepository.joinpath, lookupFiles), strict=True))
		porcelain.add(repoRemote, list(map(str, map(pathRepository.joinpath, lookupFiles))))
		porcelain.commit(repoRemote, b'cloned', author=signature, committer=signature, sign=False)
		consume(map(writeText, lookupFilesOEISdataLatest.values(), map(pathRepository.joinpath, lookupFilesOEISdataLatest), strict=True))
		porcelain.add(repoRemote, list(map(str, map(pathRepository.joinpath, lookupFilesOEISdataLatest))))
		porcelain.commit(repoRemote, b'latest', author=signature, committer=signature, sign=False)
	return str(pathRepository)

@pytest.fixture
def repo(urlRepository: str, tmp_path: Path) -> Iterator[Repo]:
	"""A clone of `urlRepository`, owned by one test, whose head is the parent of `main`.

	(AI generated docstring)

	Like a new clone from `mapFolding.kitGit.工repo`, the clone has one commit and its trees, no file contents, and no checked out
	files, and its remote `origin` is `urlRepository`. `dulwich` sends every object of a local repository, so a clone that `工repo`
	makes from `urlRepository` would hold the file contents. The clone is closed after the test.
	"""
	#=SIN= Import inside a function: `dulwich` is optional, and another package's tests import this module.
	from dulwich.object_store import iter_tree_contents
	from dulwich.objectspec import parse_commit
	from dulwich.refs import Ref
	from dulwich.repo import Repo

	with closing(Repo(urlRepository)) as repoRemote, closing(Repo.init(str(tmp_path / 'clone'), mkdir=True)) as repo:
		commit: Commit = parse_commit(repoRemote, parse_commit(repoRemote, Ref(b'refs/heads/main')).parents[0])
		repo.object_store.add_objects(list(zip(chain((commit,), map(repoRemote.object_store.__getitem__, chain((commit.tree,)
			, map(attrgetter('sha'), filter(compose_left(attrgetter('mode'), S_ISDIR)
				, iter_tree_contents(repoRemote.object_store, commit.tree, include_trees=True)))))), repeat(None))))
		configuration = repo.get_config()
		configuration.set((b'remote', b'origin'), b'url', urlRepository.encode())
		configuration.write_to_path()
		repo.refs[Ref(b'HEAD')] = commit.id
		yield repo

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
		, *valfilter(compose_left(partial(map, canonicalize_name), boxOfDistribution.isdisjoint), packages_distributions())]
