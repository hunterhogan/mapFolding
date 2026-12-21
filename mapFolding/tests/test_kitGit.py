"""Clone, update, and check out selected files of a Git repository whose head lacks the file contents."""
from __future__ import annotations

from contextlib import closing
from dulwich.refs import Ref
from dulwich.repo import Repo
from itertools import filterfalse
from mapFolding.kitFilesystem import readText
from mapFolding.kitGit import checkoutPaths, updateRepo, 工repo
from mapFolding.tests import assertEqualTo
from mapFolding.tests.dataSamples.repositories import lookupFilesOEISdataCloned, lookupFilesOEISdataLatest, lookupFilesOEISdataLFS
from operator import attrgetter, methodcaller
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
import pytest

if TYPE_CHECKING:
	from collections.abc import Mapping

@pytest.mark.parametrize('boxOfRelativePath, expected', (
	pytest.param((), {}, id='none'),
	pytest.param((PurePosixPath('seq/A001/A001415.seq'),), {'seq/A001/A001415.seq': lookupFilesOEISdataCloned['seq/A001/A001415.seq']}
		, id='text'),
	pytest.param((PurePosixPath('files/A001/b001415.txt'),), {'files/A001/b001415.txt': lookupFilesOEISdataLFS['files/A001/b001415.txt']}
		, id='pointerLFS'),
	pytest.param((PurePosixPath('seq/A005/A005316.seq'),), {}, id='absentFromHead'),
	pytest.param((PurePosixPath('seq/A000/A000136.seq'), PurePosixPath('files/A001/b001415.txt'), PurePosixPath('seq/A005/A005316.seq'))
		, {'seq/A000/A000136.seq': lookupFilesOEISdataCloned['seq/A000/A000136.seq']
			, 'files/A001/b001415.txt': lookupFilesOEISdataLFS['files/A001/b001415.txt']}, id='textPointerLFSAbsent'),
))
def test_checkoutPaths(repo: Repo, boxOfRelativePath: tuple[PurePosixPath, ...], expected: Mapping[str, str]) -> None:
	"""The working tree holds exactly the selected files of the head commit, and the call returns the received repository."""
	assert checkoutPaths(boxOfRelativePath, repo) is repo
	pathRepository = Path(repo.path)
	boxOfPathFilenames: tuple[Path, ...] = tuple(filter(Path.is_file
		, filterfalse(methodcaller('is_relative_to', pathRepository / '.git'), pathRepository.rglob('*'))))
	assertEqualTo(dict(zip(map(Path.as_posix, map(methodcaller('relative_to', pathRepository), boxOfPathFilenames)), map(readText, boxOfPathFilenames), strict=True))
		, expected, checkoutPaths.__name__, boxOfRelativePath)

def test_updateRepo(repo: Repo, urlRepository: str) -> None:
	"""The head of the received repository becomes the head of `main` of the remote `origin`."""
	assert updateRepo(repo) is repo
	with closing(Repo(urlRepository)) as repoRemote:
		assertEqualTo(repo.head(), repoRemote.refs[Ref(b'refs/heads/main')], updateRepo.__name__, urlRepository)

def test_updateRepoCheckoutPaths(repo: Repo) -> None:
	"""After an update, a check out writes the files of the latest commit.

	(AI generated docstring)
	"""
	checkoutPaths(map(PurePosixPath, lookupFilesOEISdataLatest), updateRepo(repo))
	assertEqualTo(dict(zip(lookupFilesOEISdataLatest, map(readText, map(Path(repo.path).joinpath, lookupFilesOEISdataLatest)), strict=True))
		, lookupFilesOEISdataLatest, checkoutPaths.__name__, updateRepo.__name__)

def test_工repo(urlRepository: str, tmp_path: Path) -> None:
	"""Without a directory at `pathRepository`, the clone has the head of `main`, `origin` is `urlRepository`, and no file is checked out."""
	pathRepository: Path = tmp_path / 'cloneNew'
	with closing(工repo(pathRepository, urlRepository)) as repo, closing(Repo(urlRepository)) as repoRemote:
		assertEqualTo((tuple(map(attrgetter('name'), pathRepository.iterdir())), repo.head(), repo.get_config().get((b'remote', b'origin'), b'url'))
			, (('.git',), repoRemote.refs[Ref(b'refs/heads/main')], urlRepository.encode()), 工repo.__name__, pathRepository, urlRepository)

def test_工repoOpen(repo: Repo) -> None:
	"""With a clone at `pathRepository`, the function opens the clone without fetching, whatever `urlRepository` is.

	(AI generated docstring)
	"""
	with closing(工repo(Path(repo.path), 'https://mapFolding.invalid/oeisdata.git')) as repoOpened:
		assertEqualTo((repoOpened.path, repoOpened.head()), (repo.path, repo.head()), 工repo.__name__, repo.path)
