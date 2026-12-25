"""Download absent files from, and upload selected files to, a Hugging Face dataset repository.

(AI generated docstring)

You can use this module to keep a partial local copy of any dataset repository. The local copy is an
ordinary directory with the same layout as the repository, so computations read and write its files
directly. Hugging Face authenticates each request and decides who can write to a repository.

`mapFolding.theSSOT.settingsPackage` holds the `repo_id` and the directory of each dataset repository.

Contents
--------
Functions
	downloadPathAbsent
		Locate a file in the local copy, downloading the file when the local copy lacks it.
	locatePathFAILearly
		Locate a new file in the local copy, rejecting a file that exists.
	pathExists吗
		Test whether the local copy or the repository has a file.
	uploadPaths
		Upload the selected files from the local copy in one commit.
"""
from __future__ import annotations

from huggingface_hub import CommitOperationAdd, create_commit, get_paths_info, hf_hub_download, is_offline_mode
from mapFolding.theSSOT import settingsPackage
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Iterable
	from huggingface_hub import CommitInfo
	from pathlib import Path, PurePosixPath

def _getRepository(pathRepository: Path | None, repo_id: str | None) -> tuple[Path, str]:
	if repo_id is None:
		repo_id = settingsPackage.repositoryDataRoot
		pathRepository = pathRepository or settingsPackage.Z0Z_pathHuggingFace
	return pathRepository or settingsPackage.getPathRepository(repo_id), repo_id

def downloadPathAbsent(relativePath: PurePosixPath, pathRepository: Path | None = None, repo_id: str | None = None) -> Path:
	"""Locate `relativePath` in the local copy `pathRepository`, downloading the file when it is absent.

	(AI generated docstring)

	You can use the result to read a file from `repo_id` without first downloading the repository.

	Parameters
	----------
	relativePath : PurePosixPath
		Path of the file relative to the root of the repository.
	pathRepository : Path
		Directory of the local copy. A download creates the directory when the directory is absent.
		When you omit `pathRepository` and `repo_id`, the directory is
		`settingsPackage.Z0Z_pathHuggingFace`. When you pass only `repo_id`, the directory is
		`settingsPackage.getPathRepository(repo_id)`.
	repo_id : str = settingsPackage.repositoryDataRoot
		Dataset repository in the form `'owner/name'`.

	Returns
	-------
	pathFilename : Path
		`pathRepository` joined with `relativePath`.

	See Also
	--------
	`uploadPaths`
		Upload files from the local copy to the repository.

	Existing Files
	--------------
	An existing file is never compared with the repository and never replaced, so a computed file
	that you have not uploaded is safe, and reading an existing file needs no network connection.
	To replace an existing file with the version in the repository, delete the existing file first.

	Download Failures
	-----------------
	This function propagates `huggingface_hub.errors.EntryNotFoundError` if neither the local copy
	nor the repository has the file, or if the local copy lacks the file and Hugging Face is
	unavailable. If the local copy lacks the file and Hugging Face answers that the repository does
	not exist, or that your account cannot read the repository, this function propagates
	`huggingface_hub.errors.RepositoryNotFoundError`.

	Examples
	--------
	The module `mapFolding.algorithms.insertion` streams the album of a smaller map.

		```python
		diagrams = streamAlbum(downloadPathAbsent(relativePathAnte, settingsPackage.Z0Z_pathHuggingFace, settingsPackage.repositoryDataRoot))
		```
	"""
	pathRepository, repo_id = _getRepository(pathRepository, repo_id)
	pathFilename: Path = pathRepository / relativePath
	if not pathFilename.exists():
		hf_hub_download(repo_id, str(relativePath), repo_type='dataset', local_dir=pathRepository)
	return pathFilename

def locatePathFAILearly(relativePath: PurePosixPath, pathRepository: Path | None = None, repo_id: str | None = None) -> Path:
	"""Locate the new file `relativePath` in the local copy `pathRepository` before beginning a long computation.

	(AI generated docstring)

	You can use this function to avoid computing a file that exists, and to avoid replacing a file in
	`repo_id` when you upload the new file.

	Parameters
	----------
	relativePath : PurePosixPath
		Path of the file relative to the root of the repository.
	pathRepository : Path
		Directory of the local copy. This function does not create the directory.
		When you omit `pathRepository` and `repo_id`, the directory is
		`settingsPackage.Z0Z_pathHuggingFace`. When you pass only `repo_id`, the directory is
		`settingsPackage.getPathRepository(repo_id)`.
	repo_id : str = settingsPackage.repositoryDataRoot
		Dataset repository in the form `'owner/name'`.

	Returns
	-------
	pathFilename : Path
		`pathRepository` joined with `relativePath`. The file is absent.

	Raises
	------
	FileExistsError
		If `pathExists吗` finds the file in the local copy or the repository.

	See Also
	--------
	`pathExists吗`
		Test for the file and learn how offline mode and connection failures affect the test.

	Repository Failures
	-------------------
	If `pathExists吗` asks Hugging Face about a repository that does not exist, or that your account
	cannot read, this function propagates `huggingface_hub.errors.RepositoryNotFoundError`.

	Examples
	--------
	The module `mapFolding.algorithms.insertion` locates the album of `mapShape`.

		```python
		pathFilenameAlbum: Path = locatePathFAILearly(makePathFilenameFolds(mapShape, PurePosixPath(), suffix='.album')
			, settingsPackage.Z0Z_pathHuggingFace, settingsPackage.repositoryDataRoot)
		```
	"""
	pathRepository, repo_id = _getRepository(pathRepository, repo_id)
	if pathExists吗(relativePath, pathRepository, repo_id):
		message: str = f'I found that `{str(relativePath) = }` already exists in `{pathRepository = }` or `{repo_id = }`.'
		raise FileExistsError(message)
	return pathRepository / relativePath

def pathExists吗(relativePath: PurePosixPath, pathRepository: Path | None = None, repo_id: str | None = None) -> bool:
	"""Test whether the local copy `pathRepository` or the repository `repo_id` has the file at `relativePath`.

	(AI generated docstring)

	You can use this function before computing a file. The function does not download the file, and
	it asks Hugging Face only when the local copy lacks the file. A directory at `relativePath`
	also counts.

	Parameters
	----------
	relativePath : PurePosixPath
		Path of the file relative to the root of the repository.
	pathRepository : Path
		Directory of the local copy. When you omit `pathRepository` and `repo_id`, the directory is
		`settingsPackage.Z0Z_pathHuggingFace`. When you pass only `repo_id`, the directory is
		`settingsPackage.getPathRepository(repo_id)`.
	repo_id : str = settingsPackage.repositoryDataRoot
		Dataset repository in the form `'owner/name'`.

	Returns
	-------
	exists : bool
		`True` when the local copy or the repository has the file.

	See Also
	--------
	`downloadPathAbsent`
		Locate an existing file, downloading the file when the local copy lacks it.

	Offline Mode
	------------
	If you set the environment variable `HF_HUB_OFFLINE` to `1`, the result describes only the local
	copy. Otherwise, a connection failure propagates, because an unavailable repository does not
	prove that the file is absent. If this function asks Hugging Face about a repository that does
	not exist, or that your account cannot read, this function propagates
	`huggingface_hub.errors.RepositoryNotFoundError`.
	"""
	pathRepository, repo_id = _getRepository(pathRepository, repo_id)
	return ((pathRepository / relativePath).exists()
		or (not is_offline_mode() and bool(get_paths_info(repo_id, str(relativePath), repo_type='dataset'))))

def uploadPaths(boxOfRelativePath: Iterable[PurePosixPath], pathRepository: Path | None = None, repo_id: str | None = None
	, commit_message: str = 'Update data') -> CommitInfo:
	"""Upload the files at `boxOfRelativePath` from the local copy `pathRepository` in one commit.

	(AI generated docstring)

	You can use this function to publish new or changed files. Only the selected files change, so an
	outdated file elsewhere in the local copy cannot replace a newer file in the repository.

	Parameters
	----------
	boxOfRelativePath : Iterable[PurePosixPath]
		Paths of existing files relative to both `pathRepository` and the root of the repository.
	pathRepository : Path
		Directory of the local copy. When you omit `pathRepository` and `repo_id`, the directory is
		`settingsPackage.Z0Z_pathHuggingFace`. When you pass only `repo_id`, the directory is
		`settingsPackage.getPathRepository(repo_id)`.
	repo_id : str = settingsPackage.repositoryDataRoot
		Existing dataset repository in the form `'owner/name'`.
	commit_message : str = 'Update data'
		Summary of the commit.

	Returns
	-------
	commitInfo : CommitInfo
		Description of the commit. When every selected file matches the repository, Hugging Face
		skips the new commit and describes the latest commit.

	See Also
	--------
	`downloadPathAbsent`
		Download a file that the local copy lacks.

	File Replacement
	----------------
	A selected file replaces the file at the same path in the repository. The history of the
	repository keeps the replaced version.

	Upload Failures
	---------------
	This function propagates `ValueError` if a selected file does not exist in the local copy, and
	`huggingface_hub.errors.HfHubHTTPError` if Hugging Face rejects the commit, such as when your
	account cannot write to `repo_id`.

	Examples
	--------
	The script `easyRun/pushAlbums.py` uploads the albums of the selected map shapes.

		```python
		uploadPaths(map(partial(makePathFilenameFolds, path=PurePosixPath(), suffix='.album'), boxOfMapShape)
			, settingsPackage.Z0Z_pathHuggingFace, settingsPackage.repositoryDataRoot, commit_message)
		```
	"""
	pathRepository, repo_id = _getRepository(pathRepository, repo_id)
	boxOfRelativePath = tuple(boxOfRelativePath)
	return create_commit(repo_id
		, map(CommitOperationAdd, map(str, boxOfRelativePath), map(pathRepository.joinpath, boxOfRelativePath), strict=True)
		, commit_message=commit_message, repo_type='dataset')
