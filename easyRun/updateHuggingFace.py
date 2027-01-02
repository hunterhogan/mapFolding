from __future__ import annotations

from functools import partial
from mapFolding.kitFilesystem import makePathFilenameFolds
from mapFolding.kitHuggingFace import uploadPaths
from mapFolding.theSSOT import settingsPackage
from pathlib import PurePosixPath

if __name__ == '__main__':
	boxOfMapShape: tuple[tuple[int, ...], ...] = ((2, 3),)
	commit_message: str = 'Update permutations'

	print(uploadPaths(map(partial(makePathFilenameFolds, path=PurePosixPath(), suffix='.permutations'), boxOfMapShape)
		, settingsPackage.Z0Z_pathHuggingFace, settingsPackage.repositoryDataRoot, commit_message))
