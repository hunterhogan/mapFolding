from __future__ import annotations

from functools import partial
from io import RawIOBase
from itertools import filterfalse, repeat
from mapFolding.kitFilesystem import copyTexts, removeDirectoriesEmpty
from mapFolding.oeis import settingsOEIS
from mapFolding.oeis._kitFilesystem import filterEntryAbsent, makeBoxOfPathFilename, removeTermsPublished
from more_itertools import consume
from operator import attrgetter
from pathlib import Path, PurePosixPath
from tqdm.auto import tqdm
from typing import override, TYPE_CHECKING

if TYPE_CHECKING:
	from collections.abc import Buffer, Iterable, Mapping, Sequence
	from dulwich.diff_tree import TreeChange
	from dulwich.objects import ObjectID
	from dulwich.refs import Ref
	from dulwich.repo import Repo
	from mapFolding.oeis import OEISid
	from typing import Never

class StreamStatus(RawIOBase):
	def __init__(self, statusBar: tqdm[Never]) -> None:
		super().__init__()
		self.statusBar: tqdm[Never] = statusBar

	@override
	def write(self, b: Buffer, /) -> int:
		showMessage(self.statusBar, bytes(b))
		return memoryview(b).nbytes

def makeStatusBar(desc: str) -> tqdm[Never]:
	return tqdm(desc=desc, leave=False, bar_format='{desc} {elapsed}{postfix}')

def showMessage(statusBar: tqdm[Never], message: bytes) -> None:
	statusBar.set_postfix_str(message.decode(errors='replace').strip())

def addSparseCheckout(boxOfOEISid: Sequence[OEISid], pathRepository_oeisdata: Path) -> Path:
	boxOfOEISidAbsent: tuple[OEISid, ...] = filterEntryAbsent(boxOfOEISid, pathRepository_oeisdata)
	if boxOfOEISidAbsent:
		#ruff: ignore[import-outside-top-level] #=SIN= Import inside a function: `dulwich` is optional.
		from dulwich import diff_tree, index, objectspec, repo

		boxOfRelativePath: tuple[str, ...] = tuple(map(str, makeBoxOfPathFilename(boxOfOEISidAbsent, PurePosixPath())))
		with repo.Repo(str(pathRepository_oeisdata)) as repository, makeStatusBar('Add files to the oeisdata clone') as statusBar:
			boxOfPatterns: list[str] = repository.get_worktree().get_sparse_checkout_patterns()
			boxOfPatternsAbsent: tuple[str, ...] = tuple(filterfalse(boxOfPatterns.__contains__
				, map(str, makeBoxOfPathFilename(boxOfOEISidAbsent, PurePosixPath('/')))))
			repository.get_worktree().set_sparse_checkout_patterns((*boxOfPatterns, *boxOfPatternsAbsent))
			treeID: ObjectID = objectspec.parse_commit(repository, b'HEAD').tree
			boxOfTreeChange: tuple[TreeChange, ...] = tuple(
				diff_tree.tree_changes(repository.object_store, None, treeID, paths=tuple(map(str.encode, boxOfRelativePath))))
			if boxOfTreeChange:
				fetchBlobsAbsent(repository, map(attrgetter('new.sha'), boxOfTreeChange), statusBar)
				index.update_working_tree(repository, None, treeID, iter(boxOfTreeChange)
					, blob_normalizer=repository.get_blob_normalizer(config=repository.get_config_stack(), tree=treeID))
	return pathRepository_oeisdata

def copy_oeisdata(boxOfOEISid: Sequence[OEISid] | None = None, pathRepository_oeisdata: Path | None = None, path_oeisdata: Path | None = None) -> Path:
	if boxOfOEISid is None:
		boxOfOEISid = settingsOEIS.boxOfIDs
	return copyTexts(makeBoxOfPathFilename(boxOfOEISid, PurePosixPath())
		, addSparseCheckout(boxOfOEISid, pathRepository_oeisdata or settingsOEIS.pathRepository_oeisdata), path_oeisdata or settingsOEIS.path_oeisdata)

def fetchBlobsAbsent(repository: Repo, boxOfObjectID: Iterable[ObjectID], statusBar: tqdm[Never]) -> None:
	#ruff: ignore[import-outside-top-level] #=SIN= Import inside a function: `dulwich` is optional.
	from dulwich import client, porcelain, repo

	boxOfObjectIDAbsent: list[ObjectID] = list(filterfalse(repository.object_store.__contains__, boxOfObjectID))

	#=SIN= Unused parameters: `fetch` calls this function with both.
	# ruff: ignore[unused-function-parameter]
	def getObjectIDAbsent(refs: Mapping[Ref, ObjectID], depth: int | None = None) -> list[ObjectID]:
		return boxOfObjectIDAbsent

	if boxOfObjectIDAbsent:
		#=SIN= `MemoryRepo`: a fetch into the partial clone reports its commits, so the server omits the blobs of those commits.
		repositoryMemory: repo.MemoryRepo = repo.MemoryRepo()
		clientGit, path = client.get_transport_and_path(porcelain.get_remote_repo(repository)[1])
		clientGit.fetch(path, repositoryMemory, determine_wants=getObjectIDAbsent, progress=partial(showMessage, statusBar))
		repository.object_store.add_objects(tuple(zip(map(repositoryMemory.object_store.__getitem__, boxOfObjectIDAbsent), repeat(None))))

def pull_oeisdata(pathRepository_oeisdata: Path) -> Path:
	#ruff: ignore[import-outside-top-level] #=SIN= Import inside a function: `dulwich` is optional.
	from dulwich import porcelain, repo

	with repo.Repo(str(pathRepository_oeisdata)) as repository, makeStatusBar('Pull oeisdata') as statusBar:
		#=SIN= Private attribute: `pull` otherwise repacks the partial clone, object by object, and has no parameter to prevent it.
		# ruff: ignore[setattr-with-constant]
		setattr(repository, '_autogc_disabled', True)
		porcelain.pull(repository, errstream=StreamStatus(statusBar))
	return pathRepository_oeisdata

def update_oeisdata(boxOfOEISid: Sequence[OEISid] | None = None, pathRepository_oeisdata: Path | None = None, path_oeisdata: Path | None = None
		, pathTerms: Path | None = None) -> Path:
	pathTerms = pathTerms or settingsOEIS.pathTerms
	if boxOfOEISid is None:
		boxOfOEISid = settingsOEIS.boxOfIDs
	path_oeisdata = copy_oeisdata(boxOfOEISid, pull_oeisdata(pathRepository_oeisdata or settingsOEIS.pathRepository_oeisdata), path_oeisdata)
	consume(map(partial(removeTermsPublished, path_oeisdata=path_oeisdata, pathTerms=pathTerms)
		, tqdm(tuple(filterfalse(filterEntryAbsent(boxOfOEISid, path_oeisdata).__contains__, boxOfOEISid)), desc='Remove published terms', leave=False, unit='sequence')))
	removeDirectoriesEmpty(pathTerms)
	return path_oeisdata

if __name__ == "__main__":
	update_oeisdata()
