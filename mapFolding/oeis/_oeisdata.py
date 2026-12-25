"""Update the snapshot of OEIS in the package from a local clone of oeis/oeisdata.

(AI generated docstring)

`update_oeisdata` does the complete update: it pulls the clone, copies the files of the registered sequences to the snapshot, and
removes the published terms from the computed terms.

The clone is partial and has a sparse checkout: it has the names of more than 687,000 files, but the contents of only a few. Other
projects share it. Therefore, the functions change it only with operations of `dulwich`, and avoid the operations that read
every file.
"""
from __future__ import annotations

from dulwich import client, diff_tree, index, objectspec, porcelain, repo
from functools import partial
from io import RawIOBase
from itertools import filterfalse, repeat
from mapFolding.kitFilesystem import copyTexts, removeDirectoriesEmpty
from mapFolding.oeis import settingsOEIS
from mapFolding.oeis._kitFilesystem import filterEntryAbsent, makeBoxOfPathFilename, removeTermsPublished
from mapFolding.theSSOT import settingsPackage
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
	"""I use this class to show the messages of `dulwich` in a status bar instead of the terminal.

	(AI generated docstring)
	"""
	def __init__(self, statusBar: tqdm[Never]) -> None:
		super().__init__()
		self.statusBar: tqdm[Never] = statusBar

	@override
	def write(self, b: Buffer, /) -> int:
		"""Show the message `b`, and return the number of its bytes, as a stream must.

		(AI generated docstring)
		"""
		showMessage(self.statusBar, bytes(b))
		return memoryview(b).nbytes

def makeStatusBar(desc: str) -> tqdm[Never]:
	"""I use this function to show an operation that has no known length: the description, the time, and the last message.

	(AI generated docstring)
	"""
	return tqdm(desc=desc, leave=False, bar_format='{desc} {elapsed}{postfix}')

def showMessage(statusBar: tqdm[Never], message: bytes) -> None:
	"""I use this function to replace the message at the end of the status bar.

	(AI generated docstring)
	"""
	statusBar.set_postfix_str(message.decode(errors='replace').strip())

def addSparseCheckout(boxOfOEISid: Sequence[OEISid], pathRepository_oeisdata: Path) -> Path:
	"""I use this function to add the files of new sequences to the clone.

	(AI generated docstring)

	If the clone has the entry of each sequence, the function changes nothing and does not use the network. Otherwise, it adds the entry
	and the b-file of each absent sequence to the patterns of the sparse checkout, fetches their contents, and writes the files.

	Why the Function Does Not Call `porcelain.sparse_checkout`
	----------------------------------------------------------
	That operation compares each pattern with each of the more than 687,000 paths, which takes more than an hour. It also writes the
	configuration of the clone.

	Returns
	-------
	pathRepository_oeisdata : Path
		The supplied path of the clone.
	"""
	boxOfOEISidAbsent: tuple[OEISid, ...] = filterEntryAbsent(boxOfOEISid, pathRepository_oeisdata)
	if boxOfOEISidAbsent:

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
	"""I use this function to copy the files of sequences from the clone to the snapshot, without a pull.

	(AI generated docstring)

	Parameters
	----------
	boxOfOEISid : Sequence[OEISid] = `settingsOEIS.boxOfIDs`
		Sequences to copy. The function first adds them to the clone if they are absent.
	pathRepository_oeisdata : Path = `settingsOEIS.pathRepository_oeisdata`
		Local clone of oeis/oeisdata.
	path_oeisdata : Path = `settingsOEIS.path_oeisdata`
		Destination, in the layout of oeisdata.

	Returns
	-------
	path_oeisdata : Path
		The destination.
	"""
	if boxOfOEISid is None:
		boxOfOEISid = settingsOEIS.boxOfIDs
	return copyTexts(makeBoxOfPathFilename(boxOfOEISid, PurePosixPath())
		, addSparseCheckout(boxOfOEISid, pathRepository_oeisdata or settingsOEIS.pathRepository_oeisdata), path_oeisdata or settingsOEIS.path_oeisdata)

def fetchBlobsAbsent(repository: Repo, boxOfObjectID: Iterable[ObjectID], statusBar: tqdm[Never]) -> None:
	"""I use this function to add the contents of files to the partial clone.

	(AI generated docstring)

	The fetch goes to a repository in memory, and then the function adds the objects to `repository`. A fetch directly into the clone
	does not work: the clone reports that it has the commits, so the server does not send their contents.
	"""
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
	"""I use this function to pull the clone without the garbage collection of `dulwich`.

	(AI generated docstring)

	At the end of a pull, the garbage collection repacks the partial clone object by object, and appears to hang.

	Returns
	-------
	pathRepository_oeisdata : Path
		The supplied path of the clone.
	"""
	with repo.Repo(str(pathRepository_oeisdata)) as repository, makeStatusBar('Pull oeisdata') as statusBar:
		#=SIN= Private attribute: `pull` otherwise repacks the partial clone, object by object, and has no parameter to prevent it.
		# ruff: ignore[setattr-with-constant]
		setattr(repository, '_autogc_disabled', True)
		porcelain.pull(repository, errstream=StreamStatus(statusBar))
	return pathRepository_oeisdata

def update_oeisdata(boxOfOEISid: Sequence[OEISid] | None = None, pathRepository_oeisdata: Path | None = None, path_oeisdata: Path | None = None
		, pathTerms: Path | None = None) -> Path:
	"""Update the published terms in the package from oeis/oeisdata.

	(AI generated docstring)

	You can use this function to get the newest terms of the registered sequences, and to add a sequence after you add its OEIS ID to
	`settingsOEIS.boxOfIDs`. The function pulls the local clone, copies the files of the sequences to the snapshot, and removes from
	the computed terms each term that the snapshot now has. It needs the network and an existing clone.

	Parameters
	----------
	boxOfOEISid : Sequence[OEISid] = `settingsOEIS.boxOfIDs`
		Sequences to update.
	pathRepository_oeisdata : Path = `settingsOEIS.pathRepository_oeisdata`
		Local clone of oeis/oeisdata.
	path_oeisdata : Path = `settingsOEIS.path_oeisdata`
		Snapshot to update, in the layout of oeisdata.
	pathTerms : Path = `settingsPackage.pathTermsComputed`
		Directory of the computed terms from which to remove the published terms.

	Returns
	-------
	path_oeisdata : Path
		The updated snapshot.

	Known Values
	------------
	The function changes files. It does not change the known values that this process already read: the next process reads the new files.
	"""
	pathTerms = pathTerms or settingsPackage.pathTermsComputed
	if boxOfOEISid is None:
		boxOfOEISid = settingsOEIS.boxOfIDs
	path_oeisdata = copy_oeisdata(boxOfOEISid, pull_oeisdata(pathRepository_oeisdata or settingsOEIS.pathRepository_oeisdata), path_oeisdata)
	consume(map(partial(removeTermsPublished, path_oeisdata=path_oeisdata, pathTerms=pathTerms)
		, tqdm(tuple(filterfalse(filterEntryAbsent(boxOfOEISid, path_oeisdata).__contains__, boxOfOEISid)), desc='Remove published terms', leave=False, unit='sequence')))
	removeDirectoriesEmpty(pathTerms)
	return path_oeisdata

if __name__ == "__main__":
	update_oeisdata()
