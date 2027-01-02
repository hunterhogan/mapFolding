from __future__ import annotations

from datasets import Dataset, DatasetDict
from huggingface_hub import auth_check
from humpyToolz import valmap
from mapFolding.algorithms import insertion
from mapFolding.beDRY import makeIdentifierMap
from mapFolding.dataStructures import makePartsFoldings
from mapFolding.kitFilesystem import getPathRootJobDEFAULT
from mapFolding.theSSOT import settingsPackage
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit
	from mapFolding.theTypes import 形Array2Duint8, 形PartFoldings

if __name__ == '__main__':
	boxOfMapShape: tuple[tuple[int, ...], ...] = ((2, 3),)
	CPUlimit: ConcurrencyLimit = -2
	partLast: 形PartFoldings = 'everyFolding'

	auth_check(settingsPackage.repositoryDataRoot, repo_type='dataset', write=True)

	for mapShape in boxOfMapShape:
		identifierMap: str = makeIdentifierMap(mapShape)
		foldings: 形Array2Duint8 = insertion.doTheNeedful(mapShape, CPUlimit)
		partsFoldings = DatasetDict(valmap(Dataset, dict(makePartsFoldings(foldings, mapShape, partLast))).items())
		partsFoldings.save_to_disk(getPathRootJobDEFAULT() / identifierMap)
		print(partsFoldings.push_to_hub(settingsPackage.repositoryDataRoot, identifierMap))
