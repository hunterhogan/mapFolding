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
	from mapFolding.theTypes import 形ArrayTotalLeaves2D, 形PartFoldings

if __name__ == '__main__':
	boxOfMapShape: tuple[tuple[int, ...], ...] = (
		(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (1, 9), (1, 10), (1, 11), (1, 12), (1, 13), (1, 14), (1, 15), (1, 16), (1, 17), (1, 18)
		, (2,), (2, 2), (2, 2, 2), (2, 2, 2, 2), (2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2)
		, (2, 3), (2, 4), (2, 5), (2, 6), (2, 7), (2, 8)
		, (3, 3), (3, 4), (3, 5), (4, 4), (3, 3, 3)
	)
	CPUlimit: ConcurrencyLimit = -2
	lookupPartLast: dict[tuple[int, ...], 形PartFoldings] = {
		(1, 17): 'leafOriginFirst'
		, (1, 18): 'leafOriginFirst'
		, (2, 2, 2, 2, 2, 2): 'leafOriginFirst'
		, (3, 3, 3): 'leafOriginFirst'
	}

	auth_check(settingsPackage.repositoryDataRoot, repo_type='dataset', write=True)

	for mapShape in boxOfMapShape:
		identifierMap: str = makeIdentifierMap(mapShape)
		foldings: 形ArrayTotalLeaves2D = insertion.doTheNeedful(mapShape, CPUlimit)
		partsFoldings = DatasetDict(valmap(Dataset, dict(makePartsFoldings(foldings, mapShape, lookupPartLast.get(mapShape, 'everyFolding')))).items())
		partsFoldings.save_to_disk(getPathRootJobDEFAULT() / identifierMap)
		print(partsFoldings.push_to_hub(settingsPackage.repositoryDataRoot, identifierMap))
