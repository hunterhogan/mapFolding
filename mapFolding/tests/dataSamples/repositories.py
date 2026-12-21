"""Files of a Git repository laid out as oeisdata, keyed by the path of each file relative to the root of the repository.

(AI generated docstring)
"""
from __future__ import annotations

lookupFilesOEISdataCloned: dict[str, str] = {
	'seq/A000/A000136.seq': '%I A000136 #13\n%S A000136 1,2,6,16,50,144,462,1392,4536\n',
	'seq/A001/A001415.seq': '%I A001415 #21\n%S A001415 1,2,8,60,320,1980,10512\n',
}
"""Files that the first commit holds as text."""

lookupFilesOEISdataLFS: dict[str, str] = {
	'files/A001/b001415.txt': '0 1\n1 2\n2 8\n3 60\n4 320\n5 1980\n6 10512\n',
}
"""Files that the first commit holds as Git LFS pointers."""

lookupFilesOEISdataLatest: dict[str, str] = {
	'seq/A000/A000136.seq': '%I A000136 #34\n%S A000136 1,2,6,16,50,144,462,1392,4536,14060,46310\n',
	'seq/A005/A005316.seq': '%I A005316 #55\n%S A005316 1,1,1,2,3,8,14,42,81,262\n',
}
"""Files that the second commit adds or replaces."""
