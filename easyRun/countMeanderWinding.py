
from __future__ import annotations

from mapFolding.oeis._termsA400429 import writeTriangleRows

if __name__ == '__main__':
	flow = 'rows'
	if flow == 'rows':
		nStop: int = 47
		writeTriangleRows(nStop)
