"""Supply the documentation, identifiers, and types that the exported triangle functions use in the receiving package.

(AI generated docstring)

`mapFolding.kitAST.oeis._exportFunctions` copies the triangle functions and their tests into the package that
`defaultOEIS['logicalPath']['export']` names. That package documents the functions for its own users, follows the PEP 8
naming conventions, and has no `mapFolding` types, so these facts belong to the export, not to the source functions.

Contents
--------
Variables
	lookupDocstringsExport
		Docstring in the receiving package of each definition, by its identifier in the source.
	lookupIdentifiersExport
		Identifier in the receiving package of each source identifier that snake case does not translate.
	lookupTypesExport
		Type in the receiving package of each source type that the receiving package lacks.
"""
from __future__ import annotations

from typing import Final

lookupDocstringsExport: Final[dict[str, str]] = {
	'MetadataOEISidTriangle': """Describe the row layout and indexed terms of a b-file.

	(AI generated docstring)
	"""
	, 'getMetadataTriangle': """Get a triangle's layout and indexed b-file terms.

	(AI generated docstring)

	Parameters
	----------
	oeisID : str
		Registered triangle ID, ignoring case and outer spaces.

	Returns
	-------
	metadata : MetadataOEISidTriangle
		Shared layout and terms. If the download fails, the
		terms stay empty and the next lookup tries again.
	"""
	, 'getTriangle': """Group consecutive b-file terms into triangle rows.

	(AI generated docstring)

	Parameters
	----------
	oeisID : str
		Registered triangle ID.

	Returns
	-------
	triangle : dict[int, list[int]]
		Rows up to the first missing index, starting at the
		OEIS offset. The last row can be partial.
	"""
	, 'getTriangleCells': """Index known b-file terms by row and column.

	(AI generated docstring)

	Parameters
	----------
	oeisID : str
		Registered triangle ID.

	Returns
	-------
	cells : dict[tuple[int, int], int]
		Known values keyed by the OEIS coordinates `(n, k)`.
		Gaps in the b-file leave the other keys unchanged.
	"""
	, 'getTriangleDiagonal': """Select a diagonal from the triangle's known rows.

	(AI generated docstring)

	Parameters
	----------
	oeisID : str
		Registered triangle ID.
	次diagonal : int
		Distance from the end of a complete row, starting at 1.

	Returns
	-------
	diagonal : dict[int, int]
		Known cells by row, including the last partial row
		when it contains the selected cell.
	"""
	, 'makeLookupDiagonal': """Select diagonal cells using complete row lengths.

	(AI generated docstring)

	Parameters
	----------
	triangle : Mapping[int, Sequence[int]]
		Complete rows or prefixes keyed by row number.
	次diagonal : int
		Distance from the end of a complete row, starting at 1.
	rowLength : Callable[[int], int]
		Number of cells in a complete row given its number.

	Returns
	-------
	diagonal : dict[int, int]
		Each available cell keyed by its row number.
	"""
	, 'makeTriangle': """Group integers into numbered rows.

	(AI generated docstring)

	Parameters
	----------
	boxOfIntegers : Iterable[int]
		Consecutive terms in row order.
	rowLength : Callable[[int], int]
		Number of cells in a complete row given its number.
	rowStart : int
		First row number.

	Returns
	-------
	triangle : dict[int, list[int]]
		Nonempty rows up to the first empty row.
	"""
	, 'valuesKnown': """Serve `request.param` as `oeisID`'s uncached b-file.

	(AI generated docstring)
	"""
	, 'triangles': """Read OEIS b-files by row, diagonal, or cell.

	(AI generated docstring)

	The first lookup downloads the b-file. Later lookups reuse its terms.

	Contents
	--------
	Functions
		get_metadata_triangle
			Get a triangle's layout and indexed b-file terms.
		get_triangle
			Group consecutive b-file terms into triangle rows.
		get_triangle_cells
			Index known b-file terms by row and column.
		get_triangle_diagonal
			Select a diagonal from the triangle's known rows.
		make_lookup_diagonal
			Select diagonal cells using complete row lengths.
		make_triangle
			Group integers into numbered rows.
	"""
	, 'test_triangles': """Test triangle helpers and lookups with offline b-files.

	(AI generated docstring)

	Contents
	--------
	Functions
		test_get_triangle
			Fill rows from A400429's offset through the first gap.
		test_get_triangle_cells
			Keep cell coordinates across missing b-file indices.
		test_get_triangle_diagonal
			Select A400429's diagonal j from the known cells.
		test_get_triangle_unknown
			Report the unregistered triangle ID in a KeyError.
		test_make_lookup_diagonal
			Select the cell at column `row_length(n) - j`.
		test_make_triangle
			Allow the last row to contain fewer terms.
		values_known
			Serve `request.param` as `oeis_id`'s uncached b-file.
	"""
}
"""Docstring in the receiving package of each definition, by its identifier in the source, and of each exported module, by its
identifier in `defaultOEIS['module']`, in the receiving package's spelling."""

lookupIdentifiersExport: Final[dict[str, str]] = {'MetadataOEISidTriangle': 'TriangleMetadata', 'hasCell吗': 'has_cell', '次diagonal': 'diagonal_index'}
"""Identifier in the receiving package of each source identifier that snake case does not translate."""

lookupTypesExport: Final[dict[str, str]] = {'OEISid': 'str'}
"""Type in the receiving package of each source type that the receiving package lacks."""
