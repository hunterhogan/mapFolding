"""Settings of the `mapFolding.oeis` package.

(AI generated docstring)

`settingsOEIS` is the registry of the sequences, and it locates their data. `mapFolding.theSSOT.settingsPackage` has the settings
that the package shares with other packages, such as the directory of the computed terms.
"""
from __future__ import annotations

from functools import partial
from hunterMakesPy import PackageSettings
from mapFolding.theSSOT import settingsPackage
from pathlib import Path
from sympy import S, Symbol
from sympy.core.function import UndefinedFunction
from typing import TYPE_CHECKING
import dataclasses

if TYPE_CHECKING:
	from mapFolding.oeis import OEISid
	from sympy import Set
	from sympy.core.function import AppliedUndef
	from typing import LiteralString

# IMPROVEMENT Dynamic, but authoritative, discovery of OEIS IDs implemented in mapFolding.
# IMPROVEMENT Dynamic, but authoritative, discovery of valid parameter values for `f` and `flow`: including for testing.

# IMPROVEMENT This is a good first draft, but it needs refining.

@dataclasses.dataclass
class PackageSettingsOEIS(PackageSettings):
	"""Store the registered sequences, the location of their data, and their symbols.

	(AI generated docstring)

	You can use `settingsOEIS`, the shared instance of this class, to list the sequences that the package implements. To add a sequence,
	add its OEIS ID to `boxOfIDs`.

	Attributes
	----------
	pathRepository_oeisdata : Path
		Local clone of oeis/oeisdata. The default is `oeisdata` in `settingsPackage.pathDataRoot`.
	path_oeisdata : Path
		Snapshot of the registered sequences in the package.
	boxOfPathsTerms : tuple[Path, ...]
		Directories of computed terms to read, in addition to the destination.
	boxOfIDsMapFolding : tuple[LiteralString, ...]
		Sequences of multidimensional maps.
	boxOfIDsCounting : tuple[LiteralString, ...]
		Sequences that a counting algorithm computes.
	boxOfIDs : tuple[LiteralString, ...]
		Every registered sequence.
	n, k : Symbol
		Index symbols of the relations. For a triangle, `n` is the row and `k` is the column.
	domain : Set
		Default domain of a relation: the nonnegative integers.
	lookupSymbolic : dict[OEISid, type[AppliedUndef]]
		OEIS IDs mapped to the undefined SymPy functions that represent the sequences in the relations.
	lookupOEISid : dict[type[AppliedUndef], OEISid]
		The inverse of `lookupSymbolic`.
	"""
	pathRepository_oeisdata: Path = dataclasses.field(default_factory=Path)
	"""Local clone, which other projects share, of https://github.com/oeis/oeisdata: sequence entries in `seq/`, and supporting files, such as b-files, in `files/`.

	`mapFolding` pulls this clone, adds the paths of `boxOfIDs` that it lacks to its sparse checkout, and copies files from it. Nothing else in `mapFolding` changes it."""
	path_oeisdata: Path = dataclasses.field(init=False)
	"""Copy, in the oeisdata directory layout, of the files of `pathRepository_oeisdata` for `boxOfIDs`, distributed with the package."""
	boxOfPathsTerms: tuple[Path, ...] = dataclasses.field(init=False)
	"""Directories of computed terms to read, in addition to `settingsPackage.pathTermsComputed`, the destination. The initial value is the
	directory in the package, so `configureStorage` can change the destination and these terms remain available."""

	boxOfIDsMapFolding: tuple[LiteralString, ...] = ('A000136', 'A001415', 'A001416', 'A001417', 'A195646', 'A001418')
	"""OEIS IDs of multidimensional map-folding algorithms."""
	boxOfIDsCounting: tuple[LiteralString, ...] = dataclasses.field(init=False)
	"""OEIS IDs of counting algorithms: map folding, meanders, and symmetric folding."""
	boxOfIDs: tuple[LiteralString, ...] = dataclasses.field(init=False)
	"""Every implemented OEIS ID."""

	n: Symbol = dataclasses.field(default_factory=partial(Symbol, 'n', integer=True, nonnegative=True))
	k: Symbol = dataclasses.field(default_factory=partial(Symbol, 'k', integer=True, nonnegative=True))
	domain: Set = S.Naturals0
	lookupSymbolic: dict[OEISid, type[AppliedUndef]] = dataclasses.field(init=False)
	lookupOEISid: dict[type[AppliedUndef], OEISid] = dataclasses.field(init=False)

	def __post_init__(self, identifierPackageFALLBACK: str) -> None:
		"""Derive the locations, the registry, and the symbolic functions that depend on other settings.

		(AI generated docstring)
		"""
		super().__post_init__(identifierPackageFALLBACK)
		if self.pathRepository_oeisdata == Path():
			self.pathRepository_oeisdata = settingsPackage.pathDataRoot / 'oeisdata'
		self.path_oeisdata = self.pathPackage / 'oeisdata'
		self.boxOfPathsTerms = (settingsPackage.pathTermsComputed,)
		self.boxOfIDsCounting = (*self.boxOfIDsMapFolding, 'A000682', 'A005316', 'A007822', 'A223096')
		self.boxOfIDs = (*self.boxOfIDsMapFolding
			, 'A000108', 'A000560', 'A000682', 'A001010', 'A001011', 'A001246', 'A001263', 'A001405', 'A002057', 'A002415', 'A002694'
			, 'A005315', 'A005316', 'A006657', 'A006658', 'A006659', 'A006660', 'A006661', 'A006662', 'A007746', 'A007822', 'A008828'
			, 'A014137', 'A014140', 'A045445', 'A053121', 'A060206', 'A060972', 'A076876'
			, 'A077014', 'A077054', 'A077055', 'A077056', 'A077460', 'A078591', 'A078592', 'A085973', 'A086441', 'A107321'
			, 'A204352', 'A208357', 'A217310', 'A217318', 'A223093', 'A223094', 'A223095', 'A223096'
			, 'A227167', 'A259689', 'A259698', 'A259700', 'A259701', 'A259702', 'A259703', 'A259974', 'A260785', 'A276051', 'A287548'
			, 'A301620', 'A322507', 'A331499', 'A333971', 'A334615', 'A337581', 'A339179', 'A346757', 'A354387', 'A380367', 'A380369', 'A385239', 'A395719'
			, 'A400429', 'A400630', 'A400631', 'A400632', 'A400633', 'A400634', 'A400635', 'A400636', 'A400637', 'A400638'
			, 'A401693', 'A401694'
			, 'A000105', 'A001168', 'A001411', 'A002931', 'A003763', 'A004148', 'A006663', 'A008980', 'A008989', 'A068253', 'A077451', 'A078099', 'A096969', 'A118273', 'A121789', 'A216040', 'A224273', 'A245772', 'A300901', 'A301940', 'A304932', 'A343358',
		)
		self.lookupSymbolic = dict(zip(self.boxOfIDs
			, map(partial(UndefinedFunction, integer=True, nonnegative=True), self.boxOfIDs), strict=True)
		)
		self.lookupOEISid = dict(zip(self.lookupSymbolic.values(), self.lookupSymbolic, strict=True))

settingsOEIS: PackageSettingsOEIS = PackageSettingsOEIS(identifierPackage='mapFolding.oeis', pathPackage=settingsPackage.pathPackage / 'oeis')
