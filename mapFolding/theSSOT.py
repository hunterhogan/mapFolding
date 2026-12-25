"""Access shared package settings and bundled sample-data paths.

(AI generated docstring)

You can use this module to inspect package metadata and the default concurrency backend through
a shared settings instance.

Contents
--------
Classes
	MapFoldingPackageSettings
		Extend package settings with concurrency and sample-data locations.
Shared settings
	settingsPackage
		Access the initialized settings shared by package modules.
"""
from __future__ import annotations

from hunterMakesPy import PackageSettings
from pathlib import Path, PurePosixPath
from platformdirs import user_data_path
import dataclasses

@dataclasses.dataclass
class MapFoldingPackageSettings(PackageSettings):
	"""Store package metadata, concurrency preferences, and sample-data locations.

	(AI generated docstring)

	You can use this class to extend `hunterMakesPy.PackageSettings` with settings required by
	folding computations. Construction resolves package metadata through the inherited initializer
	and derives each data directory that you do not supply. Each entry below is also a parameter of
	the constructor.

	Attributes
	----------
	identifierPackageFALLBACK : dataclasses.InitVar[str] = ''
		Constructor-only fallback package identifier; no instance field is retained for this value.
	pathPackage : Path
		Package directory resolved by the inherited initialization when the default path is supplied.
	identifierPackage : str = ''
		Package name. When you omit `identifierPackage`, the inherited initialization resolves the
		name.
	fileExtension : str
		Default extension for package source files. When you omit `fileExtension`,
		`hunterMakesPy.PackageSettings` selects the extension, which is `'.py'` for mapFolding.
	concurrencyPackage : str = 'multiprocessing'
		Default backend label for processor-limit resolution.
	pathTestsDataSamples : Path
		Directory of the sample data for tests. The default is `pathPackage / 'tests' / 'dataSamples'`.
		Initialization does not create the directory.
	pathTermsComputed : Path
		Directory, in the oeisdata layout, of the terms that the package computes. The default is
		`pathPackage / 'terms'`. Initialization does not create the directory.
	pathDataRoot : Path
		Directory that holds the local copy of each data repository, and `oeisdata`, the clone of
		oeis/oeisdata. The default is the user-data directory of `mapFolding`. To keep the data in
		another place, make that directory a link to it: then every package finds it. The default
		does not depend on `identifierPackage`, so packages that build on mapFolding share one local
		copy. Initialization does not create the directory.
	repositoryDataRoot : str = 'hunterhogan/mapFoldingAlbums'
		Hugging Face dataset repository of the albums and of the semi-meander permutations.
	Z0Z_pathHuggingFace : Path
		Local copy of `repositoryDataRoot`, shared by the readers and writers of its files. The default
		is `getPathRepository(repositoryDataRoot)`.

	Examples
	--------
	This module constructs the shared settings instance.

		```python
		settingsPackage = MapFoldingPackageSettings('mapFolding')
		```

	"""

	concurrencyPackage: str = 'multiprocessing'
	"""Package identifier for concurrent execution operations."""

	pathTestsDataSamples: Path = Path('tests', 'dataSamples')
	"""Locate the testing sample data. A relative path starts at `pathPackage`.

	(AI generated docstring)
	"""

	pathTermsComputed: Path = Path('terms')
	"""Directory, in the oeisdata layout, of the terms that this package computes. A relative path starts at `pathPackage`."""
	pathDataRoot: Path = dataclasses.field(default_factory=Path)
	"""Directory that holds the local copies of each data repository."""

	repositoryDataRoot: str = 'hunterhogan/mapFoldingAlbums'
	"""Hugging Face dataset repository."""
	Z0Z_pathHuggingFace: Path = dataclasses.field(default_factory=Path)
	"""Local copy of `repositoryDataRoot`."""

	def __post_init__(self, identifierPackageFALLBACK: str) -> None:
		"""Finish package initialization from `identifierPackageFALLBACK` and derive the data paths.

		(AI generated docstring)

		This method completes initialization of `MapFoldingPackageSettings`. This method delegates
		package discovery and package-root resolution to the inherited initialization logic using
		`identifierPackageFALLBACK`. This method then selects a default for each of
		`pathTestsDataSamples`, `pathTermsComputed`, `pathDataRoot`, and `Z0Z_pathHuggingFace` that you
		did not supply. The first two are directories in `pathPackage`, so the package can locate its
		bundled files. The default `Z0Z_pathHuggingFace` is a directory in `pathDataRoot`.

		Parameters
		----------
		identifierPackageFALLBACK : str
			Identifier that `hunterMakesPy.PackageSettings` uses to resolve the package name when you
			do not supply `identifierPackage`.
		"""
		super().__post_init__(identifierPackageFALLBACK)
		self.pathTestsDataSamples = self.pathPackage / self.pathTestsDataSamples
		self.pathTermsComputed = self.pathPackage / self.pathTermsComputed
		if self.pathDataRoot == Path():
			self.pathDataRoot = user_data_path('mapFolding', appauthor=False)
		if self.Z0Z_pathHuggingFace == Path():
			self.Z0Z_pathHuggingFace = self.getPathRepository(self.repositoryDataRoot)

	def getPathRepository(self, repo_id: str) -> Path:
		"""Locate the local copy of the data repository `repo_id` in `pathDataRoot`.

		(AI generated docstring)

		You can use this method to get the same directory for a data repository wherever you read or
		write its files. The method does not create the directory.

		Parameters
		----------
		repo_id : str
			Dataset repository in the form `'owner/name'`.

		Returns
		-------
		pathRepository : Path
			`pathDataRoot` joined with the name of the repository, without the owner. Repositories
			that have the same name and different owners therefore share one directory.
		"""
		return self.pathDataRoot / PurePosixPath(repo_id).name

settingsPackage = MapFoldingPackageSettings('mapFolding', pathTermsComputed=Path('oeis', 'terms'))
"""Global package settings."""
