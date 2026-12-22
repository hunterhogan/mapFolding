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
import socket
import sys

@dataclasses.dataclass
class MapFoldingPackageSettings(PackageSettings):
	"""Store package metadata, concurrency preferences, and sample-data locations.

	(AI generated docstring)

	You can use this class to extend `hunterMakesPy.PackageSettings` with settings required by
	folding computations. Construction resolves package metadata through the inherited initializer
	and derives the bundled sample-data directory.

	Attributes
	----------
	identifierPackageFALLBACK : dataclasses.InitVar[str] = ''
		Constructor-only fallback package identifier; no instance field is retained for this value.
	pathPackage : Path
		Package directory resolved by the inherited initialization when the default path is supplied.
	identifierPackage : str = ''
		Package name resolved by the inherited initialization when a fallback is supplied.
	fileExtension : str = '.py'
		Default extension for package source files.
	concurrencyPackage : str = 'multiprocessing'
		Default backend label for processor-limit resolution.
	pathDataSamples : Path
		Derived directory `pathPackage / 'tests' / 'dataSamples'`. Initialization does not create
		the directory.
	pathDataRoot : Path
		Directory that holds the local copy of each data repository. The default is `C:/data` on
		Hunter's Windows computer and the user-data directory of `identifierPackage` elsewhere.
		Initialization does not create the directory.
	repo_idAlbum : str = 'hunterhogan/mapFoldingAlbums'
		Hugging Face dataset repository of the albums and of the semi-meander permutations.
	pathAlbum : Path
		Local copy of `repo_idAlbum`, shared by the readers and writers of its files. The directory
		is `pathDataRoot` joined with the name of the repository.

	Examples
	--------
	This module constructs the shared settings instance.

		```python
		settingsPackage = MapFoldingPackageSettings('mapFolding')
		```

	"""

	concurrencyPackage: str = 'multiprocessing'
	"""Package identifier for concurrent execution operations."""

	pathDataSamples: Path = dataclasses.field(default_factory=Path)
	"""Locate bundled sample data under `pathPackage / 'tests' / 'dataSamples'`.

	(AI generated docstring)
	"""

	pathDataRoot: Path = dataclasses.field(default_factory=Path)
	"""Directory that holds the local copy of each data repository."""

	repo_idAlbum: str = 'hunterhogan/mapFoldingAlbums'
	"""Hugging Face dataset repository of the albums and of the semi-meander permutations."""
	pathAlbum: Path = dataclasses.field(default_factory=Path)
	"""Local copy of `repo_idAlbum`."""

	def __post_init__(self, identifierPackageFALLBACK: str) -> None:
		"""Finish package initialization from `identifierPackageFALLBACK` and derive the data paths.

		(AI generated docstring)

		This method completes initialization of `MapFoldingPackageSettings`. This method delegates
		package discovery and package-root resolution to the inherited initialization logic using
		`identifierPackageFALLBACK`. This method then sets `pathDataSamples` to
		`pathPackage / 'tests' / 'dataSamples'` so the package can locate bundled sample data. This
		method selects the default `pathDataRoot` if you did not supply one, and derives the local
		copy of each data repository from `pathDataRoot`.

		Parameters
		----------
		identifierPackageFALLBACK : str
			Fallback package identifier used when automatic package discovery cannot resolve the
			package name during initialization.
		"""
		super().__post_init__(identifierPackageFALLBACK)
		if self.pathDataSamples == Path():
			self.pathDataSamples = self.pathPackage / 'tests' / 'dataSamples'
		if self.pathDataRoot == Path():
			if (sys.platform, socket.gethostname()) == ('win32', 'duda'):
				self.pathDataRoot = Path('C:/data')
			else:
				self.pathDataRoot = user_data_path('mapFolding', appauthor=False)
		if self.pathAlbum == Path():
			self.pathAlbum = self.getPathRepository(self.repo_idAlbum)

	def getPathRepository(self, repo_id: str) -> Path:
		"""Locate the local copy of the data repository `repo_id` in `pathDataRoot`.

		(AI generated docstring)
		"""
		return self.pathDataRoot / PurePosixPath(repo_id).name

settingsPackage = MapFoldingPackageSettings('mapFolding')
"""Global package settings."""
