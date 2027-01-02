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
from pathlib import Path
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
		Directory that holds `oeisdata`, the clone of oeis/oeisdata. The default is the user-data
		directory of `mapFolding`, independent of `identifierPackage`, so packages that build on
		mapFolding share the clone. Initialization does not create the directory. Hugging Face
		datasets use their own storage and are not kept here.
	repositoryDataRoot : str = 'hunterhogan/mapFolding'
		Hugging Face folding dataset. Each map is a configuration named by
		`mapFolding.beDRY.makeIdentifierMap`, and its cumulative parts are splits named by
		`mapFolding.theTypes.形PartFoldings`.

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
	"""Locate the directory holding the shared oeisdata clone.

	(AI generated docstring)
	"""

	repositoryDataRoot: str = 'hunterhogan/mapFolding'
	"""Hugging Face dataset repository."""

	def __post_init__(self, identifierPackageFALLBACK: str) -> None:
		"""Finish package initialization from `identifierPackageFALLBACK` and derive the data paths.

		(AI generated docstring)

		This method completes initialization of `MapFoldingPackageSettings`. This method delegates
		package discovery and package-root resolution to the inherited initialization logic using
		`identifierPackageFALLBACK`. This method then selects a default for each of
		`pathTestsDataSamples`, `pathTermsComputed`, and `pathDataRoot`. Relative sample and term
		paths start at `pathPackage`; absolute paths are preserved. An unspecified `pathDataRoot`
		uses the shared user-data directory for the oeisdata clone. Dataset storage is managed by
		`datasets` and `huggingface_hub`.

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

settingsPackage = MapFoldingPackageSettings('mapFolding', pathTermsComputed=Path('oeis', 'terms'))
"""Global package settings."""
