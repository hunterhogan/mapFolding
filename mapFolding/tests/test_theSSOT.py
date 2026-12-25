"""Paths and data repositories of a package that builds on `mapFolding.theSSOT.MapFoldingPackageSettings`.

(AI generated docstring)
"""
from __future__ import annotations

from mapFolding.tests import assertEqualTo
from mapFolding.theSSOT import MapFoldingPackageSettings, settingsPackage
from operator import attrgetter
from pathlib import Path
from typing import Any, TYPE_CHECKING
import pytest

if TYPE_CHECKING:
	from collections.abc import Mapping

@pytest.mark.parametrize('settings, expected', (
	pytest.param({}, (Path('north/tests/dataSamples'), Path('north/terms'), Path('south/mapFoldingAlbums')), id='defaults')
	, pytest.param({'pathTermsComputed': Path('oeis', 'terms')}
		, (Path('north/tests/dataSamples'), Path('north/oeis/terms'), Path('south/mapFoldingAlbums')), id='pathTermsComputed')
	, pytest.param({'pathTestsDataSamples': Path('samples')}
		, (Path('north/samples'), Path('north/terms'), Path('south/mapFoldingAlbums')), id='pathTestsDataSamples')
	, pytest.param({'pathTermsComputed': Path('/south/terms'), 'pathTestsDataSamples': Path('/south/samples')}
		, (Path('/south/samples'), Path('/south/terms'), Path('south/mapFoldingAlbums')), id='pathsAbsolute')
	, pytest.param({'repositoryDataRoot': 'chicken/soup'}
		, (Path('north/tests/dataSamples'), Path('north/terms'), Path('south/soup')), id='repositoryDataRoot')
	, pytest.param({'repositoryDataRoot': 'chicken/soup', 'Z0Z_pathHuggingFace': Path('east')}
		, (Path('north/tests/dataSamples'), Path('north/terms'), Path('east')), id='Z0Z_pathHuggingFace')
))
def test_MapFoldingPackageSettings(settings: Mapping[str, Any], expected: tuple[Path, Path, Path]) -> None:
	"""The package is in `north`, and the data root is `south`."""
	assertEqualTo(attrgetter('pathTestsDataSamples', 'pathTermsComputed', 'Z0Z_pathHuggingFace')(
			MapFoldingPackageSettings(identifierPackage='chicken', pathPackage=Path('north'), pathDataRoot=Path('south'), **settings))
		, expected, MapFoldingPackageSettings.__name__, **settings)

@pytest.mark.parametrize('identifierPackage', ('chicken', 'mapFolding'))
def test_MapFoldingPackageSettingsDataRoot(identifierPackage: str) -> None:
	"""Packages that build on mapFolding share one data root, so its default does not depend on the package."""
	settings: MapFoldingPackageSettings = MapFoldingPackageSettings(identifierPackage=identifierPackage, pathPackage=Path('north'))
	assertEqualTo(settings.pathDataRoot, settingsPackage.pathDataRoot, MapFoldingPackageSettings.__name__, identifierPackage)
	assertEqualTo(settings.pathDataRoot.name, 'mapFolding', MapFoldingPackageSettings.__name__, identifierPackage)

@pytest.mark.parametrize('identifierPath', ('pathTestsDataSamples', 'pathTermsComputed'))
def test_settingsPackage(identifierPath: str) -> None:
	"""The distribution includes both directories."""
	assert attrgetter(identifierPath)(settingsPackage).is_dir() is True

@pytest.mark.parametrize('repo_id, expected', (
	pytest.param('chicken/soup', Path('south/soup'), id='chickenSoup')
	, pytest.param('duck/soup', Path('south/soup'), id='duckSoup')
	, pytest.param('chicken/noodles.dry', Path('south/noodles.dry'), id='nameWithDot')
))
def test_getPathRepository(repo_id: str, expected: Path) -> None:
	assertEqualTo(MapFoldingPackageSettings(identifierPackage='chicken', pathPackage=Path('north'), pathDataRoot=Path('south')).getPathRepository(repo_id)
		, expected, MapFoldingPackageSettings.getPathRepository.__name__, repo_id)
