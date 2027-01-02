"""Samples shared by the mapFolding tests, and facts about them, named by what they hold.

- albums.py: Every folding of small strips of stamps and meander systems
- callables.py: Callables whose behavior a contract observes
- maps.py: Maps with a known number of foldings, for the tests of each counting algorithm
- oeis.py: Static values of the stored OEIS b-files, written by `mapFolding.kitAST.oeis.makeModules.makeModulesOEIS`
- sourcesPython.py: Python source texts for the syntax transformations of `mapFolding.kitAST`
- states.py: Computation states that observe an algorithm
- triangles.py: Triangles of integers, and a sequence that forms a triangle
- README.md and p{mapShape}/: Foldings of some maps, with the layout of the dataset `settingsPackage.repositoryDataRoot`, so
	`datasets.load_dataset` reads this directory. `mapFolding.tests.createDataSamples.copyAlbums` downloads them.

Each test module holds its own parametrization. Consumers do not mutate any object here.
"""
