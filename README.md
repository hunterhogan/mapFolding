<!-- path-sync copy -n hunterhogan -->
# mapFolding

`mapFolding` is a typed Python research package for exact enumeration of map foldings, stamp foldings, semi-meanders, and meanders. It provides counting algorithms, access to their computation states, and tools for transforming readable algorithm source into specialized implementations.

<!-- === DO_NOT_EDIT: path-sync badges === -->
[![PyPI version](https://img.shields.io/pypi/v/mapFolding)](https://pypi.org/project/mapFolding/)
[![Python requirement](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fhunterhogan%2FmapFolding%2Fmain%2Fpyproject.toml&logo=python)](https://github.com/hunterhogan/mapFolding/blob/main/pyproject.toml)
[![PyPI development status](https://img.shields.io/pypi/status/mapFolding)](https://pypi.org/project/mapFolding/)
[![PyPI typing classification](https://img.shields.io/pypi/types/mapFolding)](https://pypi.org/project/mapFolding/)
<!-- === OK_EDIT: path-sync badges === -->

A map-folding problem asks how many ways the labeled panels of a map can be stacked while preserving their connections. A strip of stamps is the one-dimensional case. Related meander problems count configurations of non-self-intersecting curves crossing a line or ray.

## Research results

I use `mapFolding` to compute new sequence terms and develop exact relationships between folding and meander problems.

[![OEIS A001415](https://img.shields.io/badge/OEIS-A001415-245D99)](https://oeis.org/A001415)
[![OEIS A000682](https://img.shields.io/badge/OEIS-A000682-245D99)](https://oeis.org/A000682)

- 2 × n maps: I computed the folding counts for `2 × 19` and `2 × 20` stamp strips, extending [OEIS A001415](https://oeis.org/A001415). OEIS published the terms in 2025 March.
- Semi-meanders: I extended the semi-meander sequence [OEIS A000682](https://oeis.org/A000682) from `n = 45` through `n = 49` and added many formulas relating it to stamp foldings, meanders, and other sequences. The package's [`byFormula.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/oeis/byFormula.py) implements exact sequence relationships for further computation and comparison.

## Research with mapFolding

You can use the package to calculate sequence terms, dissect an algorithm's state, develop a different counting method, or study the effects of source transformations. The main routes through the code are:

| Work                                 | Where to begin                                                                                                                                                                                                                                                 |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Count foldings or meanders           | [`basecamp.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/basecamp.py) selects an algorithm and prepares its state.                                                                                                                       |
| Work with integer sequences          | [`oeis/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/oeis/) provides sequence dispatch, exact formula relationships, metadata, known values, and triangle utilities.                                                                       |
| Inspect or change a computation      | [`dataBaskets.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/dataBaskets.py) describes the state containers; [`algorithms/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/algorithms/) contains source implementations. |
| Transform or specialize an algorithm | [`kitAST/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/kitAST/) generates variants and jobs, with derived implementations in [`synthesized/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/synthesized/).                |
| Explore a different search strategy  | [`algorithms/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/algorithms/) contains insertion, transfer-matrix, and permutation algorithms.                                                                                                   |
| Validate a new implementation        | [`tests/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/tests/) compares implementations with known sequence values; [another package can use its fixtures](#test-your-own-algorithms-with-the-mapfolding-tests).                            |

The module, function, and class docstrings explain parameters, state layouts, mathematical relationships, and implementation details. Use them when choosing an experiment or following a computation through the package.

## Counting and sequence access

The main counting functions are in `mapFolding.basecamp`; sequence functions are in `mapFolding.oeis`.

| Task                                                   | Interface                            | Result                                              |
| ------------------------------------------------------ | ------------------------------------ | --------------------------------------------------- |
| Count foldings for supplied dimensions                 | `countFolds(mapShape, ...)`          | Integer count                                       |
| Count rotationally symmetric stamp foldings            | `countFoldsSymmetric(mapShape, ...)` | Integer count                                       |
| Count semi-meanders, open meanders, or closed meanders | `countMeanders(kind, n, ...)`        | Completed `StateMeanders`                           |
| Calculate a supported OEIS term                        | `oeisIDfor_n(oeisID, n, ...)`        | Integer value of `a(n)`                             |
| Convert a folding-sequence index to dimensions         | `makeMapShape(oeisID, n)`            | Dimension tuple                                     |
| Retrieve known sequence values                         | `getValuesKnown(oeisID)`             | Dictionary of indices and values                    |
| Inspect sequence metadata                              | `getMetadata(oeisID)`                | Description, offset, known values, and row settings |

For example, `(2, 6)` describes a `2 × 6` map, and `(2, 2, 2)` describes a three-dimensional map with eight panels. Dimensions count panels along each axis.

### Map dimensions and OEIS indices

| Sequence                            | Problem                                                  | `mapShape` at index `n` |
| ----------------------------------- | -------------------------------------------------------- | ----------------------- |
| [A000136](https://oeis.org/A000136) | Strip of `n` labeled stamps                              | `(1, n)`                |
| [A001415](https://oeis.org/A001415) | `2 × n` strip                                            | `(2, n)`                |
| [A001416](https://oeis.org/A001416) | `3 × n` strip                                            | `(3, n)`                |
| [A001417](https://oeis.org/A001417) | `n`-dimensional map with every dimension of length two   | `(2,) * n`              |
| [A195646](https://oeis.org/A195646) | `n`-dimensional map with every dimension of length three | `(3,) * n`              |
| [A001418](https://oeis.org/A001418) | `n × n` sheet                                            | `(n, n)`                |
| [A007822](https://oeis.org/A007822) | Symmetric foldings of `2n + 1` stamps                    | `(1, 2 * n)`            |

For A007822, `countFoldsSymmetric` uses an even-length computational strip to count the symmetric foldings of the odd-length strip in the sequence description. `makeMapShape` supplies that computational shape.

`countFoldsSymmetric` has flows with different speeds. For example, this call counts the symmetric foldings of 35 stamps in less than a second and returns 49,005,732.

```python
from mapFolding.basecamp import countFoldsSymmetric

countFoldsSymmetric((1, 34), 'matrixAxisStripOrbit')
```

| `flow`                      | Method                                                                     | Maps                                 |
| --------------------------- | -------------------------------------------------------------------------- | ------------------------------------ |
| `algorithm`                 | Make every folding, then test it for symmetry                              | All                                  |
| `prune`                     | Test each inserted leaf, and discard a folding as soon as it is asymmetric | All                                  |
| `pruneTheorem2Numba`        | `prune` for one of two groups of equal size, compiled with Numba           | Strips with an even number of leaves |
| `matrixAxisStripOrbit`      | Count the halves of symmetric meanders with a transfer matrix              | Strips with an even number of leaves |
| `matrixAxisStripOrbitNumba` | `matrixAxisStripOrbit`, compiled with Numba and divided among CPU cores    | Strips with an even number of leaves |

The docstring of `countFoldsSymmetric` describes the other flows. [`foldsSymmetric.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/algorithms/foldsSymmetric.py) explains, with an example, why pruning does not lose a symmetric folding.

### Meanders and computation state

[![OEIS A005316](https://img.shields.io/badge/OEIS-A005316-245D99)](https://oeis.org/A005316)
[![OEIS A005315](https://img.shields.io/badge/OEIS-A005315-245D99)](https://oeis.org/A005315)

`countMeanders('semi', n)` computes [A000682](https://oeis.org/A000682), and `countMeanders('meanders', n)` computes the open-meander sequence [A005316](https://oeis.org/A005316). The `'closed'` selector computes [A005315](https://oeis.org/A005315) using the corresponding odd-index open-meander term.

The returned state retains the boundary position and transfer counts for inspection. Read the
completed count from its `totalMeanders` property:

```python
state.totalMeanders
```

`totalMeanders` sums the active lookup counts and `countAddend`, which retains completed
contributions removed by pruning. The property reflects the current state; before counting finishes,
its value represents intermediate counts rather than the final sequence term.

You can also supply an existing `StateMeanders` through the `state` argument to continue that computation. See the state and counting-function docstrings for the relevant fields and behavior.

### Sequence formulas and reference data

`oeisIDfor_n` dispatches to a folding, symmetric-folding, or meander algorithm, or derives the value by chaining the exact relations in [`oeis/_symbolicRelations.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/oeis/_symbolicRelations.py). Its `f` argument names the sequences from which to compute the value, such as `'A000682 and A005316'`. [`oeis/byFormula.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/oeis/byFormula.py), generated from the same relations, has one documented function for each sequence.

Shared arithmetic in [`beDRY.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/beDRY.py)
provides Python-integer Catalan numbers through `catalan(n)` and a lazy Catalan basis through
`工boxOfBasisCatalan(start, stop, step)`, with the same index bounds as `range`. `dotProduct` sums
pairwise integer products up to the shorter input's length by default; `strict=True` requires equal
input lengths. `dotProductCatalan` accepts the same keyword-only `strict=False` parameter and pairs
multipliers with Catalan numbers in decreasing index order, beginning at `ordinal + shift`; a negative `shift`
shortens the non-strict sum as described in its docstring.

The `getOEISids` console command lists registered sequences and usage examples. The registry also includes related sequences used as reference data; consult `oeisIDfor_n` and `byFormula` for computation support. The `OEIS_for_n` command evaluates a supported term from its sequence identifier and index.

When you import `mapFolding.oeis`, it reads OEIS entries and b-files from the snapshot of [oeis/oeisdata](https://github.com/oeis/oeisdata) that ships with the package, in `mapFolding/oeis/oeisdata/`. To refresh the snapshot from a local clone of oeis/oeisdata, call `update_oeisdata`.

### Triangle data and new terms

Triangle utilities use the sequence metadata to locate rows and flat b-file indices: `rowStart` is the first row, `offset` is the index of its first cell, and `rowLength` is the length of each complete row.

Use [`dataStructures.py`](mapFolding/dataStructures.py) when you already have values and row
settings. `makeTriangle` groups consecutive values into rows and keeps a final nonempty partial row.
`flattenTriangle` restores flat indices for supplied cells, leaving gaps for missing rows or cells.
`locateIndex` returns a row number and a zero-based column; `locateRow` returns the flat-index range
of a complete row. `makeLookupDiagonal` selects only known cells, locating the diagonal from each
complete row's expected length.

For example, [A400429](https://oeis.org/A400429) organizes semi-meanders by crossings and winding number. Each row sums to the corresponding A000682 term.
For each of the first eleven diagonals, [`boxOfDiagonals[j - 1](n)`](https://github.com/hunterhogan/mapFolding/blob/bc9f5ed5421d0b926cf976cf9e0989c274793540/mapFolding/oeis/A400429.py#L1089-L1092) counts semi-meanders with `n` crossings and winding number `n - 2*j` for every `n >= 2*j`.
The triangle-cell identities that relate A400429 to other sequences are in [`oeis/_symbolicRelations.py`](https://github.com/hunterhogan/mapFolding/blob/bc9f5ed5421d0b926cf976cf9e0989c274793540/mapFolding/oeis/_symbolicRelations.py#L245-L267), from which `byFormula` is generated.

[![OEIS A400429](https://img.shields.io/badge/OEIS-A400429-245D99)](https://oeis.org/A400429)

| Task                        | Interface                                 | Result                                                                   |
| --------------------------- | ----------------------------------------- | ------------------------------------------------------------------------ |
| Read consecutive known rows | `getTriangle(oeisID)`                     | Rows, stopping at the first missing flat index                           |
| Select a diagonal           | `getTriangleDiagonal(oeisID, 次diagonal)` | Known terms keyed by row number; diagonal 1 is the last cell of each row |
| Save newly computed terms   | `updateValuesKnown(oeisID, sequence)`     | Local b-file path                                                        |
| Save rows                   | `updateTriangle(oeisID, triangle)`        | Local b-file path                                                        |

`updateValuesKnown` and `updateTriangle` add missing terms to the local b-file of computed terms and update the shared known-value dictionary in place. The terms of the OEIS snapshot take precedence over computed terms in local b-files, which take precedence over supplied values. These functions retain b-file comments and write terms in index order; they do not submit edits to OEIS. `valueUnknown` is one greater than the largest stored index, so it can lie beyond gaps in a sparse sequence.

For research files, `mapFolding.kitFilesystem` reads and writes triangle CSV records with a row key followed by cell values. `readTriangle` expects every cell field to contain an integer. Diagonal CSV files use three fields: row key, diagonal offset, and value.

`printEasyRunBenchmark` compares one computed term with its known value. `printEasyRunTriangle` compares a computed row with its known cells and aligns differing rows for inspection. Both accept `ratio` as a number of decimal places; `ratio=0` hides ratios.

## Algorithm experiments

The package includes several approaches to the same combinatorial problems:

- **Map folding:** insertion-search algorithms derived from Lunnon's work, including variants that apply symmetry restrictions from his theorems.
- **Meanders:** transfer-matrix counting based on Jensen's approach, with dictionary, NumPy, Pandas, and pruning variants.
- **Permutation generation:** stamp-folding and meander algorithms based on Sawada and Li's work.
- **Insertion:** incremental arch-diagram generation in [`algorithms/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/algorithms/).

Counting entry points accept a `flow` preference. Omit it to use the default route. Available variants and dispatch rules change as the research develops; [`basecamp.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/basecamp.py) and the relevant `easyRun` runner show the current choices.

The transformation pipeline in `kitAST` can inline functions, decompose state dataclasses, specialize initialized values for a map shape, and prepare Numba or Linux Codon jobs. [`RecipeJob.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/kitAST/RecipeJob.py) describes job configuration; [`easyRun/synthesizeModules.py`](https://github.com/hunterhogan/mapFolding/blob/main/easyRun/synthesizeModules.py) coordinates module regeneration. For changes that should survive regeneration, edit the source algorithm or its transformation.

[![Numba JIT compilation](https://img.shields.io/badge/JIT-Numba-blue?logo=numba)](https://numba.pydata.org/)

General-purpose transformation tools developed alongside this project live in [astToolkit](https://github.com/hunterhogan/astToolkit) and [astToolFactory](https://github.com/hunterhogan/astToolFactory). The transformations retained here serve `mapFolding` algorithms and jobs.

### Computation cost and saved results

Exact enumeration becomes expensive quickly. Running time, memory use, and the appropriate implementation depend on the problem and its size; measure smaller cases before committing to a long computation.

Pass `pathLikeWrite` to a counting function to save the total. An existing directory receives a generated filename; an explicit filename is also supported. The destination is write-tested before counting, leaving a test value until the result replaces it. An existing target file is rejected. These output files save totals; they do not checkpoint a running search.

For temporary working storage, `mapFolding.kitFilesystem.openFileTemporary` opens a binary file in
the default temporary directory. Use the file as a context manager to initiate automatic cleanup
when the context ends. `dataStructures.make_memmap` uses this file for NumPy array storage, which
remains available while the memory map or its views retain it.

`countFolds` can divide work using an integer, `computationDivisions='cpu'`, or `computationDivisions='maximum'`. Tasks repeat substantial preparatory work, so division can increase elapsed time. Leave `computationDivisions=None` unless task division is part of your experiment; see the function's docstring for the tradeoffs.

### Where the package keeps its data

`mapFolding.theSSOT.settingsPackage` holds the location of each kind of data. The package creates the user-data directory when it needs the directory: when it writes a file there, or when you import `mapFolding.kitAST`.

| Setting                | Holds                                                                 | Default                                        |
| ---------------------- | --------------------------------------------------------------------- | ---------------------------------------------- |
| `pathDataRoot`         | The shared clone of [oeis/oeisdata](https://github.com/oeis/oeisdata) | The user-data directory of `mapFolding`        |
| `repositoryDataRoot`   | The Hugging Face folding dataset                                      | `hunterhogan/mapFolding`                       |
| `pathTermsComputed`    | Terms that the package computes and OEIS does not have                | `mapFolding/oeis/terms`, in the package        |
| `pathTestsDataSamples` | Sample data for the tests                                             | `mapFolding/tests/dataSamples`, in the package |

Foldings are stored in the [mapFolding dataset on Hugging Face](https://huggingface.co/datasets/hunterhogan/mapFolding).
Each map is a subset, also called a configuration, named by `mapFolding.beDRY.makeIdentifierMap`:
for example, `(2, 3)` is `p2x3`. Each row holds one folding with zero-based leaf labels in pile
order, in the columns `pile0`, `pile1`, and so on.

Each split holds a complete cumulative part. The first rows of each part are the preceding parts.

| Split             | Foldings included                                                                                        |
| ----------------- | -------------------------------------------------------------------------------------------------------- |
| `foldingOfGroup`  | One representative per group under reversal, exchange of equal dimensions, and cyclic rotation           |
| `leavesOrdered`   | Leaf zero first, with leaf one before leaf two; for 2ⁿ maps from 2³, leaves 1, 2, 4, … are in that order |
| `leafOriginFirst` | Every folding with leaf zero first                                                                       |
| `everyFolding`    | Every folding of the map                                                                                 |

For a 1 × n map, `leafOriginFirst` holds the semi-meanders and `everyFolding` holds the stamp
foldings. Large maps can omit later splits: every folding of 2⁷ cannot fit in a computer's memory.
Request the split you need with streaming so that reading begins without downloading and preparing
the complete subset:

```python
from datasets import load_dataset
from mapFolding.beDRY import makeIdentifierMap
from mapFolding.theSSOT import settingsPackage

foldings = load_dataset(
    settingsPackage.repositoryDataRoot,
    makeIdentifierMap((2, 3)),
    split='leavesOrdered',
    streaming=True,
)
print(next(iter(foldings)))
```

The `datasets` and `huggingface_hub` libraries manage dataset access and caching separately from
`pathDataRoot`. `load_dataset` also accepts a local dataset directory with the same layout and its
dataset card. Tests use the downloaded samples in `pathTestsDataSamples` with downloads disabled.

Algorithms return foldings in memory. `mapFolding.dataStructures.makePartsFoldings` turns the
rows returned by insertion into Arrow tables for the dataset splits; `partLast` stops construction
after the requested part. The runner
[`easyRun/updateHuggingFace.py`](https://github.com/hunterhogan/mapFolding/blob/2546adbc73fcfe09d97e9c290e7265f57886d182/easyRun/updateHuggingFace.py#L22-L29)
checks upload access before computation, saves the resulting `DatasetDict` locally with
`save_to_disk`, and uploads it with `push_to_hub`.

`mapFolding.basecamp.enumerateSequences` returns permutation tuples and writes a file only when
you supply `pathLikeWrite`. Its output is ordinary Parquet with Zstandard compression, with one
column per pile. The default suffix is `.parquet`; a different suffix does not change the format.

| Operating system | User-data directory                                                                              |
| ---------------- | ------------------------------------------------------------------------------------------------ |
| Windows          | `%LOCALAPPDATA%\mapFolding`                                                                      |
| macOS            | `~/Library/Application Support/mapFolding`, or the same as Linux if `$XDG_DATA_HOME` has a value |
| Linux            | `~/.local/share/mapFolding`, or `$XDG_DATA_HOME/mapFolding` if the variable has a value          |

To keep the data on another disk, make the user-data directory a link to the directory that you want. Then every package that builds on `mapFolding` finds the same data, and no code has to change. If the user-data directory already exists, first move or rename that directory, because the command needs a name that is not in use. For example, in the Windows command prompt:

```bat
mklink /J "%LOCALAPPDATA%\mapFolding" "D:\mapFolding"
```

A package that builds on `mapFolding` makes its own settings from the same class. The paths of
terms and samples start at that package, and `pathDataRoot` stays the same, so the packages share
the oeisdata clone. Supply `repositoryDataRoot` when the package uses a different folding dataset:

```python
from mapFolding.theSSOT import MapFoldingPackageSettings
from pathlib import Path

settingsPackage = MapFoldingPackageSettings(identifierPackage='myPackage', pathTermsComputed=Path('data', 'terms'))
```

To add settings, make a subclass that is also a dataclass. To store computed terms in the directory of that package, call `configureStorage` when the package starts:

```python
from mapFolding.oeis import configureStorage

configureStorage(settingsPackage.pathTermsComputed)
```

### You too can use `oeis-tools`

[![pip install oeis-tools](https://img.shields.io/badge/pip_install-oeis--tools-3775A9?style=for-the-badge&logo=pypi&logoColor=white)](https://pypi.org/project/oeis-tools/)
[![oeis-tools source on GitHub](https://img.shields.io/badge/GitHub-MathOpenTools%2Foeis--tools-181717?style=for-the-badge&logo=github)](https://github.com/MathOpenTools/oeis-tools)

Fetch metadata, parse b-files, plot sequence values, and more with the [`oeis-tools` package](https://github.com/MathOpenTools/oeis-tools/).

[![oeis-tools version on PyPI](https://img.shields.io/pypi/v/oeis-tools)](https://pypi.org/project/oeis-tools/)
[![Python versions that can install oeis-tools](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fpypi.org%2Fpypi%2Foeis-tools%2Fjson&query=%24.info.requires_python&label=Python)](https://pypi.org/project/oeis-tools/)
[![oeis-tools tests on main](https://github.com/MathOpenTools/oeis-tools/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/MathOpenTools/oeis-tools/actions/workflows/tests.yml?query=branch%3Amain)
[![oeis-tools license: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/MathOpenTools/oeis-tools/blob/main/LICENSE)
[![oeis-tools documentation](https://img.shields.io/badge/docs-MkDocs-blue)](https://mathopentools.github.io/oeis-tools/)

## Repository guide

| Path                                                                                                                                                                                                                                                                                                           | Contents                                                                   |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| [`mapFolding/dataStructures.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/dataStructures.py), [`theTypes.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/theTypes.py), and [`theSSOT.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/theSSOT.py) | Array storage, domain types, and shared settings                           |
| [`mapFolding/kitFilesystem.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/kitFilesystem.py)                                                                                                                                                                                               | Result files, caches, and computation-data storage                         |
| [`mapFolding/tests/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/tests/)                                                                                                                                                                                                                   | Correctness checks, dispatch and filesystem tests, and stored data samples |
| [`easyRun/`](https://github.com/hunterhogan/mapFolding/tree/main/easyRun/)                                                                                                                                                                                                                                     | Editable runners for computations, benchmarks, synthesis, and exploration  |
| [`archive/matrixMeanders/`](https://github.com/hunterhogan/mapFolding/tree/main/archive/matrixMeanders/)                                                                                                                                                                                                       | Contributed transfer-matrix code and the proofs of the A400429 diagonals   |
| [`archive/`](https://github.com/hunterhogan/mapFolding/tree/main/archive/)                                                                                                                                                                                                                                     | Historical code and notes                                                  |
| [`citations/`](https://github.com/hunterhogan/mapFolding/tree/main/citations/)                                                                                                                                                                                                                                 | Software citation metadata and BibTeX references                           |

## Citation and references

[![Cite this software](https://img.shields.io/badge/cite-CITATION.cff-blue)](https://github.com/hunterhogan/mapFolding/blob/main/CITATION.cff)

To cite this software, use [`CITATION.cff`](https://github.com/hunterhogan/mapFolding/blob/main/CITATION.cff). The mathematical and implementation references below have BibTeX entries in [`citations/`](https://github.com/hunterhogan/mapFolding/tree/main/citations/).

### Folding and meander algorithms

- **Albert Sadé (1949), _Sur les Chevauchements des Permutations_.** [PDF](https://oeis.org/A000108/a000108_17.pdf) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/Sade1949.bib).
- **John E. Koehler (1968), _Folding a strip of stamps_.** [DOI](https://doi.org/10.1016/S0021-9800(68)80048-1) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/Koehler1968.bib).
- **W. F. Lunnon (1968), _A map-folding problem_.** [DOI](https://doi.org/10.1090/S0025-5718-1968-0221957-8) · [PDF](https://pubs.ams.org/journals/mcom/1968-22-101/S0025-5718-1968-0221957-8/S0025-5718-1968-0221957-8.pdf) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/Lunnon1968.bib).
- **W. F. Lunnon (1971), _Multi-dimensional map-folding_.** The basis for the multidimensional counting algorithms. [DOI](https://doi.org/10.1093/comjnl/14.1.75) · [PDF](https://academic.oup.com/comjnl/article-pdf/14/1/75/1020149/140075.pdf) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/Lunnon.bib).
- **Iwan Jensen (2000), _A transfer matrix approach to the enumeration of plane meanders_.** The transfer-matrix method underlying the matrix-meander algorithms. [DOI](https://doi.org/10.1088/0305-4470/33/34/301) · [Preprint](https://arxiv.org/abs/cond-mat/0008178) · [TeX source](https://arxiv.org/src/cond-mat/0008178) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/Jensen.bib).
- **Joe Sawada and Roy Li (2012), _Stamp Foldings, Semi-Meanders, and Open Meanders: Fast Generation Algorithms_.** Permutation-based generation methods used in the experimental permutation algorithms. [DOI](https://doi.org/10.37236/2404) · [PDF](https://www.combinatorics.org/ojs/index.php/eljc/article/view/v19i2p43/pdf) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/Sawada2012.bib).
- **Stéphane Legendre (2014), _Foldings and meanders_.** Relationships between folding and meander sequences, with folding-validity conditions. [PDF](https://ajc.maths.uq.edu.au/pdf/58/ajc_v58_p275.pdf) · [Preprint](https://arxiv.org/abs/1302.2025) · [TeX source](https://arxiv.org/src/1302.2025) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/Legendre2014.bib).

### Related research

- **Nathan Clisby and Iwan Jensen (2012), _A new transfer-matrix algorithm for exact enumerations: self-avoiding polygons on the square lattice_.** Further transfer-matrix techniques for exact counting, demonstrated on lattice polygons. [DOI](https://doi.org/10.1088/1751-8113/45/11/115202) · [Preprint](https://arxiv.org/abs/1111.5877) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/ClisbyJensen2012.bib).
- **Yiyang Jia, Jun Mitani, and Ryuhei Uehara (2020), _Valid Orderings of Layers When Simple-Folding a Map_.** A linear-time test for whether a supplied layer ordering is valid under simple folding, providing context for the role of the folding model in validity tests. [DOI](https://doi.org/10.2197/ipsjjip.28.816) · [Article and PDF](https://www.jstage.jst.go.jp/article/ipsjjip/28/0/28_816/_article) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/Jia2020.bib).

### Sequence data and other implementations

- **The On-Line Encyclopedia of Integer Sequences.** Sequence definitions, known values, formulas, and computation records. [OEIS](https://oeis.org/) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/oeis.bib).
- **jOEIS: Java Online Encyclopedia of Integer Sequences.** [Repository](https://github.com/archmageirvine/joeis) · [Sean A. Irvine's A001415 implementation](https://github.com/archmageirvine/joeis/blob/9e2bd5f6b5a51bc40833c19ca04555ec12044edc/src/irvine/oeis/a001/A001415.java) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/jOEIS.bib).
- **Andrew Howroyd's meander implementation.** [C# source and description](https://oeis.org/A005316/a005316.cs.txt) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/Howroyd.bib).
- **Alper Ferudun (2026), _fixed_deficit_semimeanders.py: Semi-meanders with Winding Number n-2h for Fixed h_.** Transfer matrix with a bounded number of states for each diagonal of [A400429](https://oeis.org/A400429). [OEIS user page](https://oeis.org/wiki/User:Alper_Ferudun) · [BibTeX](https://github.com/hunterhogan/mapFolding/blob/main/citations/Ferudun.bib).

## Installation

[![Python versions classified on PyPI](https://img.shields.io/pypi/pyversions/mapFolding.svg)](https://pypi.org/project/mapFolding/)
[![Required Python version from source](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fhunterhogan%2FmapFolding%2Fmain%2Fpyproject.toml&label=Python%20%28source%29)](https://github.com/hunterhogan/mapFolding/blob/main/pyproject.toml)

`mapFolding` requires Python 3.14 or newer. Install the published package from [PyPI](https://pypi.org/project/mapFolding/):

```console
pip install mapFolding
```

NumPy, Numba, `datasets`, `huggingface_hub`, and PyArrow are included in the base dependencies.
The dataset libraries read and publish foldings, and PyArrow supplies the tables and Parquet
output. Optional extras add other implementations and development tools:

| Extra         | Purpose                                                                     |
| ------------- | --------------------------------------------------------------------------- |
| `pandas`      | Pandas and Arrow meander implementations                                    |
| `codon`       | [Codon](https://docs.exaloop.io/)-compiled jobs on Linux                    |
| `testing`     | Everything that `mapFolding.tests` imports, for testing your own algorithms |
| `polars`      | Polars meander implementation                                               |

For example:

```console
pip install "mapFolding[pandas]"
```

### Development and supplemental materials

[![Python Tests on main](https://github.com/hunterhogan/mapFolding/actions/workflows/pythonTests.yml/badge.svg?branch=main)](https://github.com/hunterhogan/mapFolding/actions/workflows/pythonTests.yml?query=branch%3Amain)

Clone the repository to work on the algorithms or access its archives and research materials:

```console
git clone https://github.com/hunterhogan/mapFolding.git
cd mapFolding
python -m venv .venv
```

Activate the environment before installing. On PowerShell:

```powershell
. .\.venv\Scripts\Activate.ps1
```

On a POSIX shell:

```sh
. .venv/bin/activate
```

Then install the package with the development and testing dependency groups:

```console
pip install -e . --group development --group testing
```

Run project commands from the repository root with the environment active. For example, to check the main counting implementations:

```console
pytest mapFolding/tests/test_basecamp.py
```

The tests compare algorithm variants with known OEIS values and exercise generated jobs. When adding a counting implementation, add its `flow` to the parametrization of the relevant test in [`test_basecamp.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/tests/test_basecamp.py). Triangle conversions, OEIS updates, and sequence formulas have dedicated checks in `test_dataStructures.py`, `test_oeis.py`, and `test_byFormula.py`; supporting behavior has its own tests in `mapFolding/tests`.

### Test your own algorithms with the mapFolding tests

A package that counts with `mapFolding`, or generates its own modules with `mapFolding.kitAST`, can use the fixtures of `mapFolding.tests` as an ordinary pytest plugin. Add `mapFolding[testing]` to its testing dependencies, then register the plugin in the `conftest.py` of the tests directory that `testpaths` names, or in the `conftest.py` at the root of the repository:

```python
pytest_plugins = ('mapFolding.tests.conftest',)
```

pytest accepts `pytest_plugins` only in a `conftest.py` that it loads at startup. The tests directory's `conftest.py` travels with a tests package in the wheel, and it works for `pytest`, `pytest yourPackage`, a path inside the tests directory, and `pytest --pyargs yourPackage.tests`; `pytest .` fails with "Defining 'pytest_plugins' in a non-top-level conftest". A root `conftest.py` works for every run inside the repository, but not for an installed tests package.

Each test receives the fixtures by name. `expected` is a(n) of the test's `oeisID` and `n` parameters, and `cellsKnown` is row n of the triangle `oeisID`, each read from the b-file that `mapFolding.oeis` stores. `semiMeandersByWinding` supplies the A400429 counts by crossings and winding number, each row followed by one zero cell. `identifiers` gives a module generator a `pathRoot` that one test owns. A fixture of the same name in your own `conftest.py` hides the plugin's, and a parameter that a test parametrizes directly overrides a fixture of the same name.

```python
from itertools import product as CartesianProduct
from hunterMakesPy.tests import assertEqualTo
from mapFolding.dataBaskets import StateMapFolding
from mapFolding.oeis import makeMapShape
from yourPackage import counting
import pytest

@pytest.mark.parametrize('oeisID, n', tuple(CartesianProduct(('A001417',), range(3, 7))))
def test_doTheNeedful(oeisID: str, n: int, expected: int) -> None:
    mapShape: tuple[int, ...] = makeMapShape(oeisID, n)
    assertEqualTo(counting.doTheNeedful(StateMapFolding(mapShape)).totalFolds, expected, counting.doTheNeedful.__name__, mapShape)
```

Each fixture in [`mapFolding/tests/conftest.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/tests/conftest.py) documents what it yields, and [`mapFolding/tests/__init__.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/tests/__init__.py) describes the samples that the distribution includes.

## The supplemental guides explain the notation and how to type it

[![Documentation on Context7](https://img.shields.io/badge/documentation-Context7-blue)](https://context7.com/hunterhogan/mapfolding)

- [Read spatial coordinates through the notation](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/_semiotics.md)
  explains the coordinate model for maps whose dimensions all have length two, including
  tail/head indexing and the distinction between a coordinate and its stored integer.
- [Recognize and type the glyphs](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/_symbols.md)
  provides meanings, memory aids, the VS Code snippets, and fonts for consistent spacing in code.

Both guides ship with the PyPI package, inside the installed `mapFolding` directory beside
`_semiotics.py`. To locate them, run `print(mapFolding.__file__)` after `import mapFolding`.
The coordinate symbols are available through `from mapFolding import ...`.

<!-- === DO_NOT_EDIT: path-sync hunterhogan === -->
## My recovery

[![2011 August: Homeless since](https://img.shields.io/badge/2011_August-Homeless_since-blue?style=flat)](https://HunterThinks.com/support)
![License: CC BY-NC 4.0](https://img.shields.io/badge/license-CC%20BY--NC%204.0-blue.svg)

By law, authors retain their copyrights unless they grant exceptions. The Creative Commons Attribution-NonCommercial 4.0 International Deed outlines how you may use this work.

The restriction on commercial use (without a license) limits advantage-taking, unjust enrichment, and exploitation. You would be morally wrong if you were to enrich yourself by using this work while I am denied healthcare, housing, security of property, and the safety of my person.

To obtain and retain the right to use this work, you incur the cost of attributing the work to me. Your nominal cost might accrue as a benefit that mitigates my suffering or saves my life.
<!-- === OK_EDIT: path-sync hunterhogan === -->
