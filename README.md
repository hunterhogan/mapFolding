<!-- path-sync copy -n hunterhogan -->
# mapFolding

`mapFolding` is a typed Python research package for exact enumeration of map foldings, stamp foldings, semi-meanders, and meanders. It provides counting algorithms, access to their computation states, and tools for transforming readable algorithm source into specialized implementations.

[![PyPI version](https://img.shields.io/pypi/v/mapFolding.svg)](https://pypi.org/project/mapFolding/)
[![PyPI development status](https://img.shields.io/pypi/status/mapFolding)](https://pypi.org/project/mapFolding/)
[![PyPI typing classification](https://img.shields.io/pypi/types/mapFolding)](https://pypi.org/project/mapFolding/)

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
| Explore a different search strategy  | [`algorithms/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/algorithms/) contains elimination, constraint propagation, and insertion; package modules provide search-space analysis.                                                        |
| Validate a new implementation        | [`tests/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/tests/) compares implementations with known sequence values; [another package can use its fixtures](#test-your-own-algorithms-with-the-mapfolding-tests).                          |

The module, function, and class docstrings explain parameters, state layouts, mathematical relationships, and implementation details. Use them when choosing an experiment or following a computation through the package.

## Counting and sequence access

The main counting functions are in `mapFolding.basecamp`; sequence functions are in `mapFolding.oeis`.

| Task                                                   | Interface                            | Result                                              |
| ------------------------------------------------------ | ------------------------------------ | --------------------------------------------------- |
| Count foldings for supplied dimensions                 | `countFolds(mapShape, ...)`          | Integer count                                       |
| Count foldings by elimination or constraint solving    | `eliminateFolds(mapShape, ...)`      | Integer count                                       |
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

OEIS metadata and b-files are loaded when the metadata module is imported. Local files have a 30-day freshness interval; missing or stale entries trigger a request to `oeis.org`, and stale data remains available if a refresh fails.

### Triangle data and new terms

Triangle utilities use the sequence metadata to locate rows and flat b-file indices: `rowStart` is the first row, `offset` is the index of its first cell, and `rowLength` is the length of each complete row.

Use [`dataStructures.py`](mapFolding/dataStructures.py) when you already have values and row
settings. `makeTriangle` groups consecutive values into rows and keeps a final nonempty partial row.
`flattenTriangle` restores flat indices for supplied cells, leaving gaps for missing rows or cells.
`locateIndex` returns a row number and a zero-based column; `locateRow` returns the flat-index range
of a complete row. `makeLookupDiagonal` selects only known cells, locating the diagonal from each
complete row's expected length.

For example, [A400429](https://oeis.org/A400429) organizes semi-meanders by crossings and winding number; each row sums to the corresponding A000682 term. [`oeis/A400429.py`](mapFolding/oeis/A400429.py) exposes the fixed-diagonal formulas, and its documentation distinguishes the proved first four diagonals from the conjectured formulas for diagonals five through eleven. The triangle-cell identities that relate A400429 to other sequences are in [`oeis/_symbolicRelations.py`](mapFolding/oeis/_symbolicRelations.py), from which `byFormula` is generated.

[![OEIS A400429](https://img.shields.io/badge/OEIS-A400429-245D99)](https://oeis.org/A400429)

| Task                        | Interface                                 | Result                                                                   |
| --------------------------- | ----------------------------------------- | ------------------------------------------------------------------------ |
| Read consecutive known rows | `getTriangle(oeisID)`                     | Rows, stopping at the first missing flat index                           |
| Select a diagonal           | `getTriangleDiagonal(oeisID, 次diagonal)` | Known terms keyed by row number; diagonal 1 is the last cell of each row |
| Save newly computed terms   | `updateValuesKnown(oeisID, sequence)`     | Local b-file path                                                        |
| Save rows                   | `updateTriangle(oeisID, triangle)`        | Local b-file path                                                        |

`updateValuesKnown` and `updateTriangle` add missing terms to the local cache and update the shared known-value dictionary in place. Existing local b-file values take precedence over metadata values, which take precedence over supplied values. These functions retain b-file comments and write terms in index order; they do not submit edits to OEIS. `valueUnknown` is one greater than the largest stored index, so it can lie beyond gaps in a sparse sequence.

For research files, `mapFolding.kitFilesystem` reads and writes triangle CSV records with a row key followed by cell values. `readTriangle` expects every cell field to contain an integer. Diagonal CSV files use three fields: row key, diagonal offset, and value.

`printEasyRunBenchmark` compares one computed term with its known value. `printEasyRunTriangle` compares a computed row with its known cells and aligns differing rows for inspection. Both accept `ratio` as a number of decimal places; `ratio=0` hides ratios.

## Algorithm experiments

The package includes several approaches to the same combinatorial problems:

- **Map folding:** insertion-search algorithms derived from Lunnon's work, including variants that apply symmetry restrictions from his theorems.
- **Meanders:** transfer-matrix counting based on Jensen's approach, with dictionary, NumPy, Pandas, and pruning variants.
- **Permutation generation:** stamp-folding and meander algorithms based on Sawada and Li's work, with experimental bilateral variants.
- **Elimination and insertion:** elimination, constraint propagation, crease-based search, and incremental arch-diagram generation in [`algorithms/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/algorithms/).

`mapFolding.basecamp.eliminateFolds` selects the `'elimination'`, `'constraintPropagation'`, or
`'crease'` flow. It accepts a map shape or an existing `mapFolding.dataBaskets.StateElimination`,
which groups permutation spaces, folding representatives, and symmetry multipliers. Each
`PermutationSpace` maps pile positions to pinned leaves or `ChoicesLeaf` values.

The supporting operations are package modules: [`leafDomains.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/leafDomains.py)
computes possible piles for leaves, [`pileOptions.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/pileOptions.py)
computes possible leaves for piles, and [`choicesLeaf.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/choicesLeaf.py)
constructs and inspects `ChoicesLeaf` values. [`pinIt.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/pinIt.py)
restricts assignments and relative leaf order; [`reduceIt.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/reduceIt.py)
propagates constraints through the search spaces. Specialized rules for maps whose dimension lengths
are all two use `conditionalOrdering`, `creases`, `measure`, `pinByCrease`, `pinByDomain`, and the
positional-numeral notation documented in
[`_semiotics.md`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/_semiotics.md).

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

## Repository guide

| Path                                                                                                                                                                                                                                                                                                           | Contents                                                                   |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| [`mapFolding/dataStructures.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/dataStructures.py), [`theTypes.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/theTypes.py), and [`theSSOT.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/theSSOT.py) | Array storage, domain types, and shared settings                           |
| [`mapFolding/kitFilesystem.py`](https://github.com/hunterhogan/mapFolding/blob/main/mapFolding/kitFilesystem.py)                                                                                                                                                                                               | Result files, caches, and computation-data storage                         |
| [`mapFolding/jobs/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/jobs/)                                                                                                                                                                                                                     | Computation jobs specialized for particular map shapes                     |
| [`mapFolding/tests/`](https://github.com/hunterhogan/mapFolding/tree/main/mapFolding/tests/)                                                                                                                                                                                                                   | Correctness checks, dispatch and filesystem tests, and stored data samples |
| [`easyRun/`](https://github.com/hunterhogan/mapFolding/tree/main/easyRun/)                                                                                                                                                                                                                                     | Editable runners for computations, benchmarks, synthesis, and exploration  |
| [`research/elimination/`](https://github.com/hunterhogan/mapFolding/tree/main/research/elimination/) and [`research/`](https://github.com/hunterhogan/mapFolding/tree/main/research/)                                                                                                                          | Analysis tools, folding data, and research materials                       |
| [`archive/`](https://github.com/hunterhogan/mapFolding/tree/main/archive/) and [`development/`](https://github.com/hunterhogan/mapFolding/tree/main/development/)                                                                                                                                              | Historical code, notes, and development materials                          |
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

NumPy and Numba are included in the base dependencies. Optional extras add other implementations and development tools:

| Extra         | Purpose                                                                           |
| ------------- | --------------------------------------------------------------------------------- |
| `pandas`      | Pandas and Arrow meander implementations                                          |
| `codon`       | [Codon](https://docs.exaloop.io/)-compiled jobs on Linux                          |
| `ortools`     | Experimental constraint propagation; installed only on Python versions below 3.15 |
| `testing`     | Everything that `mapFolding.tests` imports, for testing your own algorithms       |
| `development` | Profiling, notebooks, type stubs, and development tools                           |

For example:

```console
pip install "mapFolding[pandas]"
```

### Development and supplemental materials

[![Python Tests on main](https://github.com/hunterhogan/mapFolding/actions/workflows/pythonTests.yml/badge.svg?branch=main)](https://github.com/hunterhogan/mapFolding/actions/workflows/pythonTests.yml?query=branch%3Amain)

Clone the repository to work on the algorithms or access its archives, notes, and research materials:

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

## Computation targets

These are my computation plans and estimates for my hardware, including work with unpublished algorithms.

- Folds of multidimensional map (2, 2, 2, 2, 2, 2, 2, 2), which is [A001417(8)](https://oeis.org/A001417): estimated 14 days with my current hardware and a non-published algorithm.
- Folds of multidimensional map (2, 21), which is [A001415(21)](https://oeis.org/A001415): estimated 6 days with my current hardware and one of the compiled "Theorem 2" algorithm versions.
- Folds of multidimensional map (2, 22), which is [A001415(22)](https://oeis.org/A001415): estimated 15 days with my current hardware and one of the compiled "Theorem 2" algorithm versions.
- Folds of multidimensional map (3, 15), which is [A001416(15)](https://oeis.org/A001416): estimated 11 days with my current hardware and one of the compiled "Theorem 2" algorithm versions.
- Semi-meanders with 50 crossings, which is [A000682(50)](https://oeis.org/A000682): estimated 1–2 hours if I had 64 GB of system memory.

Computation times assume:

1. No power interruptions. (I don't have a UPS, and in the last two months the longest gap between power interruptions was 8 days 6 hours.)
2. No system crashes.
3. Single-core computations are given priority over other tasks.
4. The core of single-core computations is regularly boosted.
5. No heat issues.

## Maintainer's working notes

This is my ongoing to-do list across this package and related projects. It records experiments, unresolved problems, and reminders to myself.

1. Acceleration
    1. Codon: new release, new features.
2. Remote execution
    1. Google Colab: memmap causes everything to go to "disk" and the physical memory is unused.
    2. GitHub Codespaces: ignores memmap and terminates on OOM.
3. Symmetric 1xn
    1. Symmetry algorithm is too slow.
    2. Asynchronous + accelerated doesn't work yet.
4. Matrix Meanders
    1. Rebuild the Polars meander implementation because it's broken.
    2. I hate `getTotalBuckets` but it _should_ be a brilliant function.
5. Permutations
    1. The base algorithm is a dumpster fire.
    2. Bilateral concurrent can't produce a folding, but uses too much memory and is too slow to count folds.
6. Reduce arches: slower than counting by hand.
7. Constraint propagation or SAT
    1. ortools won't apply concurrency, and I don't know how to think about divisions of the problem space that actually reduce computation time.
    2. Understanding other packages is harder than a self-enema with a firehouse.
8. 2^n-dimensional (aka elimination by crease)
    1. Computation algorithms needed for: conditional predecessors, conditional successors, DomainLeaf
     首零Plus零 in dimension零, the range of a pile (aka pile options, aka choices leaf), pinPile二
     ByCrease, pinPile二Ante首ByCrease, and pinPile零Ante首零AfterDepth4.
    2. Acceleration.
    3. Bug in `boxOfFunctionsReduction2上nDimensional`.
    4. Finish collecting 2^7 data.
    5. Fastest algorithm for 2^5. Can't complete 2^6. I mean, wtf?
    6. `PermutationSpace` and its OOP structure: I don't really know what I am doing.
    7. The reduce-it concept is strong: reorient more code around it. Resolve the tension with `PermutationSpace._solidifyLeafSpace()`.
9. Elimination: atrophied.
10. Insert leaves: But for the data storage, it would be powerful. IDK anything about data compression. I lost the code I wrote for the notation I created to store graphs, and it seems I am too stupid to recreate or reverse engineer my own code from my own files AND OTHER FUNCTIONS. fml. Ironically, LLMs can't figure it out either because I guess my idea was novel. F.M.L.

Hunter, this list is incomplete: you quit writing after you got upset. Resume at mapFolding.kitAST.

<!-- === DO_NOT_EDIT: path-sync hunterhogan === -->
## My recovery

[![2011 August: Homeless since](https://img.shields.io/badge/2011_August-Homeless_since-blue?style=flat)](https://HunterThinks.com/support)
![License: CC BY-NC 4.0](https://img.shields.io/badge/license-CC%20BY--NC%204.0-blue.svg)

By law, authors retain their copyrights unless they grant exceptions. The Creative Commons Attribution-NonCommercial 4.0 International Deed outlines how you may use this work.

The restriction on commercial use (without a license) limits advantage-taking, unjust enrichment, and exploitation. You would be morally wrong if you were to enrich yourself by using this work while I am denied healthcare, housing, security of property, and the safety of my person.

To obtain and retain the right to use this work, you incur the cost of attributing the work to me. Your nominal cost might accrue as a benefit that mitigates my suffering or saves my life.
<!-- === OK_EDIT: path-sync hunterhogan === -->
