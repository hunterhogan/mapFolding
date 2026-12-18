"""Describe arch and folding labels, integer storage, array shapes, and configuration records.

(AI generated docstring)

You can use this module to annotate domain values and select integer storage for counting
algorithms. Type aliases describe intended roles; type aliases do not validate values at runtime.
Array aliases use NumPy.

Contents
--------
Domain labels
	ChoicesLeaf
		Represent possible leaves with binary digits and a sentinel.
	DimensionIndex
		Identify a zero-based dimension position.
	Folding
		Represent leaf labels indexed by pile position.
	Leaf
		Identify a leaf.
	LeafSpace
		Represent a pinned leaf index or possible leaf choices.
	Pile
		Identify a pile position.
	PinnedLeaves
		Map pile positions to pinned leaf indices.
	UndeterminedPiles
		Map pile positions to possible leaf choices.
	形Triangle
		Map row numbers to ordered integer values.
	形TriangleSparse
		Map row and column numbers to individual terms.
Generic NumPy
	形Array1Dint64
		Describe a one-axis signed 64-bit integer array.
	形Array2Dint64
		Describe a two-axis signed 64-bit integer array.
	形ArrayBoolean1D
		Describe a one-axis boolean array.
	形ArrayInteger
		Describe an integer array of unrestricted rank.
	形ArraySelector
		Describe an indexing-integer array of unrestricted rank.
	形ArraySelector1D
		Describe a one-axis indexing-integer array.
	形NumPyInteger
		Describe a covariant integer type variable.
Matrix meanders
	形ArcCode
		Select unsigned 64-bit storage for arch codes.
	形ArrayArcCode
		Describe an arch-code array of unrestricted rank.
	形ArrayArcCode1D
		Describe a one-axis arch-code array.
	形BoundaryValues
		Record the size of the transfer that produced one boundary.
	形DatatypePolars
		Select unsigned Polars storage for arch codes and meander counts.
	形Meanders
		Select unsigned 64-bit storage for meander counts.
Domain integer aliases
	形Elephino
		Annotate intermediate offsets.
	形TotalFolds
		Annotate folding counts.
	形TotalLeaves
		Annotate leaf-bounded values.
	NumPy scalar defaults
		形NumPyElephino
			Select unsigned 16-bit storage for offsets.
		形NumPyTotalFolds
			Select unsigned 64-bit storage for folding counts.
		形NumPyTotalLeaves
			Select unsigned 8-bit storage for leaf-bounded values.
	NumPy array defaults
		形ArrayElephino1D
			Describe a one-axis offset array.
		形ArrayTotalFolds1D
			Describe a one-axis folding-count array.
		形ArrayTotalLeaves1D
			Describe a one-axis leaf-bounded array.
		形ArrayTotalLeaves2D
			Describe a two-axis leaf-bounded array.
		形ArrayTotalLeaves3D
			Describe a three-axis leaf-bounded array.
Function signatures
	形KeywordArgumentsCount
		Describe optional counting keyword arguments.
Managing values with defaults
	Default
		Group default configuration values by role.
	DefaultOverride
		Replace individual `Default` values for one generator call.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from gmpy2 import mpz
from numpy import dtype, int64 as numpy_int64, integer, ndarray, uint8 as numpy_uint8, uint16 as numpy_uint16, uint64 as numpy_uint64
from typing import NamedTuple, TYPE_CHECKING, TypeVar
from typing_extensions import TypedDict

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit, identifierDotAttribute
	from mapFolding.kitAST import Settings形
	import polars
	from mapFolding.kitAST.numba.kitNumba import ParametersNumba
	from numpy import bool as numpy_bool, intp as numpy_intp
	from os import PathLike
	from pathlib import PurePath, PurePosixPath
	from typing import Any, LiteralString, TypeAlias

type Folding = tuple[Leaf, ...]
"""`leaf` indexed to `pile`; length must be `totalLeaves`."""

#=EndNotes##TypeAlias=
Leaf: TypeAlias = int
"""Identify an individual panel in a folding.

(AI generated docstring)

This alias uses Python integers for panel labels. The label identifies the panel independently
of the panel's `Pile` position in a `Folding`. Each algorithm supplies its own labeling convention;
the annotation does not restrict the integer range.
"""

type Pile = int
"""Location of a `Leaf` in a `Folding`."""

type 形Triangle = Mapping[int, Sequence[int]]
"""Describe integer groups indexed by group key.

(AI generated docstring)

This mapping stores each group as an ordered sequence of values.
"""
type 形TriangleSparse = Mapping[int, Mapping[int, int]]
"""Describe integers indexed by group key and column number.

(AI generated docstring)

This nested mapping supports groups whose stored integer keys need not be consecutive. Triangle
utilities use column keys starting at one and preserve missing columns without shifting values.
"""

#================== Generic NumPy =================================================================

type 形Array1Dint64 = ndarray[tuple[int], dtype[numpy_int64]]
"""Describe an array with one axis containing signed 64-bit integers.

(AI generated docstring)

This alias describes a NumPy array containing signed 64-bit integers.
The annotation
does not enforce axis lengths or validate values at runtime.
"""
type 形Array2Dint64 = ndarray[tuple[int, int], dtype[numpy_int64]]
"""Describe an array with two axes containing signed 64-bit integers.

(AI generated docstring)

This alias describes a NumPy array containing signed 64-bit integers.
The annotation
does not enforce axis lengths or validate values at runtime.
"""
type 形ArrayBoolean1D = ndarray[tuple[int], dtype[numpy_bool]]
"""Describe an array with one axis containing boolean values.

(AI generated docstring)

This alias describes a NumPy array containing boolean values.
The annotation
does not enforce axis lengths or validate values at runtime.
"""
type 形ArrayInteger = ndarray[tuple[Any, ...], dtype[integer]]
"""Describe an array with any number of axes containing integer values.

(AI generated docstring)

This alias describes a NumPy array containing integer values.
The annotation
does not enforce axis lengths or validate values at runtime.
"""
type 形ArraySelector = ndarray[tuple[Any, ...], dtype[numpy_intp]]
"""Describe an array with any number of axes containing platform-sized indexing integers.

(AI generated docstring)

This alias describes a NumPy array containing platform-sized indexing integers.
The annotation
does not enforce axis lengths or validate values at runtime.
"""
type 形ArraySelector1D = ndarray[tuple[int], dtype[numpy_intp]]
"""Describe an array with one axis containing platform-sized indexing integers.

(AI generated docstring)

This alias describes a NumPy array containing platform-sized indexing integers.
The annotation
does not enforce axis lengths or validate values at runtime.
"""

# Change to generic class? "The preferred way to construct a type variable is via the dedicated syntax
# for generic functions, classes, and type aliases." The documentation sucks. ^^^ That is a
# motherfucking locally-scoped type variable, not a "constructed" type variable. That bullshit is the
# FIRST fucking example under `class typing.TypeVar`. That's like having the first example of an `int`
# be a parameter to a function, and telling the reader it is the "preferred way to construct an int."
# But all of the Python priests believe they are Ronan Farrow, and they have rejected all of my offers
# to improve the documentation. Most of the rejections have been openly contemptuous.
形NumPyInteger = TypeVar('形NumPyInteger', bound=integer, covariant=True)
"""Any NumPy integer type, which is usually between 8-bit signed and 64-bit unsigned."""

#================== Matrix meanders ===============================================================

# Hypothetically, the dtypes could be different from each other, especially in pandas.
形ArcCode: TypeAlias = numpy_uint64
"""The fixed-size integer type used to store `arcCode`."""

形Meanders: TypeAlias = numpy_uint64
"""The fixed-size integer type used to store `meanders`."""

type 形ArrayArcCode = ndarray[tuple[Any, ...], dtype[形ArcCode]]
"""Describe an array with any number of axes containing `形ArcCode` values.

(AI generated docstring)

This alias describes a NumPy array containing `形ArcCode`.
The annotation
does not enforce axis lengths or validate values at runtime.
"""
type 形ArrayArcCode1D = ndarray[tuple[int], dtype[形ArcCode]]
"""Describe an array with one axis containing `形ArcCode` values.

(AI generated docstring)

This alias describes a NumPy array containing `形ArcCode`.
The annotation
does not enforce axis lengths or validate values at runtime.
"""

class 形BoundaryValues(NamedTuple):
	"""Record the size of the transfer that produced the arch codes of one boundary.

	(AI generated docstring)

	The fields have the names of the columns of `research/matrixMeanders/data/nBoundaryArc.csv`. The
	record of the starting arch codes has zero `buckets`.

	Attributes
	----------
	buckets : int
		Successor arch codes, with repetition, that the transfer kept before it summed the counts of
		each arch code.
	arcCodes : int
		Distinct arch codes after the transfer.
	bitWidthArcCode : int
		Bit length of the largest arch code.
	bitWidthMeanders : int
		Bit length of the largest count.
	"""

	buckets: int
	arcCodes: int
	bitWidthArcCode: int
	bitWidthMeanders: int

type 形DatatypePolars = type[polars.UInt64 | polars.UInt128]
"""The unsigned Polars integer types that store `arcCode` and `meanders`."""

#================== Flexible `TypeAlias` for granular control over fixed-width integers ===========

形TotalLeaves: TypeAlias = int
"""Use on unsigned integers that will never exceed the magnitude of `totalLeaves`."""

# IMPROVEMENT use lessons from mapFolding\reference\multiDimensionalMapFolding\elephinoIntegerWidthAnalysis.ipynb.
形Elephino: TypeAlias = int
"""Use on unsigned integers that will exceed the magnitude of `totalLeaves` but that are not "colossal."

Note well
---------
Colossal values are found with the cross humpy inequality:

	⎡ el  ⎤   ⎡     ⎤
	⎢ eph ⎥ X ⎢ rhi ⎥ <= elephino
	⎣ ant ⎦   ⎣ no  ⎦
"""

形TotalFolds: TypeAlias = int
"""Use on unsigned integers that might have colossal magnitudes similar to `totalFolds`."""

#-------- Additional `TypeAlias` with NumPy types as their default --------------------------------

形NumPyTotalLeaves: TypeAlias = numpy_uint8
"""Use in NumPy data structures whose elements are unsigned integers that will never exceed the magnitude of `totalLeaves`."""

# IMPROVEMENT use lessons from mapFolding\reference\multiDimensionalMapFolding\elephinoIntegerWidthAnalysis.ipynb.
形NumPyElephino: TypeAlias = numpy_uint16
"""Use in NumPy data structures whose elements are unsigned integers that might exceed the magnitude of `totalLeaves` but that are not 'colossal.'"""

形NumPyTotalFolds: TypeAlias = numpy_uint64
"""Use in NumPy data structures whose elements are unsigned integers that might have colossal magnitudes similar to `totalFolds`.

Element value limit
-------------------
If your element values might exceed 1.8 x 10^19, then you should take extra steps to ensure the integrity of the data in NumPy or use a
different data type.
"""

#-------- Yet more `TypeAlias` with NumPy `ndarray` types -----------------------------------------

# Reminder: you can override the types with anything you want, not just `ndarray`. See, e.g., `makeJobTheorem2Numba`.

形ArrayElephino1D: TypeAlias = ndarray[tuple[int], dtype[形NumPyElephino]]
"""A `numpy.ndarray` with one axis and elements of type `形NumPyElephino`."""

形ArrayTotalFolds1D: TypeAlias = ndarray[tuple[int], dtype[形NumPyTotalFolds]]
"""A `numpy.ndarray` with one axis and elements of type `形NumPyTotalFolds`."""

形ArrayTotalLeaves1D: TypeAlias = ndarray[tuple[int], dtype[形NumPyTotalLeaves]]
"""A `numpy.ndarray` with one axis and elements of type `形NumPyTotalLeaves`."""

形ArrayTotalLeaves2D: TypeAlias = ndarray[tuple[int, int], dtype[形NumPyTotalLeaves]]
"""A `numpy.ndarray` with two axes and elements of type `形NumPyTotalLeaves`."""

形ArrayTotalLeaves3D: TypeAlias = ndarray[tuple[int, int, int], dtype[形NumPyTotalLeaves]]
"""A `numpy.ndarray` with three axes and elements of type `形NumPyTotalLeaves`."""

#================== Function signatures ===========================================================

class 形KeywordArgumentsCount(TypedDict, total=False, closed=True):
	"""Describe optional keyword arguments shared by counting entry points.

	(AI generated docstring)

	This record describes optional keyword arguments accepted by `mapFolding.basecamp`.
	Every key may be omitted because the record is declared with `total=False`.

	Attributes
	----------
	flow : LiteralString
		Requested counting algorithm.
	pathLikeWrite : PathLike[str] | None
		Output file or directory. `None` disables saving.
	CPUlimit : ConcurrencyLimit
		Processor preference interpreted when the selected counting method uses concurrency.
	suffix : str
		Filename suffix for saved counts.
	"""

	flow: LiteralString
	pathLikeWrite: PathLike[str] | None
	CPUlimit: ConcurrencyLimit
	suffix: str

#================== Managing values with defaults. ================================================

class Default(TypedDict):
	"""Describe default values grouped by their configuration role.

	(AI generated docstring)

	This record groups filesystem locations, function names, import targets, module names, and
	variable names. Each category is required by the record declaration.
	`mapFolding.kitAST.theSSOT.default` constructs the base record used during module generation.

	Attributes
	----------
	filesystem : dict[str, PurePosixPath]
		Configuration labels mapped to portable filesystem paths.
	function : dict[str, str]
		Configuration labels mapped to function names.
	logicalPath : dict[str, identifierDotAttribute]
		Configuration labels mapped to dotted import targets.
	module : dict[str, str]
		Configuration labels mapped to module names.
	variable : dict[str, str]
		Configuration labels mapped to variable names.
	"""

	filesystem: dict[str, PurePosixPath]
	function: dict[str, str]
	logicalPath: dict[str, identifierDotAttribute]
	module: dict[str, str]
	variable: dict[str, str]

class DefaultOverride(TypedDict, total=False, closed=True):
	"""Replace individual `Default` values for one generator call.

	A generator in `mapFolding.kitAST` reads each key it uses from its `**override` before it reads `Default`. Every
	generator uses the same key for the same concept, so a caller can pass one `DefaultOverride` to several generators.

	Keys that begin with `名` replace an identifier: `名Callable...` a function, `名Module...` a module, and the other
	`名...` keys a class, variable, or package. Keys that begin with `logicalPath` replace a dotted import path, and
	`pathRoot` and `pathFilename` replace a filesystem location. `fileExtension`, `parametersNumba`,
	`useNumbaProgressBar`, and `boxOfSettings形` replace generation settings that have no `Default` category.
	"""

	名ArcCode: str
	名ArcCodeAnalysis: str
	名ArrayMeanders: str
	名Callable: str
	名CallableActiveLeafGreaterThan0: str
	名CallableActiveLeafGreaterThan0Source: str
	名CallableAggregateArcCodes: str
	名CallableBigInt: str
	名CallableBigIntTest: str
	名CallableCounting: str
	名CallableDecorator: str
	名CallableDispatcher: str
	名CallableDispatcherSource: str
	名CallableDyck: str
	名CallableDyckAlfa: str
	名CallableDyckZulu: str
	名CallableFilterAsymmetricFolds: str
	名CallableFilterAsymmetricFoldsAnnexSource: str
	名CallableFilterAsymmetricFoldsPrivate: str
	名CallableFilterAsymmetricFoldsPrivateAnnexSource: str
	名CallableFilterAsymmetricFoldsSource: str
	名CallableFlip: str
	名CallableGetSymmetricTotalFolds: str
	名CallableGetSymmetricTotalFoldsAnnexSource: str
	名CallableInitializeConcurrencyManager: str
	名CallableInitializeConcurrencyManagerAnnexSource: str
	名CallableInitializeState: str
	名CallableIsHalfJoined: str
	名CallableModule: str
	名CallablePrune: str
	名CallablePruneArray: str
	名CallablePruneDataFrame: str
	名CallablePruneSource: str
	名CallableReflect: str
	名CallableSource: str
	名CallableWide: str
	名Counting: str
	名CountingAnnexSource: str
	名CountingFilterSource: str
	名CountingSource: str
	名Dataclass: str
	名DataclassAnnexSource: str
	名DataclassFilterSource: str
	名DataclassInstance: str
	名DataclassInstanceAnnexSource: str
	名DataclassInstanceFilterSource: str
	名DataclassInstanceSource: str
	名DataclassParallel: str
	名DataclassSource: str
	名DataframeAnalyzed: str
	名Indices: str
	名IndicesFilterSource: str
	名IntWithExtra_0b1: str
	名MaximumWorkers: str
	名MaximumWorkersAnnexSource: str
	名Module: str
	名ModuleAlgorithm: str
	名ModuleAsynchronousAnnex: str
	名ModuleCommon: str
	名ModuleInitializeState: str
	名ModulePrune: str
	名ModuleShare: str
	名ModuleSource: str
	名Package: str
	名PackageSource: str
	名ProgressBar: str
	名TqdmBoundary: str
	logicalPathAlgorithm: identifierDotAttribute
	logicalPathAssembly: identifierDotAttribute
	logicalPathDataclass: identifierDotAttribute
	logicalPathInfix: identifierDotAttribute
	logicalPathNumba: identifierDotAttribute
	logicalPathSource: identifierDotAttribute
	pathFilename: PurePath
	pathRoot: PathLike[str]
	fileExtension: str
	parametersNumba: ParametersNumba
	useNumbaProgressBar: bool
	boxOfSettings形: list[Settings形]

#=EndNotes##TypeAlias=
#======== Scalars ================================

type DimensionIndex = int
"""Zero-based index of a dimension."""

ChoicesLeaf: TypeAlias = mpz
"""Represent the possible `Leaf` at a `Pile`.

(AI generated docstring)

You can record which leaves may occupy a pile using the binary digits of a `gmpy2.mpz`.
Assign `1` to position `leaf` when that leaf is a possible choice, and `0` when that leaf is
excluded. The position of the digit identifies the leaf; the integer's value is not a leaf index.

Position `totalLeaves` contains a sentinel digit with value `1`. Keep the sentinel set during
operations on `ChoicesLeaf`. A value with only the sentinel set represents no possible leaf; a
value with the sentinel and one other digit set represents exactly one possible leaf.

The Python type distinguishes `ChoicesLeaf` (`gmpy2.mpz`) from `Leaf` (`int`). Clearing the sentinel
does not change an object's Python type.

You can construct sets with `mapFolding.choicesLeaf.makeChoicesLeaf` or
`mapFolding.choicesLeaf.makeAntiChoicesLeaf`, enumerate leaves with
`mapFolding.choicesLeaf.getIteratorOfLeaves`, and distinguish empty or singleton choices with
`mapFolding.choicesLeaf.distinguishChoicesLeaf`.
"""

type LeafSpace = Leaf | ChoicesLeaf
"""Represent either a pinned leaf index or a `ChoicesLeaf`.

(AI generated docstring)

You can distinguish a fixed leaf assignment from the remaining leaf set for a pile."""

#======== Containers ============================

type PinnedLeaves = dict[Pile, Leaf]
"""`pile: leaf`; length ought to be less than `totalLeaves`: when length equals `totalLeaves`, ought to convert to `Folding`."""

type UndeterminedPiles = dict[Pile, ChoicesLeaf]
"""`pile: choicesLeaf`; length less than or equal to `totalLeaves`."""
