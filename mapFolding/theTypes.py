"""Describe arch and folding labels, integer storage, array shapes, and configuration records.

(AI generated docstring)

You can use this module to annotate domain values and select integer storage for counting
algorithms.

Contents
--------
Domain labels
	DimensionIndex
		Identify a zero-based dimension position.
	Folding
		Represent leaf labels indexed by pile position.
	Leaf
		Identify a leaf.
	Pile
		Identify a pile position.
	PinnedLeaves
		Map pile positions to pinned leaf indices.
	形PartFoldings
		Name the cumulative folding parts stored as dataset splits.
	形Triangle
		Map row numbers to ordered integer values.
	形TriangleSparse
		Map row and column numbers to individual terms.
Generic NumPy
	形Array1Dint32
		Describe a one-axis signed 32-bit integer array.
	形Array1Dint64
		Describe a one-axis signed 64-bit integer array.
	形Array2Dint32
		Describe a two-axis signed 32-bit integer array.
	形Array2Dint64
		Describe a two-axis signed 64-bit integer array.
	形Array2Duint8
		Describe a two-axis unsigned 8-bit integer array.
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
		Select fixed-size integer storage for arch codes.
	形ArrayArcCode
		Describe an arch-code array of unrestricted rank.
	形ArrayArcCode1D
		Describe a one-axis arch-code array.
	形PolarsUInt
		Select unsigned Polars storage for arch codes and meander counts.
	形Meanders
		Select fixed-size integer storage for meander counts.
Domain integer aliases
	形MaximumGaps
		Annotate gap-bounded values.
	形TotalFolds
		Annotate folding counts.
	形TotalLeaves
		Annotate leaf-bounded values.
	NumPy scalar defaults
		形NumPyMaximumGaps
			Select fixed-size integer storage for gap-bounded values.
		形NumPyTotalFolds
			Select fixed-size integer storage for folding counts.
		形NumPyTotalLeaves
			Select fixed-size integer storage for leaf-bounded values.
	NumPy array defaults
		形ArrayMaximumGaps1D
			Describe a one-axis gap-bounded array.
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
from numpy import (
	dtype, int32 as numpy_int32, int64 as numpy_int64, integer, ndarray, uint8 as numpy_uint8, uint16 as numpy_uint16, uint32 as numpy_uint32,
	uint64 as numpy_uint64)
from typing import TYPE_CHECKING, TypeVar
from typing_extensions import TypedDict

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit, identifierDotAttribute
	from mapFolding.kitAST import Settings形
	from mapFolding.kitAST.numba.kitNumba import ParametersNumba
	from numpy import bool as numpy_bool, intp as numpy_intp
	from os import PathLike
	from pathlib import PurePath, PurePosixPath
	from typing import Any, Literal, LiteralString, TypeAlias
	import polars

type Folding = tuple[Leaf, ...]
"""`leaf` indexed to `pile`; length must be `totalLeaves`."""

#=EndNotes##TypeAlias=
Leaf: TypeAlias = int
"""Identify an individual panel in a folding."""

type Pile = int
"""Location of a `Leaf` in a `Folding`."""

type 形PartFoldings = Literal['foldingOfGroup', 'leavesOrdered', 'leafOriginFirst', 'everyFolding']
"""Name the cumulative folding parts stored as dataset splits.

(AI generated docstring)

Each row lists leaves, numbered from zero, in pile order. The parts have the following order,
and every part includes all rows of the preceding parts as its first rows.

`'foldingOfGroup'` contains one representative of each group under reversal with the first leaf
fixed, exchange of equal dimensions, and cyclic rotation. Representatives come from
`'leavesOrdered'`.

`'leavesOrdered'` contains every folding with leaf zero first and leaf one before leaf two,
when both leaves exist. For maps of at least three dimensions, all of length two, the required
order is instead leaves 1, 2, 4, and each later power of two below the number of leaves.

`'leafOriginFirst'` contains every folding with leaf zero in the first pile. For a 1 × n map,
these are the semi-meanders.

`'everyFolding'` contains every folding of the map. For a 1 × n map, these are the stamp foldings.

`mapFolding.dataStructures.makePartsFoldings` constructs these parts. A dataset can stop after
an earlier part when later parts would be too large; request only a split that the dataset holds.
"""

type 形Triangle = Mapping[int, Sequence[int]]
"""Map each row number to the ordered values of the row."""

type 形TriangleSparse = Mapping[int, Mapping[int, int]]
"""Map each row number to a mapping from column number to value; a row may omit columns."""

#================== Generic NumPy =================================================================

type 形Array1Dint32 = ndarray[tuple[int], dtype[numpy_int32]]
"""Describe an array with one axis containing signed 32-bit integers."""
type 形Array1Dint64 = ndarray[tuple[int], dtype[numpy_int64]]
"""Describe an array with one axis containing signed 64-bit integers."""
type 形Array2Dint32 = ndarray[tuple[int, int], dtype[numpy_int32]]
"""Describe an array with two axes containing signed 32-bit integers."""
type 形Array2Dint64 = ndarray[tuple[int, int], dtype[numpy_int64]]
"""Describe an array with two axes containing signed 64-bit integers."""
type 形Array2Duint8 = ndarray[tuple[int, int], dtype[numpy_uint8]]
"""Describe an array with two axes containing unsigned 8-bit integers."""
type 形ArrayBoolean1D = ndarray[tuple[int], dtype[numpy_bool]]
"""Describe an array with one axis containing boolean values."""
type 形ArrayInteger = ndarray[tuple[Any, ...], dtype[integer]]
"""Describe an array with any number of axes containing integer values."""
type 形ArraySelector = ndarray[tuple[Any, ...], dtype[numpy_intp]]
"""Describe an array with any number of axes containing platform-sized indexing integers."""
type 形ArraySelector1D = ndarray[tuple[int], dtype[numpy_intp]]
"""Describe an array with one axis containing platform-sized indexing integers."""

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
"""Describe an array with any number of axes containing `形ArcCode` values."""
type 形ArrayArcCode1D = ndarray[tuple[int], dtype[形ArcCode]]
"""Describe an array with one axis containing `形ArcCode` values."""

type 形PolarsUInt = type[polars.UInt64 | polars.UInt128]
"""The unsigned Polars integer types that store `arcCode` and `meanders`."""

#================== Permutations ==================================================================

type CrossingToDo = tuple[int, tuple[形Array1Dint32, ...], 形Array2Dint32, 形Array2Dint32]

#================== Flexible `TypeAlias` for granular control over fixed-width integers ===========

形TotalLeaves: TypeAlias = int
"""Use on unsigned integers that will never exceed the magnitude of `totalLeaves`."""

形MaximumGaps: TypeAlias = int
"""Use on unsigned integers that will never exceed the maximum number of gaps on the stack."""

形TotalFolds: TypeAlias = int
"""Use on unsigned integers that might have colossal magnitudes similar to `totalFolds`."""

#-------- Additional `TypeAlias` with NumPy types as their default --------------------------------

形NumPyTotalLeaves: TypeAlias = numpy_uint16
"""Use in NumPy data structures whose elements are unsigned integers that will never exceed the magnitude of `totalLeaves`."""

# The type must hold every offset of a map that `形NumPyTotalLeaves` can represent: the maximum is at most `totalLeaves * (totalLeaves - 1) // 2 + 1`.
形NumPyMaximumGaps: TypeAlias = numpy_uint32
"""Use in NumPy data structures whose elements are unsigned integers that will never exceed the maximum number of gaps on the stack."""

形NumPyTotalFolds: TypeAlias = numpy_uint64
"""Use in NumPy data structures whose elements are unsigned integers that might exceed the maximum number of gaps on the stack.

Element value limit
-------------------
If your element values might exceed the maximum value of `形NumPyTotalFolds`, then you should take
extra steps to ensure the integrity of the data in NumPy or use a different data type.
"""

#-------- Yet more `TypeAlias` with NumPy `ndarray` types -----------------------------------------

# Reminder: you can override the types with anything you want, not just `ndarray`. See, e.g., `makeJobTheorem2Numba`.

形ArrayMaximumGaps1D: TypeAlias = ndarray[tuple[int], dtype[形NumPyMaximumGaps]]
"""A `numpy.ndarray` with one axis and elements of type `形NumPyMaximumGaps`."""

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

	The counting functions in `mapFolding.basecamp` explain the effect of each value.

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

	The generators in `mapFolding.kitAST` read these values. `mapFolding.kitAST.theSSOT` defines them.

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
	名CallableActiveLeafGreaterThanTotalLeavesSource: str
	名CallableActiveLeafIsTheFirstLeafSource: str
	名CallableActiveLeafIsUnconstrainedSource: str
	名CallableAggregateArcCodes: str
	名CallableBigInt: str
	名CallableBigIntTest: str
	名CallableCanonical: str
	名CallableCoreIsFolded: str
	名CallableCoreIsFoldedSource: str
	名CallableCountExtensions: str
	名CallableCounting: str
	名CallableCrossingToDo: str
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
	名CallableFindNeighbors: str
	名CallableFindNeighborsSource: str
	名CallableFlip: str
	名CallableFoldings: str
	名CallableGapAvailableSource: str
	名CallableGetSymmetricTotalFolds: str
	名CallableGetSymmetricTotalFoldsAnnexSource: str
	名CallableInitializeConcurrencyManager: str
	名CallableInitializeConcurrencyManagerAnnexSource: str
	名CallableInitializeState: str
	名CallableIsHalfJoined: str
	名CallableModule: str
	名CallableNeighborsAreSymmetric: str
	名CallableNeighborsAreSymmetricSource: str
	名CallablePrune: str
	名CallablePruneArray: str
	名CallablePruneDataFrame: str
	名CallablePruneSource: str
	名CallableReflect: str
	名CallableSource: str
	名CallableWeighOrbit: str
	名CallableWeighOrbitSource: str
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
	名EquivalenceClasses: str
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
	名Multiplicity: str
	名Package: str
	名PackageSource: str
	名ProgressBar: str
	名Symmetric: str
	名TqdmBoundary: str
	名Wind: str
	名WindShort: str
	名WindStop: str
	名WindStopMilepost: str
	名WindStopProximal: str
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

#======== Containers ============================

type PinnedLeaves = dict[Pile, Leaf]
"""`pile: leaf`; length ought to be less than `totalLeaves`: when length equals `totalLeaves`, ought to convert to `Folding`."""
