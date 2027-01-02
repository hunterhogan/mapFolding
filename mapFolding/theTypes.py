from __future__ import annotations

from collections.abc import Mapping, Sequence
from numpy import bool as numpy_bool, dtype, int32 as numpy_int32, integer, ndarray, uint16 as numpy_uint16, uint32 as numpy_uint32, uint64 as numpy_uint64
from typing import TYPE_CHECKING, TypeVar
from typing_extensions import TypedDict

if TYPE_CHECKING:
	from hunterMakesPy import ConcurrencyLimit, identifierDotAttribute
	from mapFolding.kitAST import Settings形
	from mapFolding.kitAST.numba.kitNumba import ParametersNumba
	from numpy import intp as numpy_intp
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

type 形ArrayBoolean = ndarray[tuple[Any, ...], dtype[numpy_bool]]
"""Describe an array with any number of axes containing boolean values."""
type 形ArrayBoolean1D = ndarray[tuple[int], dtype[numpy_bool]]
type 形ArrayInteger[形NumPyInteger: integer = integer] = ndarray[tuple[Any, ...], dtype[形NumPyInteger]]
"""Describe an array with any number of axes containing integer values."""
type 形ArrayInteger1D[形NumPyInteger: integer = integer] = ndarray[tuple[int], dtype[形NumPyInteger]]
type 形ArrayInteger2D[形NumPyInteger: integer = integer] = ndarray[tuple[int, int], dtype[形NumPyInteger]]
type 形ArraySelector = ndarray[tuple[Any, ...], dtype[numpy_intp]]
"""Describe an array with any number of axes containing platform-sized indexing integers."""
type 形ArraySelector1D = ndarray[tuple[int], dtype[numpy_intp]]

# Change to generic class? "The preferred way to construct a type variable is via the dedicated syntax
# for generic functions, classes, and type aliases." The documentation sucks. ^^^ That is a
# motherfucking locally-scoped type variable, not a "constructed" type variable. That bullshit is the
# FIRST fucking example under `class typing.TypeVar`. That's like having the first example of an `int`
# be a parameter to a function, and telling the reader it is the "preferred way to construct an int."
# But all of the Python priests believe they are Ronan Farrow, and they have rejected all of my offers
# to improve the documentation. Most of the rejections have been openly contemptuous.
形NumPyInteger = TypeVar('形NumPyInteger', bound=integer, covariant=True)
形NumPyBooleanInteger = TypeVar('形NumPyBooleanInteger', bound=numpy_bool | integer, covariant=True)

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

#================== Permutations ==================================================================

形NumPyCoordinate: TypeAlias = numpy_int32

type CrossingToDo = tuple[int, tuple[形ArrayInteger1D[形NumPyCoordinate], ...], 形ArrayInteger2D[形NumPyCoordinate], 形ArrayInteger2D[形NumPyCoordinate]]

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

形ArrayTotalFolds1D: TypeAlias = ndarray[tuple[int], dtype[形NumPyTotalFolds]]

形ArrayTotalLeaves1D: TypeAlias = ndarray[tuple[int], dtype[形NumPyTotalLeaves]]

形ArrayTotalLeaves2D: TypeAlias = ndarray[tuple[int, int], dtype[形NumPyTotalLeaves]]

形ArrayTotalLeaves3D: TypeAlias = ndarray[tuple[int, int, int], dtype[形NumPyTotalLeaves]]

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
