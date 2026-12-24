"""Configure and specialize computation jobs for initialized map shapes.

(AI generated docstring)

You can use this module to create recipes, embed state values, and append counting launchers
to source containers from `astToolkit`.

Contents
--------
Classes
	RecipeJobTheorem2
		Configure a computation job for one initialized map shape.
Functions
	fromMapShape
		Create an initialized job recipe for the dimensions in `mapShape`.

Bulk Changes
	move_argToBody
		Embed state field values in a generated function body.
	moveStaticArrays
		Move static array initialization from a generated function to its module.
	replaceStaticScalars
		Replace static scalar names with values from the job state.

Datatypes
	工boxOfSettings形
		Select the datatypes of a job for its map shape.
	工ceilingElephino
		Compute an upper bound of the offsets in a count of the map.

Launchers
	addLauncher
		Append a standalone counting launcher and result-file writer.

Datatype Widths
---------------
A job stores leaves and offsets in the narrowest unsigned integers that hold every value. An offset is
a position in the list of gaps, such as `gap1ndex`, and it can be much larger than the number of
leaves. If an offset is too large for its datatype, the value starts again at 0, a gap is overwritten,
and the job gives a wrong count without an error. An 8-bit offset holds at most 255, but a count of
the 2 × 22 map reaches an offset of at least 274.

The widths therefore depend on the map shape. They make each job correct, and they do not make a job
faster. For six maps, the time of a Numba job with 8-bit offsets was 0.95 to 1.01 times the time with
16-bit offsets.

- 2 × 14: no offset is more than 229, so the job uses `uint8` offsets.
- 3 × 3 × 3: the limit is 259, so the job uses `uint16` offsets.
- 2 × 22: the limit is 537, so the job uses `uint16` offsets.

The limit is an upper bound, and `工ceilingElephino` has the proof. The folding count always uses 64
bits.
"""
from __future__ import annotations

from astToolkit import Be, Grab, Make, NodeChanger, NodeTourist, Then
from astToolkit.filesystem import parseLogicalPath2astModule
from hunterMakesPy import inclusive, oneIndexed, raiseIfNone
from hunterMakesPy.dataStructures import autoDecodingRLE
from mapFolding.dataBaskets import StateMapFolding
from mapFolding.kitAST import IfThis, Settings形
from mapFolding.kitAST.dataclasses import shatterDataclass
from mapFolding.kitAST.paths import makePathFilenameModule
from mapFolding.kitAST.theSSOT import defaultMapFolding, lookupMapFoldingEstimates
from mapFolding.kitFilesystem import getPathRootJobDEFAULT, makePathFilenameFolds
from mapFolding.oeis import getTotalFoldsKnown
from mapFolding.synthesized.initializeState import transitionOnGroupsOfFolds
from mapFolding.theSSOT import settingsPackage
from pathlib import Path, PurePosixPath
from typing import cast, TYPE_CHECKING
import ast
import dataclasses
import numpy

if TYPE_CHECKING:
	from collections.abc import Callable
	from hunterMakesPy import identifierDotAttribute
	from mapFolding.dataBaskets import StateMapFoldingSymmetric
	from mapFolding.kitAST import IngredientsFunction, IngredientsModule
	from mapFolding.kitAST.dataclasses import ShatteredDataclass
	from mapFolding.theTypes import Default, DefaultOverride, 形ArrayInteger, 形ArraySelector1D, 形ArrayTotalLeaves3D, 形TotalLeaves
	from typing import Any, TypeIs, Unpack

@dataclasses.dataclass(slots=True)
class RecipeJobTheorem2:
	"""Configure a computation job for one initialized map shape.

	(AI generated docstring)

	You can use this recipe to carry initialized state, source syntax, field metadata, output paths,
	and identifiers into job generation. Construction fills missing result and module filenames,
	decomposes the target dataclass when enough identifiers are supplied, and loads the default
	source module when `source_astModule` is `None`.
	`fromMapShape` creates a recipe from dimensions.

	Attributes
	----------
	state : StateMapFolding | StateMapFoldingSymmetric
		Initialized folding state with map dimensions and starting field values.
	totalFoldsEstimated : int = 0
		Estimated total number of folds for progress tracking.
	shatteredDataclass : ShatteredDataclass | None = None
		Decomposed field syntax used during job specialization.
	source_astModule : ast.Module | None = None
		Source module syntax from which the counting function is extracted.
	identifierCallableSource : str = defaultMapFolding['function']['counting']
		Name of the counting function to extract.
	logicalPathModuleDataclassSource : identifierDotAttribute = f'{settingsPackage.identifierPackage}.dataBaskets'
		Logical path to the dataclass module.
	identifierDataclassSource : str = defaultMapFolding['variable']['stateDataclass']
		Name of the source dataclass.
	identifierDataclassInstanceSource : str = defaultMapFolding['variable']['stateInstance']
		Instance identifier for the dataclass.
	pathPackageSource : PurePosixPath | None = defaultMapFolding['filesystem']['sourcePackage']
		Path to the source package.
	identifierPackageSource : str | None = settingsPackage.identifierPackage
		Name of the source package.
	pathPackage : PurePosixPath | None = None
		Override path for the target package.
	pathModule : PurePosixPath | None = defaultMapFolding['filesystem']['jobModule']
		Override path for the target module directory.
	fileExtension : str = settingsPackage.fileExtension
		File extension for generated modules.
	pathFilenameTotalFolds : PurePosixPath | None = None
		Path for writing fold count results.
	identifierPackage : str = ''
		Target package identifier.
	logicalPathRoot : identifierDotAttribute | None = None
		Optional logical root retained as recipe metadata.
	identifierModule : str | None = None
		Target module identifier.
	identifierCallable : str = identifierCallableSource
		Callable identifier used by the generated launcher.
	identifierDataclass : str | None = identifierDataclassSource
		Target dataclass identifier.
	identifierDataclassInstance : str | None = identifierDataclassInstanceSource
		Target dataclass instance identifier.
	logicalPathModuleDataclass : identifierDotAttribute | None = logicalPathModuleDataclassSource
		Logical path to target dataclass module.
	totalFoldsMultiplier : int = 1
		Multiplier used to convert the reported group count into total folds.
	initializationConstructor : bool = True
		Whether embedded scalar values retain their datatype constructor.

	See Also
	--------
	`fromMapShape`
		Create a recipe from map dimensions with initialized computation state.
	"""

	state: StateMapFolding | StateMapFoldingSymmetric
	"""The map folding computation state containing dimensions and initial values."""
	totalFoldsEstimated: int = 0
	"""Estimated total number of folds for progress tracking."""
	shatteredDataclass: ShatteredDataclass | None = None
	"""Deconstructed dataclass metadata for code transformation."""

#-------- Source -----------------------------------------
	source_astModule: ast.Module | None = None
	"""Parsed AST of the source module containing the generic algorithm."""
	identifierCallableSource: str = defaultMapFolding['function']['counting']
	"""Name of the counting function to extract."""

	logicalPathModuleDataclassSource: identifierDotAttribute = f'{settingsPackage.identifierPackage}.dataBaskets'
	"""Logical path to the dataclass module."""
	identifierDataclassSource: str = defaultMapFolding['variable']['stateDataclass']
	"""Name of the source dataclass."""
	identifierDataclassInstanceSource: str = defaultMapFolding['variable']['stateInstance']
	"""Instance identifier for the dataclass."""

	pathPackageSource: PurePosixPath | None = defaultMapFolding['filesystem']['sourcePackage']
	"""Path to the source package."""
	identifierPackageSource: str | None = settingsPackage.identifierPackage
	"""Name of the source package."""

#-------- Filesystem, names of physical objects ------------------------------------------
	pathPackage: PurePosixPath | None = None
	"""Override path for the target package."""
	pathModule: PurePosixPath | None = defaultMapFolding['filesystem']['jobModule']
	"""Override path for the target module directory."""
	fileExtension: str = settingsPackage.fileExtension
	"""File extension for generated modules."""
	pathFilenameTotalFolds: PurePosixPath | None = None
	"""Path for writing fold count results."""

#-------- Logical identifiers, as opposed to physical identifiers ------------------------
	identifierPackage: str = ''
	"""Target package identifier."""
	logicalPathRoot: identifierDotAttribute | None = None
	"""Logical path root; probably corresponds to physical filesystem directory."""
	identifierModule: str | None = None
	"""Target module identifier."""
	identifierCallable: str = identifierCallableSource
	"""Name of the counting function in generated module."""
	identifierDataclass: str | None = identifierDataclassSource
	"""Target dataclass identifier."""
	identifierDataclassInstance: str | None = identifierDataclassInstanceSource
	"""Target dataclass instance identifier."""
	logicalPathModuleDataclass: identifierDotAttribute | None = logicalPathModuleDataclassSource
	"""Logical path to target dataclass module."""
	totalFoldsMultiplier: int = 1
	"""Inspect the multiplier used to convert the reported group count into total folds.

	(AI generated docstring)
	"""

#-------- Datatypes ------------------------------------------

	initializationConstructor: bool = True
	"""Whether to use constructor initialization for scalar dataclass fields."""

	def _makePathFilename(self, pathRoot: PurePosixPath | None = None, logicalPathInfix: identifierDotAttribute | None = None, filenameStem: str | None = None, fileExtension: str | None = None) -> PurePosixPath:
		"""I use this to resolve output filenames from recipe fields and explicit components.

		(AI generated docstring)

		This method builds a path using `mapFolding.kitAST.paths.makePathFilenameModule`. Falsy explicit
		components fall back to recipe values. The root falls back to the current working directory
		when `self.pathPackage` is also falsy.

		Parameters
		----------
		pathRoot : PurePosixPath | None = None
			Root directory override, falling back to the recipe package path and current directory.
		logicalPathInfix : identifierDotAttribute | None = None
			Dotted directory segment placed between the root and filename.
		filenameStem : str | None = None
			Filename stem override, falling back to the recipe module identifier.
		fileExtension : str | None = None
			Suffix override, falling back to the recipe file extension.

		Returns
		-------
		pathFilename : PurePosixPath
			Resolved output path expressed with POSIX path syntax.
		"""
		pathRoot = pathRoot or self.pathPackage or PurePosixPath(Path.cwd())
		identifierModule = filenameStem or raiseIfNone(self.identifierModule)
		fileExtension = fileExtension or self.fileExtension
		return PurePosixPath(makePathFilenameModule(pathRoot, logicalPathInfix, identifierModule, fileExtension))

	@property
	def pathFilenameModule(self) -> PurePosixPath:
		"""Resolve the destination filename for the generated job module.

		(AI generated docstring)

		You can use this property to obtain the output path from the recipe module identifier and
		file extension. A configured `self.pathModule` supplies the root. Otherwise, the property
		uses `self.pathPackage` or the current working directory.

		Returns
		-------
		pathFilename : PurePosixPath
			Resolved destination for the generated source file.
		"""
		if self.pathModule is None:
			return self._makePathFilename()
		else:
			return self._makePathFilename(pathRoot=self.pathModule, logicalPathInfix=None)

	def __post_init__(self) -> None:
		"""I use this to fill source syntax, output paths, and field metadata for job recipes.

		(AI generated docstring)

		This method derives a result filename in the default job directory from `self.state.mapShape`
		with `mapFolding.kitFilesystem.makePathFilenameFolds`. Missing module identifiers use the
		result
		filename stem. Missing field metadata uses `mapFolding.kitAST.dataclasses.shatterDataclass`
		when the target identifiers are truthy. Missing source syntax loads the generated
		`mapFolding.synthesized.theorem2Numba` module.
		"""
		pathFilenameTotalFolds = makePathFilenameFolds(self.state.mapShape, PurePosixPath(getPathRootJobDEFAULT()))

		if self.pathFilenameTotalFolds is None:
			self.pathFilenameTotalFolds = pathFilenameTotalFolds

		if self.identifierModule is None:
			self.identifierModule = self.pathFilenameTotalFolds.stem

		if self.shatteredDataclass is None and self.logicalPathModuleDataclass is not None and self.identifierDataclass is not None and self.identifierDataclassInstance is not None:
			self.shatteredDataclass = shatterDataclass(self.logicalPathModuleDataclass, self.identifierDataclass, self.identifierDataclassInstance)

		if self.source_astModule is None:
			self.source_astModule = parseLogicalPath2astModule(f'{settingsPackage.identifierPackage}.{defaultMapFolding["logicalPath"]["synthetic"]}.theorem2Numba')

def fromMapShape(mapShape: tuple[形TotalLeaves, ...], **keywordArguments: Any) -> RecipeJobTheorem2:
	"""Create an initialized job recipe for the dimensions in `mapShape`.

	(AI generated docstring)

	You can use this function to prepare a `RecipeJobTheorem2` for a specific map shape.
	The function advances the state to grouped counting, selects a known fold total or an estimate,
	and sets job paths. The returned recipe supplies configuration to the job generators.

	Count Estimate
	--------------
	The estimate uses `mapFolding.oeis.getTotalFoldsKnown`, then
	`mapFolding.kitAST.theSSOT.lookupMapFoldingEstimates`, then zero.
	The total-fold multiplier is the initialized state leaf count.

	Parameters
	----------
	mapShape : tuple[形TotalLeaves, ...]
		Map dimensions used to construct and initialize the computation state.
	**keywordArguments : Any
		Additional recipe fields forwarded to the generated dataclass initializer.

	Returns
	-------
	job : RecipeJobTheorem2
		Recipe containing initialized state, job output paths, and the group-count multiplier.

	Examples
	--------
	The module `mapFolding.kitAST.codon.makeJob` uses this call.

		```python
		fromMapShape(mapShape)
		```
	"""
	state: StateMapFolding = transitionOnGroupsOfFolds(StateMapFolding(mapShape))
	totalFoldsEstimated: int = getTotalFoldsKnown(state.mapShape) or lookupMapFoldingEstimates.get(state.mapShape, 0)
	pathModule = PurePosixPath(settingsPackage.pathPackage, 'jobs')
	pathFilenameTotalFolds = makePathFilenameFolds(state.mapShape, pathModule)
	return RecipeJobTheorem2(state, pathModule=pathModule, pathFilenameTotalFolds=pathFilenameTotalFolds
		, totalFoldsEstimated=totalFoldsEstimated, totalFoldsMultiplier=state.totalLeaves, **keywordArguments)

#================== Bulk changes ======================================================================

def move_argToBody(ingredientsFunction: IngredientsFunction, job: RecipeJobTheorem2) -> IngredientsFunction:
	"""Embed state field values in a generated function body.

	(AI generated docstring)

	You can use this function to specialize `ingredientsFunction` with values from `job.state`.
	The function imports field types, removes recognized field parameters, and inserts initialization
	for recognized fields still used by the function. The original container is modified and returned.

	Field Initialization
	--------------------
	Scalar values become integers, optionally wrapped in their datatype constructor. Array values
	become array-constructor arguments. Tuple construction uses the field's annotated element type.
	Used field values are inserted at the start of the body in reverse parameter order.
	Recognized field parameters are removed from the signature.

	Parameters
	----------
	ingredientsFunction : IngredientsFunction
		Function container whose field parameters will become local initialization.
	job : RecipeJobTheorem2
		Recipe containing initialized state and decomposed field syntax.

	Returns
	-------
	ingredientsFunction : IngredientsFunction
		The original container after embedding recognized field values.

	Examples
	--------
	The module `mapFolding.kitAST.codon.makeJob` uses this call.

		```python
		move_argToBody(ingredientsCount, job)
		```
	"""
	ingredientsFunction.imports.update(raiseIfNone(job.shatteredDataclass).imports)

	boxOf_argCuzMyBrainRefusesToThink: list[ast.arg] = ingredientsFunction.astFunctionDef.args.args + ingredientsFunction.astFunctionDef.args.posonlyargs + ingredientsFunction.astFunctionDef.args.kwonlyargs
	boxOf_arg_arg: list[str] = [ast_arg.arg for ast_arg in boxOf_argCuzMyBrainRefusesToThink]
	boxOfName: list[ast.Name] = []
	NodeTourist(Be.Name, Then.appendTo(boxOfName)).visit(ingredientsFunction.astFunctionDef)
	boxOfIdentifiers: list[str] = [astName.id for astName in boxOfName]
	boxOfIdentifiersNotUsed: list[str] = list(set(boxOf_arg_arg) - set(boxOfIdentifiers))

	for ast_arg in boxOf_argCuzMyBrainRefusesToThink:
		if ast_arg.arg in raiseIfNone(job.shatteredDataclass).lookupFields:
			if ast_arg.arg in boxOfIdentifiersNotUsed:
				pass
			else:
				field = raiseIfNone(job.shatteredDataclass).lookupFields[ast_arg.arg]
				match field.constructor:
					case 'scalar':
						if job.initializationConstructor:
							ImaAnnAssign: ast.AnnAssign | ast.Assign = Make.AnnAssign(Make.Name(field.name, Make.Store()), field.astAnnotation,
								Make.Call(field.astConstructor, [Make.Constant(int(getattr(job.state, field.name)))]))
						else:
							ImaAnnAssign = Make.Assign([Make.Name(field.name, Make.Store())], Make.Constant(int(getattr(job.state, field.name))))
					case 'array':
						dataAsStrRLE: str = autoDecodingRLE(getattr(job.state, field.name), assumeAddSpaces=True)
						dataAs_astExpr: ast.expr = cast('ast.Expr', ast.parse(dataAsStrRLE).body[0]).value
						ImaAnnAssign = Make.Assign([Make.Name(field.name, Make.Store())], Make.Call(field.astConstructor,
							[dataAs_astExpr], [Make.keyword('dtype', field.astAnnotation)]))
					case 'tuple':
						boxOf_exprDOTannotation: list[ast.expr] = []
						boxOf_exprDOTvalue: list[ast.expr] = []
						for dimension in getattr(job.state, field.name):
							boxOf_exprDOTannotation.append(field.astConstructor)
							boxOf_exprDOTvalue.append(Make.Call(field.astConstructor, [Make.Constant(dimension)]))
						ImaAnnAssign = Make.AnnAssign(Make.Name(field.name, Make.Store()),
							Make.Subscript(cast('ast.Subscript', field.astAnnotation).value, Make.Tuple(boxOf_exprDOTannotation)),
							Make.Tuple(boxOf_exprDOTvalue))

				ingredientsFunction.astFunctionDef.body.insert(0, ImaAnnAssign)

			NodeChanger(IfThis.is_argIdentifier(ast_arg.arg), Then.removeIt).visit(ingredientsFunction.astFunctionDef)

	ast.fix_missing_locations(ingredientsFunction.astFunctionDef)
	return ingredientsFunction

def moveStaticArrays(job: RecipeJobTheorem2, ingredientsFunction: IngredientsFunction, ingredientsModule: IngredientsModule) -> tuple[IngredientsFunction, IngredientsModule]:
	"""Move static array initialization from a generated function to its module.

	(AI generated docstring)

	This function relocates array assignments identified by `job.shatteredDataclass`
	from `ingredientsFunction` into the epilogue of `ingredientsModule`. The generated
	module initializes these arrays at module scope so function calls can reuse the arrays.
	Both containers are modified in place and returned together.

	Assignment Selection
	--------------------
	The traversal selects `ast.Assign` nodes by the first target. For each array identifier,
	the last matching assignment is appended to the module epilogue, and matching assignments
	are removed from the function.

	Parameters
	----------
	job : RecipeJobTheorem2
		Recipe with initialized shattered-dataclass metadata. `boxOfStaticArrays`
		identifies array fields whose dataclass initialization setting is `init=False`.
	ingredientsFunction : IngredientsFunction
		Function container from `astToolkit` containing a plain assignment for every
		static array identifier, with the array name as the first assignment target.
	ingredientsModule : IngredientsModule
		Module container from `astToolkit` that receives the relocated assignments in
		the order given by `boxOfStaticArrays`.

	Returns
	-------
	ingredientsFunction : IngredientsFunction
		The original function container with all matching static array assignments removed.
	ingredientsModule : IngredientsModule
		The original module container with the final matching assignment for each array
		appended to its epilogue.

	Examples
	--------
	The computation job generator calls this function after moving arguments into the
	function body.

		```python
		ingredientsFunction = move_argToBody(ingredientsFunction, job)
		ingredientsFunction, ingredientsModule = moveStaticArrays(
			job, ingredientsFunction, ingredientsModule)
		```
	"""
	for identifier in raiseIfNone(job.shatteredDataclass).boxOfStaticArrays:
		findThis: Callable[[ast.AST], TypeIs[ast.Assign]] = IfThis.isAssignAndTargets0Is(IfThis.isNameIdentifier(identifier))
		ingredientsModule.appendEpilogue(
			statement=raiseIfNone(NodeTourist(findThis, Then.extractIt).captureLastMatch(ingredientsFunction.astFunctionDef)))
		NodeChanger(findThis, Then.removeIt).visit(ingredientsFunction.astFunctionDef)
	return ingredientsFunction, ingredientsModule

def replaceStaticScalars(job: RecipeJobTheorem2, ingredientsCount: IngredientsFunction) -> None:
	"""Replace static scalar names with values from the job state.

	(AI generated docstring)

	You can use this function to specialize `ingredientsCount` by replacing every matching name
	from `job.shatteredDataclass.boxOfStaticScalars` with the corresponding integer in `job.state`.
	The function modifies the function syntax in place and returns `None`.

	Parameters
	----------
	job : RecipeJobTheorem2
		Recipe containing initialized state and decomposed static-field metadata.
	ingredientsCount : IngredientsFunction
		Function container whose static scalar name nodes will be replaced.

	Examples
	--------
	The module `mapFolding.kitAST.codon.makeJob` uses this call.

		```python
		replaceStaticScalars(job, ingredientsCount)
		```
	"""
	for identifier in raiseIfNone(job.shatteredDataclass).boxOfStaticScalars:
		NodeChanger(IfThis.isNameIdentifier(identifier)
			, Then.replaceWith(Make.Constant(int(getattr(job.state, identifier))))
		).visit(ingredientsCount.astFunctionDef)

#================== Datatypes =======================================================================

def 工ceilingElephino(connectionGraph: 形ArrayTotalLeaves3D) -> int:
	"""Compute an upper bound of every `形Elephino` value in a count of the map that `connectionGraph` describes.

	(AI generated docstring)

	The bound holds for `gap1ndex`, `gap1ndexCeiling`, `次MiniGap`, and `gapRangeStart`, so a datatype that holds the bound can
	store them.

	Mathematics
	-----------
	The search inserts leaf `l` between the leaves 0 through `l - 1`. In one dimension, `connectionGraph` connects the leaves 0
	through `l` in pairs, except the leaves that it connects to themselves. The connections do not cross, so a connected pair
	separates the positions into two regions. The gaps of leaf `l` are in one region, which has the gap below only one leaf of
	the pair. Let `u(l)` be the number of leaves that are not in a pair. The dimension admits at most `(u(l) + l + 1) / 2` gaps.

	A kept gap is in every dimension that constrains leaf `l`. Therefore, the number of kept gaps is at most `k(l)`, the minimum
	of these limits, or `l` if no dimension constrains the leaf. The insertion uses one kept gap:

		`gapRangeStart[l] <= gapRangeStart[l - 1] + k(l) - 1`

	The candidate gaps of leaf `l` are different leaves less than `l`, and they start at `gapRangeStart[l - 1]`. Therefore,
	`gap1ndexCeiling` is at most `gapRangeStart[l - 1] + l`. The last leaf, `n`, has the largest limit:

		`gap1ndexCeiling <= (k(1) - 1) + (k(2) - 1) + ... + (k(n - 1) - 1) + n = k(1) + k(2) + ... + k(n - 1) + 1`

	`k(l) <= l`, so the bound is never more than `n * (n - 1) / 2 + 1`.

	For example, a 2 × 2 map has four leaves, and `k(1)`, `k(2)`, and `k(3)` are 1, 2, and 3. The
	bound is `1 + 2 + 3 + 1 = 7`.

	Parameters
	----------
	connectionGraph : 形ArrayTotalLeaves3D
		Connected leaf for each dimension, active leaf, and leaf.

	Returns
	-------
	ceilingElephino : int
		Upper bound of the `形Elephino` values.
	"""
	leaves: 形ArraySelector1D = numpy.arange(connectionGraph.shape[1])
	leavesUnpaired: 形ArrayInteger = numpy.tril(connectionGraph == leaves).sum(axis=2)
	gapsMaximum: 形ArraySelector1D = numpy.where(numpy.diagonal(connectionGraph, axis1=1, axis2=2) == leaves
		, leaves, (leavesUnpaired + leaves + inclusive) // 2).min(axis=0)
	return int(gapsMaximum[:-1].sum()) + oneIndexed

def 工boxOfSettings形(state: StateMapFolding, dotModule: identifierDotAttribute, 名TypeTotalFolds: str) -> list[Settings形]:
	"""Select the narrowest unsigned datatypes that hold every value of a count of the map in `state`.

	(AI generated docstring)

	The largest leaf value is `totalLeaves + 1`, the value of `leaf1ndex` when every leaf is in the folding. `工ceilingElephino`
	bounds the offsets. The caller selects the datatype of the folding count.

	Parameters
	----------
	state : StateMapFolding
		Folding state with `totalLeaves` and `connectionGraph`.
	dotModule : identifierDotAttribute
		Module that supplies the scalar datatypes. NumPy supplies the datatypes of array elements.
	名TypeTotalFolds : str
		Datatype identifier in `dotModule` for the folding count.

	Returns
	-------
	boxOfSettings形 : list[Settings形]
		Datatype substitutions for `mapFolding.kitAST.setDatatypeViaImport`.
	"""
	名TypeTotalLeaves: str = numpy.min_scalar_type(state.totalLeaves + oneIndexed).name
	名TypeElephino: str = numpy.min_scalar_type(工ceilingElephino(state.connectionGraph)).name
	return [
		Settings形(名TypeOriginal='形TotalLeaves', dotModule=dotModule, 名Type=名TypeTotalLeaves, 名TypeAlias='形TotalLeaves'),
		Settings形(名TypeOriginal='形Elephino', dotModule=dotModule, 名Type=名TypeElephino, 名TypeAlias='形Elephino'),
		Settings形(名TypeOriginal='形TotalFolds', dotModule=dotModule, 名Type=名TypeTotalFolds, 名TypeAlias='形TotalFolds'),
		Settings形(名TypeOriginal='形ArrayTotalLeaves1D', dotModule='numpy', 名Type=名TypeTotalLeaves, 名TypeAlias='形ArrayTotalLeaves1D'),
		Settings形(名TypeOriginal='形ArrayElephino1D', dotModule='numpy', 名Type=名TypeElephino, 名TypeAlias='形ArrayElephino1D'),
		Settings形(名TypeOriginal='形ArrayTotalLeaves3D', dotModule='numpy', 名Type=名TypeTotalLeaves, 名TypeAlias='形ArrayTotalLeaves3D'),
	]

#================== Launchers =======================================================================

def addLauncher(ingredientsModule: IngredientsModule, ingredientsFunction: IngredientsFunction, job: RecipeJobTheorem2, identifiers: Default | None = None, **override: Unpack[DefaultOverride]) -> None:
	"""Append a standalone counting launcher and result-file writer.

	(AI generated docstring)

	You can use this function to add timing, fold-total reporting, and file output to
	`ingredientsModule`. The function also changes the counting function return contract.
	The generated launcher runs under the module main guard and writes the configured result path.
	Both source containers are modified in place.

	Progress Counting
	-----------------
	When progress is enabled, matching count increments become updates of two through
	`numba_progress.ProgressBar`. Returns are removed and a progress argument is appended.
	The launcher multiplies the progress count by `job.totalFoldsMultiplier`.
	Otherwise, returns are replaced with the counting variable and the launcher multiplies that value.

	Parameters
	----------
	ingredientsModule : IngredientsModule
		Module container receiving launcher statements and imports.
	ingredientsFunction : IngredientsFunction
		Counting function whose returns and optional progress argument will change.
	job : RecipeJobTheorem2
		Recipe supplying state, counting metadata, estimate, multiplier, and result path.
	identifiers : Default | None = None
		Identifier defaults from `mapFolding.kitAST.theSSOT.defaultMapFolding` when omitted.
	**override : Unpack[DefaultOverride]
		`useNumbaProgressBar` enables progress counting and defaults to `False`.
		`名ProgressBar` overrides the configured progress argument identifier.

	Examples
	--------
	The module `mapFolding.kitAST.codon.makeJob` uses this call.

		```python
		addLauncher(ingredientsModule, ingredientsCount, job)
		```
	"""
	identifiers = defaultMapFolding if identifiers is None else identifiers
	ingredientsModule.imports.addImport_asStr('time')
	boxOfLauncherBody: list[ast.stmt] = [Make.Assign(
		[Make.Name('timeStart', Make.Store())]
		, Make.Call(Make.Attribute(Make.Name('time'), 'perf_counter')))]

	if override.get('useNumbaProgressBar'):  # ty: ignore[truthiness-test-of-none-union]
		名ProgressBar: str = override.get('名ProgressBar', identifiers['variable']['numbaProgressBar'])
		identifierStatusUpdate: str = 'statusUpdate'
		ingredientsModule.imports.addImportFrom_asStr('numba_progress', 'ProgressBar')
		NodeChanger(Be.arguments, Grab.argsAttribute(Then.replaceWith([
			*ingredientsFunction.astFunctionDef.args.args, Make.arg(名ProgressBar, annotation=Make.Name('ProgressBar'))
		]))).visit(ingredientsFunction.astFunctionDef.args)
		NodeChanger(
			findThis=Be.AugAssign.targetIs(IfThis.isNameIdentifier(raiseIfNone(job.shatteredDataclass).countingVariableName.id))
			, doThat=Then.replaceWith(Make.Expr(Make.Call(
				Make.Attribute(Make.Name(名ProgressBar), 'update'), [Make.Constant(2)])))
		).visit(ingredientsFunction.astFunctionDef)
		NodeChanger(Be.Return, Then.removeIt).visit(ingredientsFunction.astFunctionDef)
		NodeChanger(Be.FunctionDef, Grab.returnsAttribute(Then.replaceWith(Make.Constant(None)))).visit(ingredientsFunction.astFunctionDef)
		boxOfLauncherBody.extend([
			Make.With([Make.withitem(Make.Call(Make.Name('ProgressBar'), list_keyword=[
				Make.keyword('total', Make.Constant(job.totalFoldsEstimated // job.totalFoldsMultiplier))
				, Make.keyword('update_interval', Make.Constant(2))])
				, Make.Name(identifierStatusUpdate, Make.Store()))]
				, [Make.Expr(Make.Call(Make.Name(job.identifierCallable), [Make.Name(identifierStatusUpdate)]))])
			, Make.Assign([Make.Name('totalFolds', Make.Store())], Make.Mult.join([
				Make.Attribute(Make.Name(identifierStatusUpdate), 'n'), Make.Constant(job.totalFoldsMultiplier)]))])
	else:
		NodeChanger(Be.Return, Then.replaceWith(Make.Return(Make.Name(
			raiseIfNone(job.shatteredDataclass).countingVariableName.id)))).visit(ingredientsFunction.astFunctionDef)
		NodeChanger(Be.FunctionDef, Grab.returnsAttribute(Then.replaceWith(
			raiseIfNone(job.shatteredDataclass).countingVariableAnnotation))).visit(ingredientsFunction.astFunctionDef)
		boxOfLauncherBody.append(Make.Assign([Make.Name('totalFolds', Make.Store())]
			, Make.Mult.join([Make.Call(Make.Name(job.identifierCallable))
				, Make.Call(raiseIfNone(job.shatteredDataclass).countingVariableAnnotation, [Make.Constant(job.totalFoldsMultiplier)])
			])
		))

	boxOfLauncherBody.extend([
		Make.Expr(Make.Call(Make.Name('print'), [
			Make.Sub.join([Make.Call(Make.Attribute(Make.Name('time'), 'perf_counter')), Make.Name('timeStart')])]))
		, Make.Expr(Make.Call(Make.Name('print'), [Make.Constant(f'\n{job.state.mapShape} ='), Make.Name('totalFolds')]))
		, Make.Assign([Make.Name('writeStream', Make.Store())], Make.Call(Make.Name('open')
			, [Make.Constant(raiseIfNone(job.pathFilenameTotalFolds).as_posix()), Make.Constant('w')]
			, [Make.keyword('encoding', Make.Constant('utf-8'))]))
		, Make.Expr(Make.Call(Make.Attribute(Make.Name('writeStream'), 'write'), [
			Make.Call(Make.Name('str'), [Make.Name('totalFolds')])]))
		, Make.Expr(Make.Call(Make.Attribute(Make.Name('writeStream'), 'close')))])
	ingredientsModule.appendLauncher(statement=Make.If(
		Make.Compare(Make.Name('__name__'), [Make.Eq()], [Make.Constant('__main__')]), boxOfLauncherBody))
