"""Write specialized counting jobs and compile source on Linux.

(AI generated docstring)

You can use this module to embed state values and insert datatype conversions for generated
counting jobs. `mapFolding.kitAST.RecipeJob.工boxOfSettings形` selects the datatypes for the map
shape. On Linux, generation also calls `mapFolding.kitAST.linux.toCodon`.

Contents
--------
Functions
	makeJob
		Write a specialized counting job and compile the source on Linux.
	variableCompatibility
		Insert datatype conversions around selected field operations.
"""
from __future__ import annotations

from astToolkit import Be, Grab, Make, NodeChanger, Then
from humpyToolz import complement
from hunterMakesPy import raiseIfNone
from mapFolding.kitAST import (
	astModuleToIngredientsFunction, IfThis, IngredientsFunction, IngredientsModule, MakeCall, setDatatypeViaImport)
from mapFolding.kitAST.RecipeJob import addLauncher, fromMapShape, move_argToBody, RecipeJobTheorem2, replaceStaticScalars, 工boxOfSettings形
from pathlib import Path
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
	from collections.abc import Callable
	from mapFolding.theTypes import 形TotalLeaves
	from pathlib import PurePosixPath
	import ast

def makeJob(job: RecipeJobTheorem2) -> PurePosixPath:
	"""Write a specialized counting job and compile the source on Linux.

	(AI generated docstring)

	You can use this function to specialize `job` by embedding state values, inserting datatype
	conversions, replacing datatype imports, and adding a standalone launcher.
	The function writes the Python source. On Linux, the function also calls
	`mapFolding.kitAST.linux.toCodon`, which rewrites that source and builds an executable.
	The function returns the configured source path on every platform.

	Parameters
	----------
	job : RecipeJobTheorem2
		Initialized recipe with source syntax, field metadata, and job output paths.

	Returns
	-------
	pathFilenameModule : PurePosixPath
		Configured Python source path; the Linux executable has the source suffix removed.

	Examples
	--------
	The module `mapFolding.kitAST.codon.makeJob` uses this call.

		```python
		makeJob(fromMapShape(mapShape))
		```
	"""
	ingredientsCount: IngredientsFunction = astModuleToIngredientsFunction(raiseIfNone(job.source_astModule), job.identifierCallableSource)
	NodeChanger(Be.FunctionDef, Grab.decorator_listAttribute(Then.replaceWith([]))).visit(ingredientsCount.astFunctionDef)

	replaceStaticScalars(job, ingredientsCount)

	ingredientsModule = IngredientsModule()
	addLauncher(ingredientsModule, ingredientsCount, job)
	ingredientsCount = variableCompatibility(ingredientsCount, job)
	ingredientsCount = move_argToBody(ingredientsCount, job)

	ingredientsCount, ingredientsModule = setDatatypeViaImport(ingredientsCount, ingredientsModule, 工boxOfSettings形(job.state, 'numpy', 'uint64'))

	ingredientsModule.appendIngredientsFunction(ingredientsCount)

	ingredientsModule.write_astModule(job.pathFilenameModule)

	if sys.platform == 'linux':
		from mapFolding.kitAST.linux import toCodon  # ruff: ignore[import-outside-top-level]
		toCodon(Path(job.pathFilenameModule))

	return job.pathFilenameModule

def variableCompatibility(ingredientsFunction: IngredientsFunction, job: RecipeJobTheorem2) -> IngredientsFunction:
	"""Insert datatype conversions around selected field operations.

	(AI generated docstring)

	You can use this function to adapt `ingredientsFunction` for compiled execution by using
	field annotations from `job`. The function inserts conversions in selected assignments,
	arithmetic operands, comparisons, and indices. The original function container is modified
	in place and returned.

	Conversion Selection
	--------------------
	Matching augmented assignments and constant-valued assignments wrap the assigned value in
	the field annotation constructor. Binary operations with a matching left operand wrap the
	right operand. Matching subscripts convert one index, or each tuple index, with `int`.

	In a comparison, the function converts the operand on the other side of the matching field.
	When the field is the left operand, the function wraps the right operand. When the field is
	the right operand, the function wraps the left operand only if the left operand is a constant,
	as in `4 < leaf1ndex`. In a chained comparison, such as `0 < leaf1ndex < 4`, the function
	examines only the first two operands.

	Parameters
	----------
	ingredientsFunction : IngredientsFunction
		Function container whose field operations will receive conversions.
	job : RecipeJobTheorem2
		Recipe containing annotated field arguments in decomposed dataclass metadata.

	Returns
	-------
	ingredientsFunction : IngredientsFunction
		The original container holding the transformed function syntax.

	Examples
	--------
	The module `mapFolding.kitAST.codon.makeJob` uses this call.

		```python
		variableCompatibility(ingredientsCount, job)
		```
	"""
	callInt = MakeCall(Make.Name('int'))
	for ast_arg in raiseIfNone(job.shatteredDataclass).boxOf_argAnnotated:
		findThis: Callable[[ast.AST], bool] = IfThis.isNestedNameIdentifier(ast_arg.arg)
		callAnnotation = MakeCall(raiseIfNone(ast_arg.annotation))

	#-------- `identifier` is target of Augmented Assignment. -----------------
		NodeChanger(Be.AugAssign.targetIs(findThis), Grab.valueAttribute(callAnnotation)).visit(ingredientsFunction.astFunctionDef)

	#-------- `identifier` is target of Assignment and value is Constant. -----
		NodeChanger(Be.Assign.targetsIs(Be.at(0, findThis))
			, NodeChanger(Be.Assign.valueIs(Be.Constant), Grab.valueAttribute(callAnnotation)).visit
		).visit(ingredientsFunction.astFunctionDef)

	#-------- `identifier` - 1. ----------------------------------------------
		NodeChanger(Be.BinOp.leftIs(findThis), Grab.rightAttribute(callAnnotation)).visit(ingredientsFunction.astFunctionDef)

	#-------- `identifier` in Comparison. -------------------------------------
		NodeChanger(Be.Compare.leftIs(findThis), Grab.comparatorsAttribute(Grab.index(0, callAnnotation))).visit(ingredientsFunction.astFunctionDef)

	#-------- Constant in Comparison with `identifier`. -----------------------
		NodeChanger(Be.Compare.comparatorsIs(Be.at(0, findThis))
			, NodeChanger(Be.Compare.leftIs(Be.Constant), Grab.leftAttribute(callAnnotation)).visit
		).visit(ingredientsFunction.astFunctionDef)

	#-------- `identifier` has exactly one index value. -----------------------
		NodeChanger(IfThis.isAllOf(Be.Subscript.valueIs(findThis), Be.Subscript.sliceIs(complement(Be.Tuple)))
			, Grab.sliceAttribute(callInt)
		).visit(ingredientsFunction.astFunctionDef)

	#-------- `identifier` has multiple index values. -------------------------
		NodeChanger(IfThis.isAllOf(Be.Subscript.valueIs(findThis), Be.Subscript.sliceIs(Be.Tuple))
			, Grab.sliceAttribute(Grab.eltsAttribute(callInt.makeCalls))
		).visit(ingredientsFunction.astFunctionDef)

	return ingredientsFunction

if __name__ == '__main__':
	mapShape: tuple[形TotalLeaves, ...] = (2, 14)
	makeJob(fromMapShape(mapShape))
