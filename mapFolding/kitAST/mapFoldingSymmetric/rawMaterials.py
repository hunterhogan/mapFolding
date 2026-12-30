"""Access reusable filter-call and count-adjustment syntax.

(AI generated docstring)

You can use this module to obtain reusable Python syntax nodes. Importing the module
loads and extracts `mapFolding.algorithms.foldsSymmetric.filterAsymmetricFolds`
and creates call and assignment nodes using the configured state identifiers.

Contents
--------
Variables
	adjustTotalFolds
		Access a statement that halves the symmetric count with upward rounding.
	ExprCallFilterAsymmetricFolds_leafBelow
		Access a filter call with the generated `leafBelow` name.
	ExprCallFilterAsymmetricFoldsState
		Access a filter call with the configured state name.
	ExprCallFilterAsymmetricFoldsStateDot_leafBelow
		Access a filter call with the state `leafBelow` attribute.
	foldsSymmetricIncrementCount
		Access an assignment that updates state through the symmetry filter.
	FunctionDef_filterAsymmetricFolds
		Access the extracted symmetry-filter function definition.
"""
from __future__ import annotations

from astToolkit import Make
from astToolkit.changeDef import extractFunctionDef
from hunterMakesPy import raiseIfNone
from mapFolding.kitAST.paths import getModule
from mapFolding.kitAST.theSSOT import defaultMapFoldingSymmetric
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	import ast

FunctionDef_filterAsymmetricFolds: ast.FunctionDef = raiseIfNone(extractFunctionDef(getModule(defaultMapFoldingSymmetric['module']['algorithmSource'], defaultMapFoldingSymmetric['logicalPath']['algorithm']), defaultMapFoldingSymmetric['function']['filterAsymmetricFolds']))
"""Insert the extracted symmetry-filter function into generated modules."""

foldsSymmetricIncrementCount: ast.stmt = Make.Assign(
	[Make.Name(defaultMapFoldingSymmetric['variable']['stateInstance'], Make.Store())]
	, value=Make.Call(Make.Name(defaultMapFoldingSymmetric['function']['filterAsymmetricFolds'])
		, [Make.Name(defaultMapFoldingSymmetric['variable']['stateInstance'])]))
"""Replace a generated count increment with a symmetry-filter assignment."""

adjustTotalFolds: ast.stmt = Make.Assign(
	[Make.Attribute(Make.Name(defaultMapFoldingSymmetric['variable']['stateInstance']), defaultMapFoldingSymmetric['variable']['counting'], context=Make.Store())]
	, value=Make.FloorDiv.join([
		Make.Add.join([
			Make.Attribute(Make.Name(defaultMapFoldingSymmetric['variable']['stateInstance']), defaultMapFoldingSymmetric['variable']['counting'])
			, Make.Constant(1)])
		, Make.Constant(2)]))
"""Halve the generated symmetric-fold total with upward rounding."""

ExprCallFilterAsymmetricFolds_leafBelow: ast.Expr = Make.Expr(Make.Call(Make.Name(defaultMapFoldingSymmetric['function']['filterAsymmetricFolds']), listParameters=[Make.Name('leafBelow')]))
"""Call the symmetry filter with the generated `leafBelow` name."""
ExprCallFilterAsymmetricFoldsState: ast.Expr = Make.Expr(Make.Call(Make.Name(defaultMapFoldingSymmetric['function']['filterAsymmetricFolds']), listParameters=[Make.Name(defaultMapFoldingSymmetric['variable']['stateInstance'])]))
"""Call the symmetry filter with the generated state name."""
ExprCallFilterAsymmetricFoldsStateDot_leafBelow: ast.Expr = Make.Expr(Make.Call(Make.Name(defaultMapFoldingSymmetric['function']['filterAsymmetricFolds']), listParameters=[Make.Attribute(Make.Name(defaultMapFoldingSymmetric['variable']['stateInstance']), 'leafBelow')]))
"""Call the symmetry filter with `leafBelow` from the generated state name."""
