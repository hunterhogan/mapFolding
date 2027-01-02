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

foldsSymmetricIncrementCount: ast.stmt = Make.Assign(
	[Make.Name(defaultMapFoldingSymmetric['variable']['stateInstance'], Make.Store())]
	, value=Make.Call(Make.Name(defaultMapFoldingSymmetric['function']['filterAsymmetricFolds'])
		, [Make.Name(defaultMapFoldingSymmetric['variable']['stateInstance'])]))

adjustTotalFolds: ast.stmt = Make.Assign(
	[Make.Attribute(Make.Name(defaultMapFoldingSymmetric['variable']['stateInstance']), defaultMapFoldingSymmetric['variable']['counting'], context=Make.Store())]
	, value=Make.FloorDiv.join([
		Make.Add.join([
			Make.Attribute(Make.Name(defaultMapFoldingSymmetric['variable']['stateInstance']), defaultMapFoldingSymmetric['variable']['counting'])
			, Make.Constant(1)])
		, Make.Constant(2)]))

ExprCallFilterAsymmetricFolds_leafBelow: ast.Expr = Make.Expr(Make.Call(Make.Name(defaultMapFoldingSymmetric['function']['filterAsymmetricFolds']), listParameters=[Make.Name('leafBelow')]))
ExprCallFilterAsymmetricFoldsState: ast.Expr = Make.Expr(Make.Call(Make.Name(defaultMapFoldingSymmetric['function']['filterAsymmetricFolds']), listParameters=[Make.Name(defaultMapFoldingSymmetric['variable']['stateInstance'])]))
ExprCallFilterAsymmetricFoldsStateDot_leafBelow: ast.Expr = Make.Expr(Make.Call(Make.Name(defaultMapFoldingSymmetric['function']['filterAsymmetricFolds']), listParameters=[Make.Attribute(Make.Name(defaultMapFoldingSymmetric['variable']['stateInstance']), 'leafBelow')]))
