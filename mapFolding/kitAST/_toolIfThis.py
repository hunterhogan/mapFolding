"""I use this module to extend state-pattern predicates for source generation.

(AI generated docstring)

This module defines comparison and control-flow predicates on Python syntax.
The exported class extends `astToolkit.IfThis` with state-attribute patterns.

Contents
--------
Classes
	IfThis
		Build predicates for state comparisons and control-flow syntax.
"""
from __future__ import annotations

from astToolkit import Be, IfThis as astToolkit_IfThis
from typing import TYPE_CHECKING, TypeGuard, TypeIs
import ast

if TYPE_CHECKING:
	from collections.abc import Callable

class IfThis(astToolkit_IfThis):
	"""Build predicates for state comparisons and control-flow syntax.

	(AI generated docstring)

	You can use these static methods to recognize comparisons involving a named state attribute,
	or conditional and loop statements using those comparisons. The class extends the predicates
	in `astToolkit.IfThis` with patterns used by the module generators.
	"""

	@staticmethod
	def isStrContaining(substring: str) -> Callable[[object], TypeGuard[str]]:
		"""Build a predicate for a `str` that contains `substring`.

		(AI generated docstring)

		You can use this method inside a field predicate, such as `Be.Constant.valueIs`, to find the
		string constants that mention an identifier. A value that is not a `str` does not match.

		Parameters
		----------
		substring : str
			Text that the value must contain.

		Returns
		-------
		predicate : Callable[[object], TypeGuard[str]]
			Callable returning `True` when the inspected value is a `str` that contains `substring`.

		Examples
		--------
		The module `mapFolding.kitAST.oeis._exportFunctions` uses this call.

			```python
			Be.Constant.valueIs(IfThis.isStrContaining(名ValuesKnown))
			```
		"""
		def workhorse(node: object) -> TypeGuard[str]:
			return isinstance(node, str) and substring in node
		return workhorse

	@staticmethod
	def matchesNeitherMeNorAnyDescendant(predicate: Callable[[ast.AST], bool]) -> Callable[[ast.AST], bool]:
		def workhorse(node: ast.AST) -> bool:
			return not any(map(predicate, ast.walk(node)))
		return workhorse

	@staticmethod
	def is0LessThanAttributeNamespaceIdentifier(namespace: str, identifier: str) -> Callable[[ast.AST], TypeGuard[ast.Compare]]:
		"""Build a predicate for `0 < namespace.identifier` syntax.

		(AI generated docstring)

		You can use this method to recognize an `ast.Compare` node with the literal
		comparison orientation shown in the summary.

		Comparison Selection
		--------------------
		The predicate checks the first operator and first comparator of the comparison.

		Parameters
		----------
		namespace : str
			Plain object name on the left of the attribute access.
		identifier : str
			Attribute identifier to match on the named object.

		Returns
		-------
		predicate : Callable[[ast.AST], TypeGuard[ast.Compare]]
			Callable returning `True` when the inspected node matches the required syntax.

		Examples
		--------
		The module `mapFolding.kitAST._toolIfThis` uses this call.

			```python
			IfThis.is0LessThanAttributeNamespaceIdentifier(namespace, identifier)
			```
		"""
		return IfThis.isAllOf(Be.Compare.leftIs(IfThis.isConstant_value(0))
					, Be.Compare.opsIs(Be.at(0, Be.Lt))
					, Be.Compare.comparatorsIs(Be.at(0, IfThis.isAttributeNamespaceIdentifier(namespace, identifier)))
				)

	@staticmethod
	def isAttributeNamespaceIdentifierLessThanOrEqual0(namespace: str, identifier: str) -> Callable[[ast.AST], TypeGuard[ast.Compare]]:
		"""Build a predicate for an attribute comparison beginning with `<=`.

		(AI generated docstring)

		You can use this method to recognize an `ast.Compare` node whose left operand is the named
		attribute and whose first operator is `<=`.

		Parameters
		----------
		namespace : str
			Plain object name on the left of the attribute access.
		identifier : str
			Attribute identifier to match on the named object.

		Returns
		-------
		predicate : Callable[[ast.AST], TypeGuard[ast.Compare]]
			Callable returning `True` for the required left operand and first operator.
		"""
		return IfThis.isAllOf(Be.Compare.leftIs(IfThis.isAttributeNamespaceIdentifier(namespace, identifier))
					, Be.Compare.opsIs(Be.at(0, Be.LtE))
				)

	@staticmethod
	def isAttributeNamespaceIdentifierGreaterThan0(namespace: str, identifier: str) -> Callable[[ast.AST], TypeGuard[ast.Compare]]:
		"""Build a predicate for `namespace.identifier > 0` syntax.

		(AI generated docstring)

		You can use this method to recognize an `ast.Compare` node with the literal
		comparison orientation shown in the summary.

		Comparison Selection
		--------------------
		The predicate checks the first operator and first comparator of the comparison.

		Parameters
		----------
		namespace : str
			Plain object name on the left of the attribute access.
		identifier : str
			Attribute identifier to match on the named object.

		Returns
		-------
		predicate : Callable[[ast.AST], TypeGuard[ast.Compare]]
			Callable returning `True` when the inspected node matches the required syntax.

		Examples
		--------
		The module `mapFolding.kitAST._toolIfThis` uses this call.

			```python
			IfThis.isAttributeNamespaceIdentifierGreaterThan0(namespace, identifier)
			```
		"""
		return IfThis.isAllOf(Be.Compare.leftIs(IfThis.isAttributeNamespaceIdentifier(namespace, identifier))
					, Be.Compare.opsIs(Be.at(0, Be.Gt))
					, Be.Compare.comparatorsIs(Be.at(0, IfThis.isConstant_value(0)))
				)

	@staticmethod
	def isIf0LessThanAttributeNamespaceIdentifier(namespace: str, identifier: str) -> Callable[[ast.AST], TypeIs[ast.If]]:
		"""Build a predicate for `if 0 < namespace.identifier` syntax.

		(AI generated docstring)

		You can use this method to recognize an `ast.If` node with the literal
		comparison orientation shown in the summary.

		Comparison Selection
		--------------------
		The predicate checks the first operator and first comparator of the comparison.

		Parameters
		----------
		namespace : str
			Plain object name on the left of the attribute access.
		identifier : str
			Attribute identifier to match on the named object.

		Returns
		-------
		predicate : Callable[[ast.AST], TypeIs[ast.If]]
			Callable returning `True` when the inspected node matches the required syntax.
		"""
		return Be.If.testIs(IfThis.is0LessThanAttributeNamespaceIdentifier(namespace, identifier))

	@staticmethod
	def isIfAttributeNamespaceIdentifierGreaterThan0(namespace: str, identifier: str) -> Callable[[ast.AST], TypeIs[ast.If]]:
		"""Build a predicate for `if namespace.identifier > 0` syntax.

		(AI generated docstring)

		You can use this method to recognize an `ast.If` node with the literal
		comparison orientation shown in the summary.

		Comparison Selection
		--------------------
		The predicate checks the first operator and first comparator of the comparison.

		Parameters
		----------
		namespace : str
			Plain object name on the left of the attribute access.
		identifier : str
			Attribute identifier to match on the named object.

		Returns
		-------
		predicate : Callable[[ast.AST], TypeIs[ast.If]]
			Callable returning `True` when the inspected node matches the required syntax.

		Examples
		--------
		The module `mapFolding.kitAST.mapFolding._count` uses this call.

			```python
			IfThis.isIfAttributeNamespaceIdentifierGreaterThan0(名dataclassInstance, 'leaf1ndex')
			```
		"""
		return Be.If.testIs(IfThis.isAttributeNamespaceIdentifierGreaterThan0(namespace, identifier))

	@staticmethod
	def isWhile0LessThanAttributeNamespaceIdentifier(namespace: str, identifier: str) -> Callable[[ast.AST], TypeIs[ast.While]]:
		"""Build a predicate for `while 0 < namespace.identifier` syntax.

		(AI generated docstring)

		You can use this method to recognize an `ast.While` node with the literal
		comparison orientation shown in the summary.

		Comparison Selection
		--------------------
		The predicate checks the first operator and first comparator of the comparison.

		Parameters
		----------
		namespace : str
			Plain object name on the left of the attribute access.
		identifier : str
			Attribute identifier to match on the named object.

		Returns
		-------
		predicate : Callable[[ast.AST], TypeIs[ast.While]]
			Callable returning `True` when the inspected node matches the required syntax.

		Examples
		--------
		The module `mapFolding.kitAST.matrixMeanders.makeModules` uses this call.

			```python
			IfThis.isWhile0LessThanAttributeNamespaceIdentifier(名DataclassInstance, 'boundary')
			```
		"""
		return Be.While.testIs(IfThis.is0LessThanAttributeNamespaceIdentifier(namespace, identifier))

	@staticmethod
	def isWhileAttributeNamespaceIdentifierGreaterThan0(namespace: str, identifier: str) -> Callable[[ast.AST], TypeIs[ast.While]]:
		"""Build a predicate for `while namespace.identifier > 0` syntax.

		(AI generated docstring)

		You can use this method to recognize an `ast.While` node with the literal
		comparison orientation shown in the summary.

		Comparison Selection
		--------------------
		The predicate checks the first operator and first comparator of the comparison.

		Parameters
		----------
		namespace : str
			Plain object name on the left of the attribute access.
		identifier : str
			Attribute identifier to match on the named object.

		Returns
		-------
		predicate : Callable[[ast.AST], TypeIs[ast.While]]
			Callable returning `True` when the inspected node matches the required syntax.

		Examples
		--------
		The module `mapFolding.kitAST.mapFolding._count` uses this call.

			```python
			IfThis.isWhileAttributeNamespaceIdentifierGreaterThan0(名dataclassInstance, 'leaf1ndex')
			```
		"""
		return Be.While.testIs(IfThis.isAttributeNamespaceIdentifierGreaterThan0(namespace, identifier))
