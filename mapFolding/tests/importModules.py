"""Import each module of a package while some import names are absent, and write the name that each failed import lacks.

`mapFolding.tests.conftest.commandImport` makes the command that runs this program in a new interpreter. The arguments are the
directory that contains the package, the name of the package, and the absent import names.

The program imports only the standard library, and the command gives the path of the program. The option `-m` would import
the package before the program makes the import names absent.

The program writes one JSON object to `sys.stdout`: the name of each module that does not import, and the import name that the
module lacks. For each of those modules, the program writes to `sys.stderr` the source line of the import that failed, which
can be in another module.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from importlib import import_module
from importlib.machinery import PathFinder
from operator import attrgetter, itemgetter, methodcaller
from pkgutil import walk_packages
from typing import override, TYPE_CHECKING
import json
import sys
import traceback

if TYPE_CHECKING:
	from _typeshed.importlib import MetaPathFinderProtocol
	from collections.abc import Sequence
	from importlib.machinery import ModuleSpec
	from types import ModuleType

if __name__ == '__main__':
	sys.path[0], identifierPackage, *importsAbsent = sys.argv[1:]

	class PathFinderAbsent(PathFinder):
		"""Find no module for an import name in `importsAbsent`, so Python raises the same exception as for a missing distribution.

		(AI generated docstring)

		An editable installation can add its own finder to `sys.meta_path`, so this class replaces every finder, and asks each of them,
		in order, for the other import names.
		"""

		@classmethod
		@override
		def find_spec(cls, fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None) -> ModuleSpec | None:
			spec: ModuleSpec | None = None
			if fullname not in importsAbsent:
				spec = next(filter(None, map(methodcaller('find_spec', fullname, path, target), boxOfFinders)), None)
			return spec

	boxOfFinders: list[MetaPathFinderProtocol] = [*sys.meta_path]
	sys.meta_path[:] = [PathFinderAbsent]
	package: ModuleType = import_module(identifierPackage)
	boxOfModule: list[str] = [*map(attrgetter('name'), walk_packages(package.__path__, f'{identifierPackage}.'))]
	with ThreadPoolExecutor(max_workers=1) as executor:
		lookupException: dict[str, BaseException] = dict(filter(itemgetter(1), zip(boxOfModule
			, map(Future.exception, [*map(partial(executor.submit, import_module), boxOfModule)]), strict=True)))
	deque(map(partial(traceback.print_exception, limit=-1), lookupException.values()), maxlen=0)
	json.dump(dict(zip(lookupException, map(attrgetter('name'), lookupException.values()), strict=True)), sys.stdout)
