"""Overwrite OEIS modules and data."""
from __future__ import annotations

from mapFolding.kitAST.oeis.makeModules import makeModulesOEIS
from mapFolding.oeis import update_oeisdata

update_oeisdata()
makeModulesOEIS()
