"""The tools of the structure-from-embeddings toolbox as data, and the command lines they run.

Standard library only, importable by ArcGIS Pro's Python and tested without
ArcGIS: no arcpy and no structure_from_embeddings. The toolbox
(``structure-from-embeddings.pyt``) imports this folder, which sits beside
it, as ``sfe_tools`` and builds one class per tool from ``TOOLS``; it uses
arcpy only to read parameters, export geometry, show messages and add layers
(``sfe_edge``). Its modules, from the bottom up:

- ``registry``: ``TOOLS`` (each tool's label, toolset, help and parameters,
  with their Pro types, defaults and filters) and the values they share;
- ``products``: the records beside a product, sheet titles, layer names;
- ``command_lines``: ``calls``, the argument lists of the package commands a
  tool runs, which the runner (``sfe_runner``) starts as ``<python> -m
  structure_from_embeddings.cli <argv>``, and where a tool's files go;
- ``dialogs``: the defaults, value lists and derived values a dialog opens
  with and fills in, from the caches that tool 0.1 writes in
  ``<workspace>/cache/lists`` (`list_cache`);
- ``tables``: the header and hazard types of a mapping table, and its checks;
- ``checks``: ``check``, the messages of a tool's validation;
- ``parameter_help``: the help of every parameter, and ``metadata`` the
  ``.pyt.xml`` files that carry it (and each tool's description) to Pro.

The public names of every module are names of this package, so the toolbox,
the edge and the tests read them all as ``tools.<name>``. The dialogs start
no process and make no request.
"""

from .checks import *  # noqa: F403 - the package's names are the public names of its modules
from .command_lines import *  # noqa: F403
from .dialogs import *  # noqa: F403
from .metadata import *  # noqa: F403
from .parameter_help import *  # noqa: F403
from .products import *  # noqa: F403
from .registry import *  # noqa: F403
from .tables import *  # noqa: F403
