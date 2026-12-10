"""The ``.pyt.xml`` files beside the toolbox, from the registry: where ArcGIS Pro reads a tool's help.

Pro shows a parameter's ``dialogReference`` when the pointer rests on the
parameter's information icon, and a tool's ``summary`` at the top of its
help. ``metadata_files`` gives each file's name and text, written without
a date so that the same registry gives the same bytes;
``scripts/toolbox_help.py`` writes them, and a test holds the files in the
repository equal to what the registry gives.
"""

from __future__ import annotations

from html import escape as html_escape
from xml.sax.saxutils import escape, quoteattr

from .parameter_help import PARAMETER_HELP
from .registry import TOOLBOX_ALIAS, TOOLBOX_LABEL, TOOLBOX_NAME, TOOLS, Param, Tool

HELP_PATH = r"c:\program files\arcgis\pro\Resources\Help\gp"  # as Pro writes it in the files it makes
TOOLBOX_SUMMARY = (
    "Structure and structural fire hazard maps of your polygon study area and year, on 40 m cells, from satellite "
    "embeddings and a model calibrated on airborne LiDAR, each with a one-page map sheet. Run 0.1 Check Settings "
    "first; the tools are numbered in the order of a first map."
)
# the names Pro gives the parameter types in its metadata
TYPE_NAMES = {
    "GPString": "String", "GPLong": "Long", "GPDouble": "Double", "GPBoolean": "Boolean", "DEFile": "File",
    "DEFolder": "Folder", "GPFeatureLayer": "Feature Layer", "Field": "Field", "DERasterDataset": "Raster Dataset",
    "GPCoordinateSystem": "Coordinate System", "GPEncryptedString": "Encrypted String",
}


def _rich(text: str) -> str:
    """A text as the HTML fragment Pro keeps in its help elements (escaped once more by the XML writer)."""
    return f'<DIV STYLE="text-align:Left;"><P><SPAN>{html_escape(text, quote=False)}</SPAN></P></DIV>'


def _param(tool: Tool, param: Param) -> str:
    """One ``<param>``: its name, label, kind, direction, type and help, as Pro writes the element."""
    types = param.datatype if isinstance(param.datatype, tuple) else (param.datatype,)
    attributes = {
        "name": param.name, "displayname": param.label, "type": "Required" if param.required else "Optional",
        "direction": param.direction, "datatype": "; ".join(TYPE_NAMES[t] for t in types),
        "expression": param.name if param.required else "{" + param.name + "}",
    }
    help_text = escape(_rich(PARAMETER_HELP[tool.key][param.name]))
    opened = " ".join(f"{key}={quoteattr(value)}" for key, value in attributes.items())
    return (f"      <param {opened}>\n        <dialogReference>{help_text}</dialogReference>\n"
            f"        <pythonReference>{help_text}</pythonReference>\n      </param>\n")


def _document(body: str, title: str, purpose: str, kind: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<metadata xml:lang="en">\n'
        "  <Esri>\n    <ArcGISFormat>1.0</ArcGISFormat>\n    <SyncOnce>TRUE</SyncOnce>\n  </Esri>\n"
        f"{body}  <dataIdInfo>\n    <idCitation>\n      <resTitle>{escape(title)}</resTitle>\n    </idCitation>\n"
        f"    <idPurp>{escape(purpose)}</idPurp>\n  </dataIdInfo>\n"
        f"  <distInfo>\n    <distributor>\n      <distorFormat>\n        <formatName>{kind}</formatName>\n"
        "      </distorFormat>\n    </distributor>\n  </distInfo>\n</metadata>\n"
    )


def tool_metadata(tool: Tool) -> str:
    """The ``.pyt.xml`` of one tool: its summary and the help of each parameter."""
    params = "".join(_param(tool, param) for param in tool.parameters)
    body = (f"  <tool name={quoteattr(tool.name)} displayname={quoteattr(tool.label)} "
            f"toolboxalias={quoteattr(TOOLBOX_ALIAS)} xmlns=\"\">\n"
            f"    <arcToolboxHelpPath>{escape(HELP_PATH)}</arcToolboxHelpPath>\n"
            f"    <parameters>\n{params}    </parameters>\n"
            f"    <summary>{escape(_rich(tool.description))}</summary>\n  </tool>\n")
    return _document(body, tool.label, tool.description, "ArcToolbox Tool")


def toolbox_metadata() -> str:
    """The ``.pyt.xml`` of the toolbox itself: its name, alias and summary."""
    body = (f"  <toolbox name={quoteattr(TOOLBOX_NAME)} alias={quoteattr(TOOLBOX_ALIAS)}>\n"
            f"    <arcToolboxHelpPath>{escape(HELP_PATH)}</arcToolboxHelpPath>\n    <toolsets/>\n  </toolbox>\n")
    return _document(body, TOOLBOX_LABEL, TOOLBOX_SUMMARY, "ArcToolbox Toolbox")


def metadata_files() -> dict[str, str]:
    """Each ``.pyt.xml`` beside the toolbox by file name: the toolbox's, then one per tool in the user's order."""
    files = {f"{TOOLBOX_NAME}.pyt.xml": toolbox_metadata()}
    files.update({f"{TOOLBOX_NAME}.{tool.name}.pyt.xml": tool_metadata(tool) for tool in TOOLS.values()})
    return files
