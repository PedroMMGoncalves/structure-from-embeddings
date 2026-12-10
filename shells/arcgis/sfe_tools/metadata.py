"""The ``.pyt.xml`` files beside the toolbox, from the registry: where ArcGIS Pro reads a tool's help.

Pro shows a parameter's ``dialogReference`` when the pointer rests on the
parameter's information icon, and a tool's ``summary`` at the top of its
help. ``metadata_files`` gives each file's name and text, written without
a date so that the same registry gives the same bytes. The files are not in
the repository: the toolbox writes them beside itself when Pro opens it
(``write_help``), so the help always follows the registry.

The files are written as Pro writes them (tabs, CRLF line ends, the toolbox
titled by its file name, no empty toolsets): Pro rewrites them when it opens
the toolbox, and then adds its date stamp (``PRO_STAMP``) and writes the
values of the user's lists as the expression of a parameter that has one;
``as_written`` undoes both, so a file Pro has rewritten is not written again.
"""

from __future__ import annotations

import re
from html import escape as html_escape
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from .parameter_help import PARAMETER_HELP
from .registry import TOOLBOX_ALIAS, TOOLBOX_NAME, TOOLS, Param, Tool

HELP_PATH = r"c:\program files\arcgis\pro\Resources\Help\gp"  # as Pro writes it in the files it makes
# the date stamp Pro adds at the end of <Esri> in a file it rewrites: <ModDate>20261210</ModDate><ModTime>132828</ModTime>
PRO_STAMP = re.compile(r"\n\t\t<ModDate>\d*</ModDate><ModTime>\d*</ModTime></Esri>")
PARAM_TAG = re.compile(r'(<param name="([^"]*)"[^>]*? type="(Required|Optional)"[^>]*? expression=")([^"]*)(")')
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
        "direction": param.direction,
        "datatype": "Multiple Value" if param.multivalue else " or ".join(TYPE_NAMES[t] for t in types),
        "expression": param.name if param.required else "{" + param.name + "}",
    }
    help_text = escape(_rich(PARAMETER_HELP[tool.key][param.name]))
    opened = " ".join(f"{key}={quoteattr(value)}" for key, value in attributes.items())
    return (f"\t\t\t<param {opened}>\n\t\t\t\t<dialogReference>{help_text}</dialogReference>\n"
            f"\t\t\t\t<pythonReference>{help_text}</pythonReference>\n\t\t\t</param>\n")


def _document(body: str, title: str, purpose: str, kind: str) -> str:
    return (
        '<?xml version="1.0"?>\n<metadata xml:lang="en">\n'
        "\t<Esri>\n\t\t<ArcGISFormat>1.0</ArcGISFormat>\n\t\t<SyncOnce>TRUE</SyncOnce>\n\t</Esri>\n"
        f"{body}\t<dataIdInfo>\n\t\t<idCitation>\n\t\t\t<resTitle>{escape(title)}</resTitle>\n\t\t</idCitation>\n"
        f"\t\t<idPurp>{escape(purpose)}</idPurp>\n\t</dataIdInfo>\n"
        f"\t<distInfo>\n\t\t<distributor>\n\t\t\t<distorFormat>\n\t\t\t\t<formatName>{kind}</formatName>\n"
        "\t\t\t</distorFormat>\n\t\t</distributor>\n\t</distInfo>\n</metadata>\n"
    )


def as_written(text: str) -> str:
    """The text of a file Pro has rewritten as the registry writes it: without Pro's date stamp, and with each
    parameter's expression its name (``{name}`` when optional) where Pro wrote the values of the user's list."""
    text = PRO_STAMP.sub("\n\t</Esri>", text)
    return PARAM_TAG.sub(lambda m: m[1] + (m[2] if m[3] == "Required" else "{" + m[2] + "}") + m[5], text)


def tool_metadata(tool: Tool) -> str:
    """The ``.pyt.xml`` of one tool: its summary and the help of each parameter."""
    params = "".join(_param(tool, param) for param in tool.parameters)
    body = (f"\t<tool name={quoteattr(tool.name)} displayname={quoteattr(tool.label)} "
            f"toolboxalias={quoteattr(TOOLBOX_ALIAS)} xmlns=\"\">\n"
            f"\t\t<arcToolboxHelpPath>{escape(HELP_PATH)}</arcToolboxHelpPath>\n"
            f"\t\t<parameters>\n{params}\t\t</parameters>\n"
            f"\t\t<summary>{escape(_rich(tool.description))}</summary>\n\t</tool>\n")
    return _document(body, tool.label, tool.description, "ArcToolbox Tool")


def toolbox_metadata() -> str:
    """The ``.pyt.xml`` of the toolbox itself: its name, alias and summary, titled by its file name as Pro titles
    it (the dialogs show ``TOOLBOX_LABEL`` from the toolbox class)."""
    body = (f"\t<toolbox name={quoteattr(TOOLBOX_NAME)} alias={quoteattr(TOOLBOX_ALIAS)}>\n"
            f"\t\t<arcToolboxHelpPath>{escape(HELP_PATH)}</arcToolboxHelpPath>\n\t</toolbox>\n")
    return _document(body, TOOLBOX_NAME, TOOLBOX_SUMMARY, "ArcToolbox Toolbox")


def metadata_files() -> dict[str, str]:
    """Each ``.pyt.xml`` beside the toolbox by file name: the toolbox's, then one per tool in the user's order."""
    files = {f"{TOOLBOX_NAME}.pyt.xml": toolbox_metadata()}
    files.update({f"{TOOLBOX_NAME}.{tool.name}.pyt.xml": tool_metadata(tool) for tool in TOOLS.values()})
    return files


def write_help(folder: str | Path) -> list[str]:
    """Write into ``folder`` (the toolbox's) each ``.pyt.xml`` that is missing or differs from the registry, and
    give their names. A file Pro has rewritten is left as it is when only Pro's additions differ."""
    written = []
    for name, text in metadata_files().items():
        path = Path(folder) / name
        try:
            if as_written(path.read_text(encoding="utf-8")) == text:
                continue
        except (OSError, UnicodeDecodeError):
            pass
        path.write_text(text, encoding="utf-8", newline="\r\n")  # CRLF, as Pro writes them
        written.append(name)
    return written
