"""The help of the version 1 toolbox: a text on every parameter, carried to ArcGIS Pro by the .pyt.xml files."""

from __future__ import annotations

import html
import re
import subprocess
import xml.etree.ElementTree as ElementTree
from pathlib import Path

from .toolbox_helpers import load_helper

ROOT = Path(__file__).resolve().parents[1]
SHELL = ROOT / "shells" / "arcgis"
tools = load_helper("sfe_tools")


def test_every_parameter_of_every_tool_has_a_short_plain_help() -> None:  # Phase C, C1
    """No parameter had a help text: Device cuda, Typology own/project/file, Ground classes 2 and the empty
    forest field of 3.3 went unexplained. Each now has one or two plain sentences, and nothing else is listed."""
    assert list(tools.PARAMETER_HELP) == list(tools.TOOLS)
    for key, tool in tools.TOOLS.items():
        texts = tools.PARAMETER_HELP[key]
        assert list(texts) == [p.name for p in tool.parameters], key  # every parameter, in the dialog's order
        for name, text in texts.items():
            assert 20 <= len(text) <= 330 and text.endswith(".") and text[0].isupper(), (key, name, text)
            assert "SPEC" not in text and "[tbv]" not in text, (key, name)
    # the words of the audit's examples are explained where they are asked for
    assert "graphics card" in tools.PARAMETER_HELP["0.1"]["device"]
    assert all(word in tools.PARAMETER_HELP["2.1"]["typology"] for word in ("own", "project", "file"))
    assert "ground class" in tools.PARAMETER_HELP["1.3"]["ground"]
    assert "Empty" in tools.PARAMETER_HELP["3.3"]["forest_field"] and "ready-made" in tools.PARAMETER_HELP["3.3"]["table"]
    assert f"{tools.MAX_DOWNLOAD_GB:g} GB" in tools.PARAMETER_HELP["1.4"]["allow_above_budget"]
    for key, tool in tools.TOOLS.items():  # an output the dialog fills says what empty gives; a required one
        for param in tool.parameters:        # cannot be empty, so its help gives no empty value
            if param.direction == "Output":
                assert ("Empty:" in tools.PARAMETER_HELP[key][param.name]) is not param.required, (key, param.name)


def test_the_help_says_what_the_commands_do() -> None:  # Phase C, C1 review
    """The help said what the commands do not: an empty grid CRS gave the UTM zone (the commands take the grid
    CRS of the provider with the largest share first, EPSG:3763 in mainland Portugal), a cell took the forest
    type of the polygon its centre lies in (it takes the type that covers most of its 10 m pixels), Test
    connections left out the provider indexes it asks, and 2.1's required output named an empty value and the
    family chosen (it is filled when the dialog opens, with the family auto picks)."""
    help_ = tools.PARAMETER_HELP
    for key in ("1.1", "3.1", "3.3"):
        assert "LiDAR provider with the largest share" in help_[key]["grid_crs"], key
    for key in ("3.3", "3.4"):
        assert "covers most of its 10 m pixels" in help_[key]["forest"], key
        assert "centre" not in help_[key]["forest"], key
    assert "LiDAR provider" in help_["0.1"]["test_connections"]
    assert "nothing is downloaded" in help_["0.1"]["test_connections"]
    assert "<auto family>" in help_["2.1"]["output"] and "when the dialog opens" in help_["2.1"]["output"]


def _text(element: ElementTree.Element | None) -> str:
    """The plain text of a help element as Pro reads it: the XML text, then the HTML fragment inside it."""
    assert element is not None and element.text
    return html.unescape(re.sub(r"<[^>]+>", "", element.text))


def test_the_metadata_files_carry_the_registry_to_pro() -> None:  # Phase C, C1
    """ArcGIS Pro shows a parameter's dialogReference beside it and a tool's summary in its help, from the
    <toolbox>.<Tool>.pyt.xml files (checked in Pro's Python: arcpy.metadata reads them, and ImportToolbox leaves
    them unchanged). The files are shipped and must be what the registry gives: scripts/toolbox_help.py."""
    files = tools.metadata_files()
    assert set(files) == {"structure-from-embeddings.pyt.xml",
                          *(f"structure-from-embeddings.{tool.name}.pyt.xml" for tool in tools.TOOLS.values())}
    stale = [name for name, text in files.items()  # what Pro adds when it opens the toolbox aside
             if not (SHELL / name).is_file()
             or tools.as_written((SHELL / name).read_text(encoding="utf-8")) != text]
    assert not stale, f"run python scripts/toolbox_help.py: {stale}"
    for tool in tools.TOOLS.values():
        root = ElementTree.fromstring(files[f"structure-from-embeddings.{tool.name}.pyt.xml"])
        element = root.find("tool")
        assert element is not None
        assert (element.get("name"), element.get("displayname"), element.get("toolboxalias")) == (
            tool.name, tool.label, "sfe")
        assert _text(element.find("summary")) == tool.description
        params = element.findall("parameters/param")
        assert [p.get("name") for p in params] == [p.name for p in tool.parameters]
        for param, spec in zip(params, tool.parameters, strict=True):
            assert param.get("displayname") == spec.label
            assert param.get("type") == ("Required" if spec.required else "Optional")
            assert _text(param.find("dialogReference")) == tools.PARAMETER_HELP[tool.key][spec.name]
    toolbox = ElementTree.fromstring(files["structure-from-embeddings.pyt.xml"]).find("toolbox")
    assert toolbox is not None and toolbox.get("alias") == tools.TOOLBOX_ALIAS
    ignored = [name for name in files  # shipped, not ignored as the files Pro writes beside a toolbox are
               if subprocess.run(["git", "check-ignore", "-q", name], cwd=SHELL, check=False).returncode == 0]
    assert not ignored
