from structure_from_embeddings.base import palette


def test_palette_holds_hex_colours_and_rgb_converts_them() -> None:
    assert palette.rgb("#e1e0d9") == (225, 224, 217)
    assert [palette.rgb(c) for c in palette.TYPE_COLOURS][1:3] == [(169, 217, 190), (111, 191, 156)]
    assert len(palette.HAZARD) == 4 and palette.TERRAIN_SWATCH == (183, 181, 174)
    # the swatch is the 0.55 mix of the two terrain colours
    dark, light = palette.rgb(palette.TERRAIN_DARK), palette.rgb(palette.TERRAIN_LIGHT)
    assert tuple(round(d + (lt - d) * 0.55) for d, lt in zip(dark, light, strict=True)) == palette.TERRAIN_SWATCH


def test_the_structure_types_are_ordered_and_apart_from_the_hazard_groups() -> None:  # Phase C, D6
    """The types shared the hues of the hazard groups (a 7 m type and group 2 were both orange) in an order that
    said nothing of height: now one green-teal family, darker with height, and no hazard hue among them."""
    import colorsys

    def hls(colour: str) -> tuple[float, float, float]:
        return colorsys.rgb_to_hls(*(value / 255 for value in palette.rgb(colour)))

    types, hazard = [hls(c) for c in palette.TYPE_COLOURS], [hls(c) for c in palette.HAZARD]
    assert len(types) == 6 and all(a[1] > b[1] for a, b in zip(types, types[1:], strict=False))  # lightness falls
    assert all(0.3 <= hue <= 0.55 for hue, _l, _s in types)  # green to teal
    assert all(hue <= 0.15 for hue, _l, _s in hazard)  # yellow to red
    assert not set(palette.TYPE_COLOURS) & set(palette.HAZARD)
