"""Golden regression tests: each case's table equals its expected file (``cases.py``)."""

from __future__ import annotations

import pytest

from .cases import CASES, GoldenCase, csv_text, differences, read_csv_text


@pytest.mark.parametrize("case", CASES, ids=[case.name for case in CASES])
def test_case_matches_its_expected_file(case: GoldenCase) -> None:
    for module in case.needs:
        pytest.importorskip(module)
    assert case.expected.is_file(), f"no {case.expected.name}; write it with scripts/refresh_golden.py"
    expected = read_csv_text(case.expected.read_text(encoding="utf-8"))
    actual = read_csv_text(csv_text(case.build()))
    problems = differences(expected, actual)
    assert not problems, f"{case.name} differs from {case.expected.name}:\n" + "\n".join(problems)


def test_every_expected_file_has_a_case() -> None:
    names = {case.expected.name for case in CASES}
    orphans = sorted(p.name for p in CASES[0].expected.parent.glob("*.csv") if p.name not in names)
    assert not orphans, f"expected files without a case: {orphans}"
