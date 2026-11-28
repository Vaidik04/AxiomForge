"""Scientific test suite smoke test for Phase 1+ physics and CADI tests."""

import pytest


@pytest.mark.scientific
def test_scientific_suite_registered() -> None:
    assert True
