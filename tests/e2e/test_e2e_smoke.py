"""End-to-end test suite smoke test for Phase 10 browser tests."""

import pytest


@pytest.mark.e2e
def test_e2e_suite_registered() -> None:
    assert True
