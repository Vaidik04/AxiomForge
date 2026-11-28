"""Architectural boundary tests ensuring the scientific engine stays framework-free."""

import subprocess
import sys

import pytest


@pytest.mark.security
def test_engine_has_no_web_or_database_dependencies() -> None:
    code = (
        "import sys, axiomforge_engine; "
        "forbidden = {'fastapi', 'starlette', 'sqlalchemy', 'celery', 'redis', 'boto3'}; "
        "found = forbidden.intersection(sys.modules); "
        "assert not found, f'Forbidden modules imported by engine: {found}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
