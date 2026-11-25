import os
from pathlib import Path

import pytest

from samples.make_sample import build


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory) -> bytes:
    return build(tmp_path_factory.mktemp("pdf") / "policy.pdf").read_bytes()


PG_URL = os.environ.get("TEST_DATABASE_URL", "")
requires_pg = pytest.mark.skipif(not PG_URL, reason="set TEST_DATABASE_URL to a PostgreSQL+pgvector database")


def sample_path() -> Path:
    return Path(__file__).resolve().parent.parent / "samples" / "travel-policy.pdf"
