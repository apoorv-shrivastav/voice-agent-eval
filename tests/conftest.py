from pathlib import Path

import pytest

from vae.kb import load_kb
from vae.tools import OrderSystem

DATA = Path(__file__).resolve().parent.parent / "data" / "kestrel"


@pytest.fixture(scope="session")
def articles():
    return load_kb(DATA / "kb")


@pytest.fixture(scope="session")
def orders():
    return OrderSystem(DATA / "orders.csv")
