import importlib

import pytest

import f1el

SUBPACKAGES = ["data", "track", "analysis", "models", "sim", "rl", "viz"]


def test_version() -> None:
    assert f1el.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackages_import(name: str) -> None:
    importlib.import_module(f"f1el.{name}")
