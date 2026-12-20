"""Smoke tests that need neither model weights nor a GPU.

These cover the failure mode most often hit on a fresh clone: the repository
not being importable at all.
"""
import importlib
import inspect

import pytest


def test_my_model_imports():
    importlib.import_module("my_model")


def test_backbone_loader_is_resolvable():
    """The RNA-FM loader must exist under one of its two upstream names."""
    my_model = importlib.import_module("my_model")
    pretrained = my_model.rnapretrained
    assert hasattr(pretrained, "rna_fm_t12") or hasattr(pretrained, "esm1b_rna_t12")


def test_no_hardcoded_absolute_paths():
    """Guard against reintroducing machine-specific sys.path entries."""
    source = inspect.getsource(importlib.import_module("my_model"))
    assert 'sys.path.append("/mnt/' not in source


@pytest.mark.parametrize("module", ["dataloader", "utils"])
def test_support_modules_import(module):
    importlib.import_module(module)
