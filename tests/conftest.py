"""Shared pytest setup."""

import pytest
import torch


@pytest.fixture(autouse=True)
def _grad_enabled():
    """Run every test with autograd on.

    Importing Leopard-EM (the CTF refine tests) turns autograd off for the whole
    process; the CTF estimation fits need it.
    """
    with torch.enable_grad():
        yield
