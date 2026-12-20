"""Present so that pytest puts the repository root on sys.path.

The modules under test (my_model, dataloader, utils) live at the repository
root rather than in an installable package, so without this file `pytest tests`
only sees the tests/ directory.
"""
