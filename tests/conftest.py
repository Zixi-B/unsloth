import os
import sys

# Ensure the tests directory is importable (for the ``_isolation`` helper)
# regardless of how pytest is invoked.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
