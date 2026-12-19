#!/usr/bin/env bash

set -euo pipefail

# P2P tests (pass-to-pass)
python -m pytest test/legacy_test/test_paddle_save_load.py::TestSaveLoadToMemory::test_dygraph_save_to_memory -q

# F2P tests (fail-to-pass)
python -m pytest test/legacy_test/test_restricted_unpickler.py -q
