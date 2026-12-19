#!/usr/bin/env bash

set -euo pipefail

# P2P tests (pass-to-pass)
python -m pytest test/legacy_test/test_recompute_with_tuple_input.py::TestPyLayer::test_tuple_input -q

# F2P tests (fail-to-pass)
python -m pytest test/legacy_test/test_recompute_context.py -q
