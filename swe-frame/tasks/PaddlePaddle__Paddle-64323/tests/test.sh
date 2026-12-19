#!/usr/bin/env bash

set -euo pipefail

# P2P tests (pass-to-pass)
python -m pytest test/sot/test_envs.py::TestBooleanEnvironmentVariable::test_bool_env_guard -q

# F2P tests (fail-to-pass)
python -m pytest test/sot/test_dynamic_shape.py -q
