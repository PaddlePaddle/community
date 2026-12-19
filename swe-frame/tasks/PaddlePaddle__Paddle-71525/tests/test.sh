#!/usr/bin/env bash

set -euo pipefail

# P2P tests (pass-to-pass)
python -m pytest test/sot/test_envs.py::TestPEP508LikeEnvironmentVariable::test_PEP508_like_env_get -q

# F2P tests (fail-to-pass)
python -m pytest test/sot/test_info_collect.py -q
