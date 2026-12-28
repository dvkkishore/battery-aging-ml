#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_cmd=${PYTHON:-python3}

sha256sum --quiet -c Data/Validation/payloads.sha256
sha256sum --quiet -c Data/Validation/source.sha256
for stage in \
    Early_Aging_Forecasting \
    Condition_Selection \
    Limited_Data_Evaluation \
    Knowledge_Reuse \
    Test_Shortening/Joint_Forecasting_and_Shortening \
    External_Validation \
    Knowledge_Reuse/Advanced_Comparisons \
    Campaign_Feasibility
do
    printf '\nChecking %s\n' "$stage"
    "$python_cmd" -m unittest discover -s "$root/Implementation/$stage/tests" -v
done
