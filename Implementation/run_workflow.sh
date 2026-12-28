#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_cmd=${PYTHON:-python3}
raw="$root/Data/Acquisition/raw"
workflow=${1:-}
destination=${2:-"$root/.replay/$workflow"}

case "$workflow" in
    early-forecasting)
        "$python_cmd" -m Data.Preprocessing.prepare_kit "${KIT_POC_ARCHIVE:-$raw/kit-results.bagit}" --out "$destination/prepared"
        "$python_cmd" Implementation/Early_Aging_Forecasting/fit_forecasts.py --prepared "$destination/prepared" --out "$destination/results"
        "$python_cmd" Implementation/Early_Aging_Forecasting/evaluate_forecasts.py --predictions "$destination/results/predictions.csv" --out "$destination/results"
        KIT_POC_OUTPUT="$destination" "$python_cmd" -m unittest discover -s Implementation/Early_Aging_Forecasting/tests -v
        ;;
    experimental-design)
        "$python_cmd" Implementation/Condition_Selection/run_design_comparisons.py --out "$destination"
        BRANCH2_RESULTS="$destination" "$python_cmd" -m unittest discover -s Implementation/Condition_Selection/tests -v
        ;;
    limited-data)
        "$python_cmd" Implementation/Limited_Data_Evaluation/run_validation.py --out "$destination"
        C05_RESULTS="$destination" "$python_cmd" -m unittest discover -s Implementation/Limited_Data_Evaluation/tests -v
        ;;
    knowledge-reuse)
        "$python_cmd" Implementation/Knowledge_Reuse/run_knowledge_reuse.py --out "$destination"
        C05E_RESULTS="$destination" "$python_cmd" -m unittest discover -s Implementation/Knowledge_Reuse/tests -v
        ;;
    joint-shortening)
        "$python_cmd" Implementation/Test_Shortening/Joint_Forecasting_and_Shortening/workflow.py --out "$destination"
        C05F_RESULTS="$destination" "$python_cmd" -m unittest discover -s Implementation/Test_Shortening/Joint_Forecasting_and_Shortening/tests -v
        ;;
    external-validation)
        prepared="$root/Data/Preprocessing/External_Validation"
        if [ "${3:-}" = "--from-raw" ]; then
            prepared="$destination/prepared"
            "$python_cmd" -m Data.Preprocessing.prepare_external --out "$prepared"
        fi
        "$python_cmd" Implementation/External_Validation/run_external_validation.py --prepared "$prepared" --out "$destination/results"
        EXTERNAL_RESULTS="$destination/results" EXTERNAL_PREPARED="$prepared" "$python_cmd" -m unittest discover -s Implementation/External_Validation/tests -v
        ;;
    advanced-comparisons)
        prepared="$root/Data/Preprocessing/Waveform_Features"
        if [ "${3:-}" = "--from-raw" ]; then
            prepared="$destination/prepared"
            "$python_cmd" -m Data.Preprocessing.extract_waveforms --out "$prepared"
        fi
        "$python_cmd" Implementation/Knowledge_Reuse/Advanced_Comparisons/compare.py --prepared "$prepared" --out "$destination/results"
        "$python_cmd" Implementation/Knowledge_Reuse/Advanced_Comparisons/plots.py --out "$destination/results"
        ADVANCED_RESULTS="$destination/results" ADVANCED_PREPARED="$prepared" "$python_cmd" -m unittest discover -s Implementation/Knowledge_Reuse/Advanced_Comparisons/tests -v
        ;;
    campaign-feasibility)
        "$python_cmd" Implementation/Campaign_Feasibility/workflow.py --out "$destination"
        "$python_cmd" Implementation/Campaign_Feasibility/plots.py --out "$destination"
        CAMPAIGN_RESULTS="$destination" "$python_cmd" -m unittest discover -s Implementation/Campaign_Feasibility/tests -v
        ;;
    *)
        printf 'Usage: %s WORKFLOW [OUTPUT_DIRECTORY] [--from-raw]\n' "$0" >&2
        printf 'See README.md for available workflows.\n' >&2
        exit 2
        ;;
esac
