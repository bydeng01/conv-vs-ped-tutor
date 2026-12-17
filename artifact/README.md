# Reconstructing the metric tables from transcripts

The [repository quickstart](../README.md) recomputes the confirmatory analyses from the published tables. To rebuild the tables themselves, you need the full study archive. It includes 90 confirmatory sessions, the cached Opus ratings for both rubrics, and the GPT-5.6 Sol robustness scores and request records. The GitHub checkout provides the tables and individual ratings for all three tutor models.

## Verify the archive

From the root of an extracted archive, run

```bash
python artifact/verify_artifact.py
```

The verifier checks that the required documents and result files are present, that each of the 90 confirmatory runs has its three transcript files, and that the Opus rating caches are included. For the second judge, it checks that each tutor model has a complete set of live scores whose cache settings match the scoring record, and that the comparison report lists inputs that are present. It also scans every file for home paths, email addresses, credentials, and account identifiers.

## Pinned environment

The [environment record](pinned-environment.json) specifies Python 3.12.8, direct dependency versions, and the original hardware. To install the recorded package versions in a Python 3.12.8 environment, run

```bash
python -m pip install -r artifact/requirements-pinned.txt
```

Mixed-model fits can vary across operating systems and numerical libraries. The exact policy-adjusted regression checks use the recorded macOS 14.6.1 arm64 environment because macOS supplies its Accelerate math library. Other environments check coefficient magnitudes, directions, and significance using portable tolerances. The [inference comparator](../tools/compare_inference.py) checks the verdicts and numerical results with cross-platform tolerances when used by the quickstart, CI, or Docker.

## Rebuild the three confirmatory tables for each tutor model

Activate the analysis environment, then run these commands from the extracted archive root. Each reconstruction uses one tutor model's sessions and cached ratings. A missing rating stops the computation before it can make a provider call.

```bash
set -e
out=$(mktemp -d)
rebuild_tables() {
    reference=$1
    models=$2
    shift 2
    mkdir "$out/$reference"
    cp "results/$reference/helpfulness_cache.json" "results/$reference/pedagogy_cache.json" "$out/$reference/"
    python analysis/compute_metrics.py "$@" --out "$out/$reference" --models "$models" \
        --judge-helpfulness --judge-pedagogy --offline-cache-only
    python tools/compare_reconstruction.py "results/$reference" "$out/$reference"
}
rebuild_tables confirmatory configs/models.yaml logs/conf-s0-conv-* logs/conf-s0-ped-* logs/conf-s0-cold-*
rebuild_tables confirmatory_gpt configs/models.gpt.yaml logs/conf-gpt-s0-*
rebuild_tables confirmatory_gemini configs/models.gemini.yaml logs/conf-gemini-s0-*
```

The comparator checks the order of the rows and columns in the turn, session, and replicate CSVs. Text fields must match exactly. Numeric fields have an absolute tolerance of `1e-12`. The Sonnet command lists the three conditions in their published row order.

## Rebuild the Sol ratings from cache

Set `archive` to the absolute path of the extracted study archive and run the following. The temporary copy keeps the published scores intact.

```bash
set -eo pipefail
archive=/path/to/conv-vs-ped-tutor-artifact
replay=$(mktemp -d)
cp -R "$archive"/. "$replay/"
(
    cd "$replay"
    for base in sonnet gpt gemini; do
        source_dir=results/confirmatory
        if [ "$base" != sonnet ]; then source_dir="${source_dir}_$base"; fi
        target="results/judge_robustness/gpt-5.6-sol/$base"
        python analysis/run_cross_judge_audit.py --source-results "$source_dir" \
            --out "$target" --offline-cache-only
        python tools/compare_reconstruction.py "$archive/$target" "$target"
    done
)
```

## Build an archive

From a study checkout containing the transcripts and score caches, use the pinned environment and run

```bash
python tools/build_submission_artifact.py
```

The builder writes `dist/conv-vs-ped-tutor-artifact.tar.gz`. The archive also includes the descriptive ablation tables and the policy-adjusted sensitivity analysis.
