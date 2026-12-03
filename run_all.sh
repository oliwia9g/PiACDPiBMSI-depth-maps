#!/usr/bin/env bash
# Uruchamia cały pipeline. Kroki pomijają wyniki, które już istnieją (można przerwać i wznowić).
# Użycie:  ./run_all.sh            — wszystko
#          ./run_all.sh --limit 5  — szybki test na 5 klatkach z każdej sekwencji
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
ARGS=("$@")

$PY scripts/01_run_mde.py        "${ARGS[@]}"   # kamienie 1 i 2: MDE (UniDepth + inne sieci)
$PY scripts/02_run_sgbm.py       "${ARGS[@]}"   # kamień 3: SGBM
$PY scripts/03_fit_correction.py "${ARGS[@]}"   # kamień 4: korekcja MDE przez SGBM
$PY scripts/04_trajectory.py                     # A2 (weryfikacja): pozycje SLAM vs GT
$PY scripts/05_tsdf_fusion.py    "${ARGS[@]}"   # kamień 5: fuzja TSDF
$PY scripts/06_point_clouds.py   "${ARGS[@]}"   # A1 + A2: chmury punktów w układzie GT
$PY scripts/07_eval_clouds.py                    # A3: C2C + ECDF (chmury i meshe)
$PY scripts/08_eval_depth_maps.py "${ARGS[@]}"  # B: metryki map głębi
$PY scripts/09_figures.py                        # wykresy i tabele do README
