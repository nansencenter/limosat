#!/bin/bash
# Stitched-pass trial: wait for the four compositions, then evaluate (point evaluation as a CPU job; buoy scorecards
# and per-step buoy errors on the login node at nice 19, as melt3_watch.sh).
W=/cluster/work/projects/nn9878k/seachu
B=$W/method-neutral-benchmark/efficientloftr-production
X=$W/experiments/paper-env
S=$X/siblings
O=$X/stitched-trial; mkdir -p $O
L=$O/watch.log
RUNS="mar2020-1w-frames mar2020-1w-stitched aug2020-1w-frames aug2020-1w-stitched"
for i in $(seq 1 480); do
  n=0; for r in $RUNS; do [ -s $B/$r/outputs/primary-composition/composition-manifest-v1.json ] && n=$((n+1)); done
  echo "$(date -u +%FT%TZ) composed $n/4" > $O/progress
  [ $n -ge 4 ] && break
  sleep 300
done
echo "$(date -u +%FT%TZ) compositions done ($n/4)" >> $L
# point evaluation (CPU job)
cd $S
python3 - <<PY
s=open("census2.sbatch").read().replace("census2-%j", "stitch-eval-%j").replace("limosat-efficientloftr-chain-367e30e", "limosat-efficientloftr-chain-cf0d89b")
s=s[:s.rindex("bash census2_run.sh")] + "bash -c 'python -u stitched_eval.py mar2020-1w sibfeat_mar2020.csv census_randlinks_mar2020.csv $O/eval_mar 16 && python -u stitched_eval.py aug2020-1w sibfeat_aug2020.csv census_randlinks_aug2020.csv $O/eval_aug 16'\n"
open("$O/eval.sbatch", "w").write(s)
PY
sbatch --parsable $O/eval.sbatch >> $L 2>&1
# buoy scorecards and per-step buoy errors
P=outputs/primary-composition/trajectory-points-v1.parquet
E=outputs/primary-composition/trajectory-extensions-qc-v1.parquet
cd $X/repo
export ELOFTR_PAPER_MACHINE=olivia2 PYTHONPATH=src LIMOSAT_METHOD_ROOT=/cluster/projects/nn9878k/seachu/limosat-efficientloftr-chain-cf0d89b
PY="nice -n 19 $X/venv311/bin/python"
BM=$W/experiments/20261117-link-accuracy-v1/buoys_janapr2020.csv.gz
BA=$X/seasons/buoys_aug2020w.csv.gz
$PY analysis/scorecard/run_scorecard.py stitched-mar 2020-03-01 2020-03-08 $B/mar2020-1w-frames/control/catalogue.json $BM \
  frames=eloftr:$B/mar2020-1w-frames/$P stitched=eloftr:$B/mar2020-1w-stitched/$P > $O/scorecard_mar.log 2>&1 &
$PY analysis/scorecard/run_scorecard.py stitched-aug 2020-08-01 2020-08-08 $B/aug2020-1w-frames/control/catalogue.json $BA \
  frames=eloftr:$B/aug2020-1w-frames/$P stitched=eloftr:$B/aug2020-1w-stitched/$P > $O/scorecard_aug.log 2>&1 &
wait
for spec in "mar2020-1w-frames $BM 2020-03-01 2020-03-08" "mar2020-1w-stitched $BM 2020-03-01 2020-03-08" \
            "aug2020-1w-frames $BA 2020-08-01 2020-08-08" "aug2020-1w-stitched $BA 2020-08-01 2020-08-08"; do
  set -- $spec
  $PY analysis/summer-errors/summer_errors.py $1 $3 $4 $B/$1/$E $2 $O/steps >> $L 2>&1
done
for m in mar aug; do
  $PY analysis/summer-errors/candidate_compare.py $O/steps $O/compare_$m ${m}2020-1w-frames ${m}2020-1w-stitched >> $L 2>&1
done
cp analysis/scorecard/output/scorecard_stitched-* $O/ 2>/dev/null
echo "$(date -u +%FT%TZ) evaluated" >> $L
