"""Combine verified LNS8 per-seed metrics with new FP8 runs into a seven-mode table.

Usage:
  python scripts/summarize_seven_modes.py \
      --fp8 42=results/digits_seed42_fp8_RUN 43=results/digits_seed43_fp8_RUN 44=results/digits_seed44_fp8_RUN \
      --out results/seven_mode_summary_RUN

SD is sample SD (ddof=1), not a confidence interval; the same 450 test images
recur across seeds.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
LNS8_RUNS = {42: ROOT/'results/imported_digits_2026-12-01/results/digits_seed42_lns8_001/metrics.csv',
             43: ROOT/'results/imported_seeds43_44_2026-12-02/results/digits_seed43_lns8_001/metrics.csv',
             44: ROOT/'results/imported_seeds43_44_2026-12-02/results/digits_seed44_lns8_001/metrics.csv'}


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--fp8', nargs='+', required=True, help='SEED=FP8_RUN_DIR for each seed')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists(): p.error('Output exists; use a new directory')
    fp8_runs = {int(k): Path(v)/'metrics.csv' for k, v in (item.split('=', 1) for item in args.fp8)}
    if set(fp8_runs) != set(LNS8_RUNS): p.error('Give FP8 runs for seeds 42, 43 and 44')
    rows = []
    for seed in sorted(LNS8_RUNS):
        lns8, fp8 = read(LNS8_RUNS[seed]), read(fp8_runs[seed])
        base_lns8 = next(r for r in lns8 if r['mode'] == 'fp32')
        base_fp8 = next(r for r in fp8 if r['mode'] == 'fp32')
        if base_lns8['accuracy'] != base_fp8['accuracy']:
            raise ValueError(f'Seed {seed}: FP32 baselines differ; were the same packages used?')
        baseline = float(base_lns8['accuracy'])
        for r in lns8 + [r for r in fp8 if r['mode'] != 'fp32']:
            rows.append(dict(seed=seed, mode=r['mode'], accuracy_percent=float(r['accuracy'])*100,
                             delta_vs_fp32_pp=(float(r['accuracy'])-baseline)*100,
                             disagreement_percent=float(r['disagreement'])*100,
                             normalized_logit_rmse=float(r['normalized_rmse'])))
    summary = []
    for mode in dict.fromkeys(r['mode'] for r in rows):
        a = [r for r in rows if r['mode'] == mode]
        acc = np.array([r['accuracy_percent'] for r in a])
        summary.append(dict(mode=mode, mean_accuracy_percent=float(acc.mean()),
                            sample_sd_pp=float(acc.std(ddof=1)),
                            mean_delta_vs_fp32_pp=float(np.mean([r['delta_vs_fp32_pp'] for r in a])),
                            mean_disagreement_percent=float(np.mean([r['disagreement_percent'] for r in a])),
                            mean_normalized_logit_rmse=float(np.mean([r['normalized_logit_rmse'] for r in a]))))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, values in [('per_seed.csv', rows), ('summary.csv', summary)]:
        with (args.out/name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(values[0])); w.writeheader(); w.writerows(values)
    inputs = list(LNS8_RUNS.values()) + list(fp8_runs.values())
    (args.out/'provenance.json').write_text(json.dumps(dict(
        seeds=sorted(LNS8_RUNS), sd_ddof=1,
        scope='same 450 test images across seeds; not 1350 independent examples',
        inputs={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2)+'\n')
    print(f"{'mode':<20}{'mean acc':>10}{'SD pp':>8}{'vs FP32 pp':>12}{'changed %':>11}{'norm RMSE':>11}")
    for s in summary:
        print(f"{s['mode']:<20}{s['mean_accuracy_percent']:>9.2f}%{s['sample_sd_pp']:>8.2f}"
              f"{s['mean_delta_vs_fp32_pp']:>+12.2f}{s['mean_disagreement_percent']:>10.2f}%"
              f"{s['mean_normalized_logit_rmse']:>11.4f}")
    print('Saved:', args.out)


if __name__ == '__main__': main()
