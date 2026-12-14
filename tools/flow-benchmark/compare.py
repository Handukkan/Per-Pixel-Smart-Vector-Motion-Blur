"""Prints a before/after table from two evalq.py --json files.   usage: compare.py base.json new.json"""
import json, sys
import numpy as np
B, N = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
print(f"{'scene':<10}|{'PSNR@0.5 base':>14}{'new':>7}{'delta':>7} {'oracle':>7} |{'edge band base':>15}{'new':>7}{'delta':>7} |{'@1.0 base':>10}{'new':>7}{'delta':>7}")
rows = []
for s in B:
    if s not in N: continue
    b, n = B[s], N[s]
    if "psnr_engine@0.5" not in b:
        print(f"{s:<10}| scene cut: mean |vector| smeared across the cut  {b.get('cut_leak', float('nan')):.2f} px -> {n.get('cut_leak', float('nan')):.2f} px"); continue
    d = [n["psnr_engine@0.5"] - b["psnr_engine@0.5"], n["psnr_engine_edge@0.5"] - b["psnr_engine_edge@0.5"], n["psnr_engine@1.0"] - b["psnr_engine@1.0"]]
    rows.append(d)
    print(f"{s:<10}|{b['psnr_engine@0.5']:14.2f}{n['psnr_engine@0.5']:7.2f}{d[0]:+7.2f} {b['psnr_oracle@0.5']:7.2f} |{b['psnr_engine_edge@0.5']:15.2f}{n['psnr_engine_edge@0.5']:7.2f}{d[1]:+7.2f} |{b['psnr_engine@1.0']:10.2f}{n['psnr_engine@1.0']:7.2f}{d[2]:+7.2f}")
if rows:
    m = np.mean(rows, axis=0)
    print(f"{'mean':<10}|{'':21}{m[0]:+7.2f} {'':7} |{'':22}{m[1]:+7.2f} |{'':17}{m[2]:+7.2f}")
