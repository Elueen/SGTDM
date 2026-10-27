"""
Human lane-change frequency reference (LC per vehicle-km) from the 10 Hz track files.
A lane change = change of the (direction-normalised) lane index of a tracked vehicle between
consecutive frames; distance = sum of |ds| per vehicle. All highD recordings and all NGSIM
segments. Writes tables/human_lc_rate.csv.
"""
import glob, os, numpy as np, pandas as pd
rows = []
def rate(files, name):
    lc = dist = 0.0; nveh = 0
    per = []
    for f in files:
        d = pd.read_csv(f, usecols=["frame", "id", "lane", "s"]).sort_values(["id", "frame"])
        g = d.groupby("id")
        n_lc = (g["lane"].diff().fillna(0) != 0).groupby(d["id"]).sum()
        km = g["s"].apply(lambda x: np.abs(np.diff(x.to_numpy())).sum()) / 1000.0
        lc += n_lc.sum(); dist += km.sum(); nveh += len(km)
        per.append(dict(dataset=name, file=os.path.basename(f), n_veh=len(km), lc=int(n_lc.sum()), veh_km=float(km.sum()),
                        lc_per_km=float(n_lc.sum() / max(km.sum(), 1e-6))))
        print(per[-1], flush=True)
    rows.extend(per)
    print(f"== {name}: {len(files)} files, {nveh} vehicles, {lc:.0f} LC over {dist:.1f} veh-km -> {lc/dist:.3f} LC/km", flush=True)
    return lc / dist
hd = rate(sorted(glob.glob("data/*_tracks_10hz.csv")), "highd")
ng = rate(sorted(glob.glob("dataN/*/*_10hz.csv")), "ngsim")
df = pd.DataFrame(rows); df.to_csv("tables/human_lc_rate.csv", index=False)
open("tables/human_lc_rate.md", "w").write(
    f"# Human lane-change frequency (10 Hz tracks)\n\n| dataset | files | vehicles | LC | veh-km | LC/km |\n|---|---|---|---|---|---|\n" +
    "\n".join(f"| {n} | {len(d)} | {d.n_veh.sum()} | {d.lc.sum()} | {d.veh_km.sum():.1f} | {d.lc.sum()/d.veh_km.sum():.3f} |" for n, d in df.groupby("dataset")) + "\n")
