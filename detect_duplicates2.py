"""
Duplicate detection over a cleaned NYC 311 road-infrastructure export.

Same pipeline as before, but the column names are auto-detected, so it works
whether you feed it the raw NYC export or your own cleaned file.

    python detect_duplicates2.py --csv data/processed/nyc311_road_infrastructure_clean.csv --sample 5000
    python detect_duplicates2.py --csv data/processed/nyc311_road_infrastructure_clean.csv

If auto-detection picks the wrong column, override it:
    --col-text detail --col-lat latitude --col-lon longitude --col-time created_date --col-cat complaint_type

Outputs to results/: duplicate_pairs.csv, problem_groups.csv, run_stats.json
"""

import argparse
import json
import os
import time
from collections import defaultdict
from math import radians, sin, cos, asin, sqrt

import numpy as np
import pandas as pd

# Candidate names for each field, checked case-insensitively against the header.
CANDIDATES = {
    "text": ["problem detail (formerly descriptor)", "descriptor", "problem_detail",
             "detail", "description", "complaint_detail", "text", "problem detail"],
    "cat":  ["problem (formerly complaint type)", "complaint type", "complaint_type",
             "problem", "category", "type"],
    "lat":  ["latitude", "lat", "y"],
    "lon":  ["longitude", "lon", "lng", "x"],
    "time": ["created date", "created_date", "created", "createddate", "date", "timestamp"],
    "addr": ["incident address", "incident_address", "address", "street", "location"],
    "id":   ["unique key", "unique_key", "id", "complaint_id", "key"],
}

ROAD_GROUPS = {
    "surface":  {"street condition", "sidewalk condition", "pothole", "road condition"},
    "lighting": {"street light condition", "traffic signal condition", "streetlight"},
    "drainage": {"sewer", "water system", "drainage", "flooding"},
}
CELL, EARTH_R = 0.001, 6_371_000


def find_col(columns, options, override=None):
    if override:
        if override in columns:
            return override
        raise SystemExit(f"Column '{override}' not in file. Available: {list(columns)}")
    lower = {c.lower().strip(): c for c in columns}
    for opt in options:
        if opt in lower:
            return lower[opt]
    for opt in options:                       # substring fallback
        for lc, orig in lower.items():
            if opt in lc:
                return orig
    return None


def group_for(category):
    c = str(category).lower().strip()
    for g, members in ROAD_GROUPS.items():
        if c in members or any(m in c for m in members):
            return g
    return "other"


def haversine_m(lat1, lon1, lat2, lon2):
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
    return 2 * EARTH_R * asin(sqrt(a))


def load(args):
    head = pd.read_csv(args.csv, nrows=5, low_memory=False)
    cols = list(head.columns)
    print(f"file has {len(cols)} columns")

    picked = {}
    for field, opts in CANDIDATES.items():
        override = getattr(args, f"col_{field}", None)
        picked[field] = find_col(cols, opts, override)

    for field in ("text", "lat", "lon", "time"):
        if not picked[field]:
            raise SystemExit(
                f"\nCouldn't find a '{field}' column.\nAvailable: {cols}\n"
                f"Pass it explicitly, e.g. --col-{field} <name>")

    print("detected columns:")
    for f, c in picked.items():
        print(f"   {f:5} -> {c or '(none - optional)'}")

    use = [c for c in picked.values() if c]
    df = pd.read_csv(args.csv, usecols=use, low_memory=False)
    total = len(df)

    ren = {v: k for k, v in picked.items() if v}
    df = df.rename(columns=ren)
    if "id" not in df:
        df["id"] = range(len(df))
    if "addr" not in df:
        df["addr"] = ""
    if "cat" not in df:
        df["cat"] = "unknown"

    df = df.dropna(subset=["lat", "lon", "text"])
    df["time"] = pd.to_datetime(df["time"], errors="coerce", format="mixed")
    df = df.dropna(subset=["time"]).reset_index(drop=True)

    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=args.seed).reset_index(drop=True)

    address = df["addr"].fillna("").astype(str).str.strip()
    df["full_text"] = df["text"].astype(str).str.strip() + (" at " + address).where(address.ne(""), "")
    df["gcat"] = df["cat"].map(group_for)
    df["cy"] = (df["lat"] / CELL).round().astype(int)
    df["cx"] = (df["lon"] / CELL).round().astype(int)
    return df, total


def candidate_pairs(df, days):
    index = defaultdict(list)
    for i, r in enumerate(df.itertuples()):
        index[(r.cy, r.cx, r.gcat)].append(i)

    window = pd.Timedelta(days=days)
    times = df["time"].values
    seen, pairs = set(), []
    for i, r in enumerate(df.itertuples()):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for j in index.get((r.cy + dy, r.cx + dx, r.gcat), ()):
                    if j <= i or (i, j) in seen:
                        continue
                    seen.add((i, j))
                    if abs(times[i] - times[j]) <= window:
                        pairs.append((i, j))
    return pairs


def run(args):
    os.makedirs("results", exist_ok=True)
    stats, t_start = {}, time.time()

    print("loading...")
    df, total = load(args)
    n = len(df)
    print(f"\n  records in file      {total:,}")
    print(f"  working set          {n:,}" + ("  (sampled)" if args.sample else ""))
    print(f"  category groups      {df['gcat'].value_counts().to_dict()}")
    stats.update(records_in_file=total, working_set=n)

    print("\nblocking...")
    t0 = time.time()
    pairs = candidate_pairs(df, args.days)
    naive = n * (n - 1) // 2
    red = naive / max(len(pairs), 1)
    print(f"  naive comparisons    {naive:,}")
    print(f"  after blocking       {len(pairs):,}")
    print(f"  reduction            {red:,.0f}x        ({time.time()-t0:.1f}s)")
    stats.update(naive_comparisons=naive, blocked_comparisons=len(pairs),
                 reduction_factor=round(red, 1))

    if not pairs:
        print("\nNo candidate pairs - try a larger --sample or wider --days.")
        return

    print(f"\nembedding {n:,} complaints (LaBSE, {args.device})...")
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    model = SentenceTransformer("sentence-transformers/LaBSE", device=args.device)
    emb = model.encode(df["full_text"].tolist(), normalize_embeddings=True,
                       batch_size=args.batch, show_progress_bar=True)
    t_emb = time.time() - t0
    print(f"  {t_emb:.1f}s  ({1000*t_emb/n:.1f} ms each)")
    stats.update(embedding_seconds=round(t_emb, 2), ms_per_complaint=round(1000*t_emb/n, 2))

    ia = np.fromiter((p[0] for p in pairs), int, len(pairs))
    ib = np.fromiter((p[1] for p in pairs), int, len(pairs))
    sims = np.einsum("ij,ij->i", emb[ia], emb[ib])
    keep = sims >= args.threshold
    print(f"\n  above {args.threshold}: {keep.sum():,} of {len(pairs):,} ({100*keep.mean():.1f}%)")
    stats.update(threshold=args.threshold, matches=int(keep.sum()))

    rows = []
    for k in np.flatnonzero(keep):
        i, j = int(ia[k]), int(ib[k])
        a, b = df.iloc[i], df.iloc[j]
        d = haversine_m(a.lat, a.lon, b.lat, b.lon)
        gap = abs((a.time - b.time).total_seconds()) / 86400
        rows.append(dict(id_a=a.id, id_b=b.id, text_a=a.full_text, text_b=b.full_text,
                         similarity=round(float(sims[k]), 3), distance_m=round(d),
                         days_apart=round(gap, 1),
                         reason=f"{sims[k]:.0%} similarity, {round(d)} m apart, {gap:.1f} days apart"))
    pair_df = pd.DataFrame(rows).sort_values("similarity", ascending=False)
    pair_df.to_csv("results/duplicate_pairs.csv", index=False)

    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for k in np.flatnonzero(keep):
        ra, rb = find(int(ia[k])), find(int(ib[k]))
        if ra != rb:
            parent[rb] = ra

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    multi = [m for m in groups.values() if len(m) > 1]

    grows = []
    for members in sorted(multi, key=len, reverse=True):
        sub = df.iloc[members]
        grows.append(dict(report_count=len(members), category=sub["cat"].mode().iat[0],
                          example=sub["full_text"].iat[0],
                          lat=round(sub["lat"].mean(), 6), lon=round(sub["lon"].mean(), 6),
                          first=sub["time"].min(), last=sub["time"].max()))
    pd.DataFrame(grows).to_csv("results/problem_groups.csv", index=False)

    print("\n" + "=" * 72)
    print(f"grouped problems (2+ reports): {len(multi):,}")
    if multi:
        sizes = [len(m) for m in multi]
        print(f"largest group: {max(sizes)} reports | reports absorbed: {sum(sizes)-len(multi):,}")
        stats.update(groups=len(multi), largest_group=max(sizes),
                     reports_absorbed=int(sum(sizes)-len(multi)))
        print("\n--- top 5 problems by report count ---")
        for g in grows[:5]:
            print(f"\n  {g['report_count']} reports | {g['category']}")
            print(f"    {g['example'][:88]}")

    if len(pair_df):
        print("\n--- 3 highest-similarity pairs ---")
        for _, p in pair_df.head(3).iterrows():
            print(f"\n  {p.similarity:.3f} | {p.distance_m} m | {p.days_apart} d")
            print(f"    A: {p.text_a[:82]}")
            print(f"    B: {p.text_b[:82]}")

    stats["total_seconds"] = round(time.time() - t_start, 1)
    json.dump(stats, open("results/run_stats.json", "w"), indent=2, default=str)
    print(f"\n{'='*72}\ntotal {stats['total_seconds']}s -> results/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=0.80)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    for f in CANDIDATES:
        ap.add_argument(f"--col-{f}", dest=f"col_{f}", default=None)
    run(ap.parse_args())
