#!/usr/bin/env python3
# Sample a genre-stratified, UNMATCHED pool of FMA track IDs for the
# matched-vs-FMA comparison. Draw from fma_small (8 balanced genres,
# vetted 30s clips), excluding the 294 matched source IDs.
import csv, random
random.seed(42)

TRACKS   = "/private/tmp/claude-501/s/742610518690/scratchpad/fma_metadata/tracks.csv"
MATCHED  = "/private/tmp/claude-501/s/742610518690/scratchpad/matched_fma_ids.txt"
OUT      = "/private/tmp/claude-501/s/742610518690/scratchpad/pool_fma_ids.txt"
PER_GENRE = 250   # 8 genres x 250 = ~2000

matched = {int(l.split("\t")[0]) for l in open(MATCHED) if l.strip()}

# tracks.csv has a 3-row header: row0=top cols, row1=sub cols, row2=blank/track_id label.
with open(TRACKS, newline="") as f:
    rows = list(csv.reader(f))
top, sub = rows[0], rows[1]
cols = [f"{a}|{b}" for a, b in zip(top, sub)]
i_subset = cols.index("set|subset")
i_genre  = cols.index("track|genre_top")

by_genre = {}
for r in rows[3:]:
    if not r or not r[0].strip():
        continue
    tid = int(r[0])
    if tid in matched:
        continue
    if r[i_subset].strip() != "small":
        continue
    g = r[i_genre].strip() or "Unknown"
    by_genre.setdefault(g, []).append(tid)

pool = []
for g in sorted(by_genre):
    ids = by_genre[g]
    random.shuffle(ids)
    take = ids[:PER_GENRE]
    pool.extend(take)
    print(f"{g:16s} avail={len(ids):5d} take={len(take)}")

random.shuffle(pool)
with open(OUT, "w") as f:
    for tid in pool:
        f.write(f"{tid}\n")
print(f"\nPOOL total={len(pool)} (excluded {len(matched)} matched)  -> {OUT}")
