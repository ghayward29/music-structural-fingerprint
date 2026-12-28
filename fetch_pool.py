#!/usr/bin/env python3
# Fetch the unmatched FMA pool clips via HTTP range reads from fma_large.zip.
import remotezip, os, time
IDS = [int(l) for l in open("/private/tmp/claude-501/s/742610518690/scratchpad/pool_fma_ids.txt") if l.strip()]
OUT = "/Users/griffinhayward/echoes_data/human_fma_pool"
os.makedirs(OUT, exist_ok=True)
URL = "https://os.unil.cloud.switch.ch/fma/fma_large.zip"
t0 = time.time(); done = skip = fail = 0
with remotezip.RemoteZip(URL) as z:
    byid = {}
    for n in z.namelist():
        b = os.path.basename(n)
        if b.endswith(".mp3") and b[:-4].isdigit():
            byid[int(b[:-4])] = n
    print(f"index ready ({len(byid)} mp3s) {time.time()-t0:.0f}s", flush=True)
    for tid in IDS:
        dst = os.path.join(OUT, f"fma_{tid:06d}.mp3")
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            skip += 1; continue
        n = byid.get(tid)
        if not n:
            print("MISS", tid, flush=True); fail += 1; continue
        try:
            d = z.read(n); open(dst, "wb").write(d); done += 1
        except Exception as e:
            print("FAIL", tid, repr(e)[:80], flush=True); fail += 1
        if (done + skip) % 50 == 0:
            el = time.time() - t0
            print(f"  {done+skip}/{len(IDS)}  {el:.0f}s  eta~{el/max(done,1)*(len(IDS)-done-skip)/60:.0f}m", flush=True)
on_disk = len([f for f in os.listdir(OUT) if f.endswith('.mp3')])
print(f"DONE extracted={done} skip={skip} fail={fail} on_disk={on_disk} {time.time()-t0:.0f}s", flush=True)
