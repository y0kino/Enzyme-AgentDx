from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
"""E2: Retriever accuracy. Re-query UniProt for sampled variants and compare with v4 features."""
import json, time, random, requests, numpy as np, pandas as pd

V4 = str(ROOT) + r"/data/repo/enzymedx_v4_dataset.pkl"
OUT = str(ROOT) + r"/results/e2_retriever.json"
CACHE = str(ROOT) + r"/results/e2_uniprot_cache.json"

df = pd.read_pickle(V4)
rng = random.Random(42)
sample = df.sample(n=120, random_state=42).copy()

try:
    cache = json.load(open(CACHE))
except Exception:
    cache = {}

def fetch(acc):
    if acc in cache:
        return cache[acc]
    url = f"https://rest.uniprot.org/uniprotkb/{acc}.json"
    out = None
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                j = r.json()
                feats = j.get("features", [])
                act, bind = [], []
                for f in feats:
                    t = f.get("type", "")
                    s = f.get("location", {}).get("start", {}).get("value")
                    e = f.get("location", {}).get("end", {}).get("value")
                    if s is None:
                        continue
                    # expand ranges to all positions
                    rng_pos = list(range(int(s), int(e if e is not None else s) + 1))
                    if t == "Active site":
                        act += rng_pos
                    elif t == "Binding site":
                        bind += rng_pos
                out = {"act": sorted(set(act)), "bind": sorted(set(bind))}
            elif r.status_code == 404:
                out = {"act": [], "bind": [], "notfound": True}
            if out is not None:
                break
        except Exception:
            time.sleep(1)
    cache[acc] = out
    return out

rows = []
for i, (_, v) in enumerate(sample.iterrows()):
    acc = v["accession"]
    got = fetch(acc)
    if got is None:
        rows.append(dict(acc=acc, ok=False)); continue
    act, bind = np.array(got["act"]), np.array(got["bind"])
    pos = int(v["position"])
    len_prot = int(v["protein_length"]) if v["protein_length"] else 1000
    is_act = int((act == pos).any())
    is_b = int((bind == pos).any())
    d_act = int(np.min(np.abs(act - pos))) if len(act) else len_prot
    d_b = int(np.min(np.abs(bind - pos))) if len(bind) else len_prot
    rows.append(dict(
        gene=v["gene"], acc=acc, variant=v["protein_variant"], pos=pos,
        act_n_ok=int(len(act) == int(v["n_active_sites"])),
        bind_n_ok=int(len(bind) == int(v["n_binding_sites"])),
        is_act_ok=int(is_act == int(v["is_active_site"])),
        is_b_ok=int(is_b == int(v["is_binding_site"])),
        dist_act_ok=int(abs(d_act - int(v["min_dist_act"])) <= 1),
        dist_b_ok=int(abs(d_b - int(v["min_dist_bind"])) <= 1),
        ok=True,
    ))
    if i % 20 == 0:
        print(i, acc, "fetched, cache", len(cache), flush=True)

json.dump(cache, open(CACHE, "w"))
r = pd.DataFrame(rows)
r = r[r.get("ok") == True] if "ok" in r else r
print("\nE2 Retriever accuracy: n =", len(r))
for c in ["act_n_ok","bind_n_ok","is_act_ok","is_b_ok","dist_act_ok","dist_b_ok"]:
    print(f"  {c:<12s} {r[c].mean()*100:5.1f}%")
res = dict(n=int(len(r)), rates={c: float(r[c].mean()) for c in ["act_n_ok","bind_n_ok","is_act_ok","is_b_ok","dist_act_ok","dist_b_ok"]},
           failed=int((~r['ok']).sum()) if 'ok' in r else 0)
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=2)
print("saved", OUT)
