import time
import numpy as np
import chromadb

rng = np.random.default_rng(0)
D = 128
qv = rng.random(D).astype("float32")

client = chromadb.EphemeralClient()

print(f"{'条数':>8} | {'numpy 暴力':>12} | {'chroma HNSW':>12}")
for n in [1000, 10000, 50000]:
    embs = rng.random((n, D)).astype("float32")

    embs @ qv
    t0 = time.perf_counter()
    for _ in range(5):
        _ = embs @ qv
    t_np = (time.perf_counter() - t0) / 5

    col = client.get_or_create_collection(f"bench{n}")
    for s in range(0, n, 5000):
        e = min(s + 5000, n)
        col.add(ids=[f"i{i}" for i in range(s, e)], embeddings=embs[s:e].tolist())
    q = qv.tolist()
    col.query(query_embeddings=[q], n_results=3)
    t0 = time.perf_counter()
    for _ in range(5):
        col.query(query_embeddings=[q], n_results=3)
    t_ch = (time.perf_counter() - t0) / 5

    print(f"{n:>8} | {t_np:>10.5f}s | {t_ch:>10.5f}s")
