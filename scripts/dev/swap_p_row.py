"""on the box, once: keep the first P row (other head start) in results/align/, put the aligned runs into the long table"""
import fcntl, io
import pandas as pd
with open("results/pepbench_long.csv", "r+") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    d = pd.read_csv(f, dtype=str, keep_default_na=False); p = d.model_tag == "PepBERT-large-UniParc"
    d[p].to_csv("results/align/p_row_first_run.csv", index=False)
    a = pd.read_csv("results/align/p_aligned.csv", dtype=str, keep_default_na=False)
    n = a.groupby("dataset").run_seed.nunique(); a = a[a.dataset.isin(n[n == 5].index)]
    b = io.StringIO(); pd.concat([d[~p], a]).to_csv(b, index=False)
    f.seek(0); f.truncate(); f.write(b.getvalue()); f.flush()
print("moved", int(p.sum()), "rows; added", len(a), "rows of", a.dataset.nunique(), "data sets; other rows kept", int((~p).sum()))
