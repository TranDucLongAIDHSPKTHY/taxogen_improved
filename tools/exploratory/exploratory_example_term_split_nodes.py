# validation documents only (the test split is never read): nodes of the SBERT+k-means tree whose
# top terms rarely co-occur, quoted in the paper
import sys, json
from itertools import combinations
sys.path.insert(0, 'src')
import numpy as np
from taxorec import data as D
from taxorec.common import load_config
from taxorec.pipelines import Layout, corpus_splits
for ds in ['amazon_fashion']:
    cfg = load_config(f'configs/{ds}.yaml')
    L = Layout(cfg)
    val = corpus_splits(cfg, D.Corpus.load(L.corpus))['val']
    t = json.load(open(f'outputs/{ds}/taxonomies/sbert_kmeans.json', encoding='utf8'))
    print(ds, 'val docs', val.n_docs, 'nodes', len(t['nodes']))
    rows = []
    for n in t['nodes']:
        terms = n['terms'][:10]
        if len(terms) < 5: continue
        ids = val.ids(terms)
        if len(ids) < 5: continue
        b = (val.term_doc[:, ids] > 0).astype(np.float64)
        co = (b.T @ b).toarray()
        pairs = list(combinations(range(len(ids)), 2))
        z = sum(co[i, j] == 0 for i, j in pairs) / len(pairs)
        rows.append((z, n['level'], terms, np.diag(co).astype(int).tolist()))
    rows.sort(key=lambda r: -r[0])
    print('mean zero share', round(float(np.mean([r[0] for r in rows])), 3))
    for r in rows[:9]:
        print(round(r[0], 2), r[1], r[2], r[3])
