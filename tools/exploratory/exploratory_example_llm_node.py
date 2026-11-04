# validation documents only (the test split is never read): the LLM node quoted in the paper
import sys, json
from itertools import combinations
sys.path.insert(0, 'src')
import numpy as np
from taxorec import data as D
from taxorec.common import load_config
from taxorec.pipelines import Layout, corpus_splits
cfg = load_config('configs/amazon_fashion.yaml')
L = Layout(cfg)
val = corpus_splits(cfg, D.Corpus.load(L.corpus))['val']
print('val docs', val.n_docs)
t = json.load(open('outputs/amazon_fashion/taxonomies/amendment/llm_topdown@seed42.json', encoding='utf8'))
for n in t['nodes']:
    if 'petite_woman' in n['terms'][:10]:
        terms = n['terms'][:10]
        ids = val.ids(terms)
        print(terms, len(ids))
        b = (val.term_doc[:, ids] > 0).astype(np.float64)
        co = (b.T @ b).toarray()
        print('df', np.diag(co).astype(int).tolist())
        pairs = list(combinations(range(len(ids)), 2))
        z = sum(co[i, j] == 0 for i, j in pairs)
        print('pairs', len(pairs), 'zero', z)
        names = ['petite_woman', 'curvy_girl', 'hourglass_shape', 'pear_shape']
        idx = [terms.index(x) for x in names]
        for a, c in combinations(idx, 2):
            print(terms[a], terms[c], int(co[a, c]))
