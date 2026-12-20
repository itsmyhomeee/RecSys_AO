"Финальный ранкер: обучение на отсечках 1−5 дней"
import importlib
from cands import NON_FEATURES

T = importlib.import_module('07_train')
tr = T.load_train([1, 2, 3, 4, 5])
feats = [c for c in tr.columns if c not in NON_FEATURES]
T.fit(tr, feats, 400, seed=2, num_leaves=31).save_model('work/lgb_final.txt')
print('saved', len(feats), 'features', tr['q'].n_unique(), 'groups')
