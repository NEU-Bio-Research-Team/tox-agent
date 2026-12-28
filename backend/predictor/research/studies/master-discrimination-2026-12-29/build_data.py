"""Collect saved discrimination evidence without fitting any model."""
from collections import defaultdict
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
V3 = ROOT / 'v3-cases-run/smilesgnn-v3-cases'
V6 = ROOT / 'smilesgnn-v6'
V7 = ROOT / 'smilesgnn-v7'
V7_FULL = V7 / 'runs/full'
V7_RESCUE = V7 / 'runs/rescue_cv_2026-12-29'
CONTEXT = V7_RESCUE / 'context_cv'
FOLLOW = CONTEXT / 'followup'
REPART = FOLLOW / 'repartition_cv'
EVAL = ROOT / 'checkpoint-eval-2026-12-28'
INV = ROOT / 'checkpoint-inventory-run/checkpoint-inventory-2026-12-28'
EXPL = ROOT / 'explainer-run/explainer-handoff-2026-12-28'
TASKS = ['NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD',
         'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53']
COLS = {'herg': [0], 'tox21': list(range(1, 13)), 'clintox': [13]}
LABEL = {'herg': 'hERG', 'tox21': 'Tox21', 'clintox': 'ClinTox'}
FIXED_N = {('herg','validation'): 1344, ('herg','test'): 2690, ('herg','external'): 1714,
           ('tox21','validation'): 782, ('tox21','test'): 783,
           ('clintox','validation'): 148, ('clintox','test'): 148}
CV_N = {'herg': 9411, 'tox21': 6258}
CV_K = {'herg': 5, 'tox21': 3}
LOCAL_DUAL = {'pretrained_2head_herg_chemberta_model': 'ChemBERTa-v1',
              'pretrained_2head_herg_chemberta_quick': 'ChemBERTa-quick',
              'pretrained_2head_herg_pubchem_model': 'PubChem-v1'}
ARCHIVED_DUAL = {**LOCAL_DUAL, 'pretrained_2head_herg_molformer_model': 'MolFormer-full',
                 'pretrained_2head_herg_molformer_quick': 'MolFormer-quick',
                 'pretrained_2head_herg_pubchem_quick': 'PubChem-quick'}
RF6 = 'v6 RF bank'
VOCAB = defaultdict(dict)


def rel(path):
    return str(Path(path).relative_to(ROOT))


def paths(*items):
    return ' | '.join(rel(p) for p in items)


def matrix(a):
    a = np.asarray(a)
    return a[:, None] if a.ndim == 1 else a


def discrimination(y, p):
    """Tie-aware ROC AUC and stepwise AP, masking labels before sorting."""
    result = []
    for label, score in zip(y.T, p.T, strict=True):
        keep = np.isfinite(label)
        label, score = label[keep], score[keep]
        assert np.isfinite(score).all() and np.isin(label, [0, 1]).all()
        positive = int(label.sum())
        negative = len(label)-positive
        if not positive or not negative:
            result.append((np.nan, np.nan, len(label), positive))
            continue
        order = np.argsort(-score, kind='stable')
        label, score = label[order], score[order]
        stop = np.r_[np.flatnonzero(score[1:] != score[:-1]), len(score)-1]
        cp = np.cumsum(label, dtype=np.float64)[stop]
        cn = stop+1-cp
        tp = np.diff(np.r_[0, cp])
        tn = np.diff(np.r_[0, cn])
        roc = np.dot(tp, negative-cn+tn/2)/(positive*negative)
        ap = np.dot(tp, cp/(stop+1))/positive
        result.append((roc, ap, len(label), positive))
    return np.asarray(result, dtype=float)


def score_pair(y, p):
    per = discrimination(matrix(y), matrix(p))
    valid = np.isfinite(per[:, 0])
    return per[valid, :2].mean(0) if valid.any() else np.full(2, np.nan)


def protocol_name(ds, split):
    if split == 'external':
        return 'ChEMBL37 2021+ matched holdout'
    if ds == 'clintox':
        return 'Paper split (raw SMILES)'
    return 'Frozen Karim scaffold' if ds == 'herg' else 'Frozen DeepChem scaffold'


def fixed_cohort(ds, split):
    return f'{ds}_frozen_{split}' if split != 'external' else 'herg_external_chembl37'


def cv_cohort(ds, new=False):
    return f'{ds}_train_scaffold_cv_{"repartition" if new else "original"}'


def cts_fold_cohort(fold, split):
    return f'clintox_cts5_{split}_fold{fold}'


def task_names(ds):
    return TASKS if ds == 'tox21' else [LABEL[ds]]


def stats_values(per):
    mask = np.isfinite(per[:, 0])
    values = per[mask, :2].mean(0) if mask.any() else [np.nan,np.nan]
    return dict(auroc=values[0], ap=values[1], valid_tasks=int(mask.sum()),
                n_labelled=int(per[mask, 2].sum()), n_positive=int(per[mask, 3].sum()))


def category(views):
    k = str(views)
    if 'offset' in k:
        return 'RF + neural residual'
    if 's' in k and any(c in k for c in ('g', 'p', 'h', 'u')):
        return 'Sequence + graph'
    return 'Neural model'


class Tables:
    def __init__(self):
        self.master = []
        self.runs = []
        self.tasks = []
        self.archive = []
        self.checks = []
        self.releases = []
        self.anchors = {}

    def recorded(self, target, ds, cohort, protocol, split, model, source, auroc, ap=None, **fields):
        record = dict(dataset=LABEL.get(ds, ds), cohort=cohort, protocol=protocol,
                      split=split, model=model, auroc=auroc, ap=ap, source=source)
        record.update(fields)
        getattr(self, target).append(record)
        return record

    def measured(self, target, ds, cohort, protocol, split, model, source, y, p,
                 task_detail=False, **fields):
        y, p = matrix(y), matrix(p)
        assert y.shape == p.shape, (cohort, model, y.shape, p.shape)
        per = discrimination(y,p)
        values = stats_values(per)
        row = self.recorded(target, ds, cohort, protocol, split, model, source,
                            n_molecules=y.shape[0], **values, **fields)
        if task_detail:
            for task, (auc, ap, n, pos) in zip(task_names(ds), per, strict=True):
                self.tasks.append({k: row[k] for k in ('dataset','cohort','protocol','split','model','source')} |
                                  dict(task=task, auroc=auc, ap=ap, n_labelled=int(n), n_positive=int(pos),
                                       metric_origin=row.get('metric_origin','Saved predictions')))
        return row

    def labels(self, cohort, y):
        y = matrix(y).astype(np.float32, copy=False)
        if cohort not in self.anchors:
            self.anchors[cohort] = y
        elif not np.array_equal(y, self.anchors[cohort], equal_nan=True):
            suffix = hashlib.sha256(np.nan_to_num(y,nan=-2).tobytes()).hexdigest()[:10]
            alternate = f'{cohort}_labels_{suffix}'
            if alternate not in self.anchors:
                self.checks.append(dict(check='Distinct label array', cohort=cohort, detail=alternate))
                self.anchors[alternate] = y
            cohort = alternate
        return cohort

    def verify_value(self, name, actual, recorded, source, tolerance=3e-6):
        if recorded is None or not np.isfinite(actual) or not np.isfinite(recorded):
            return
        if abs(actual-recorded)>tolerance:
            self.checks.append(dict(check=name, measured=actual, recorded=recorded, source=source))


def average_prob(preds):
    return np.stack(preds).mean(0)


def read_trials(t):
    grouped = defaultdict(list)
    for journal in sorted((V3/'results').glob('*.jsonl')):
        for line_number, line in enumerate(journal.open(),1):
            if not line.strip():
                continue
            record = json.loads(line)
            st, cfg, seed = record['stage'], record['cfg'], record['seed']
            model, fold = cfg['name'], record['fold']
            file = V3/'results/preds'/st/f'{model}_s{seed}.npz'
            assert file.is_file(), file
            fields = dict(family='SMILESGNN v3–v5 study', stage=st, case=model, seed=seed,
                          train_n=record['train_n'], parameters=record['params'],
                          best_epoch=record.get('best_epoch'), input_views=cfg.get('views'),
                          checkpoint_status='Prediction archive', metric_origin='Saved predictions',
                          logged_record=f'{rel(journal)}:{line_number}')
            kind = category(cfg.get('views'))
            if cfg.get('offset'):
                kind = 'RF + neural residual'
            name = f'{st} / {model}'
            with np.load(file,allow_pickle=False) as z:
                for split, tag in [('validation','v'),('test','t'),('external','e')]:
                    yp, pp = f'Y{tag}', f'P{tag}'
                    if yp not in z.files:
                        continue
                    source = rel(file)
                    dsv = np.full(len(z[yp]), 'herg') if split=='external' else z[f'ds{tag}']
                    yy, pred = z[yp], z[pp]
                    for ds in sorted(set(dsv)):
                        rows = dsv==ds
                        y, p = yy[rows][:,COLS[ds]], pred[rows][:,COLS[ds]]
                        cts = ds=='clintox' and fold>=0
                        cohort = cts_fold_cohort(fold,split) if cts else fixed_cohort(ds,split)
                        cohort = t.labels(cohort,y)
                        protocol = 'CTS5 parent-filtered scaffold folds' if cts else protocol_name(ds,split)
                        cols = dict(**fields, fold=fold if cts else None, predictor_type=kind,
                                    companion_cts5_fold=fold if ds!='clintox' and st.startswith('j_f') else None)
                        result = t.measured('runs', ds, cohort, protocol, split, name, source, y,p, **cols)
                        logged = (record.get('ext_auroc') if split=='external' else
                                  record.get('val_scores' if split=='validation' else 'test',{}).get(ds))
                        result['logged_auroc'] = logged
                        t.verify_value('v3–v5 recorded AUROC', result['auroc'], logged, source)
                        parent_st = re.sub(r'_f\d+$','',st) if cts else st
                        bundle = (ds, parent_st, model, split, protocol, kind)
                        grouped[bundle].append((fold if cts else None, seed, cohort, p, result))
    for (ds, st, case, split, protocol, kind), records in sorted(grouped.items()):
        is_cts = protocol.startswith('CTS5')
        if is_cts:
            if split!='test':
                continue
            per_fold = defaultdict(dict)
            for fold, seed, cohort, pred, _ in records:
                assert seed not in per_fold[fold]
                per_fold[fold][seed] = (cohort,pred)
            if set(per_fold)!=set(range(5)):
                t.checks.append(dict(check='Incomplete CTS5, detail only', source=st, detail=case))
                continue
            seeds = sorted(set.intersection(*(set(x) for x in per_fold.values())))
            if not seeds:
                continue
            y = np.concatenate([t.anchors[per_fold[f][seeds[0]][0]] for f in range(5)])
            assert len(y)==1380 and y.sum()==59, (st,case,y.shape)
            pred = np.concatenate([average_prob([per_fold[f][s][1] for s in seeds]) for f in range(5)])
            cohort = t.labels('clintox_cts5_pooled_test',y)
            own = np.stack([score_pair(y,np.concatenate([per_fold[f][s][1] for f in range(5)])) for s in seeds])
            aggregation = 'Pooled out-of-fold; probability mean within fold'
        else:
            if len({r[2] for r in records})!=1:
                t.checks.append(dict(check='Different seed label arrays, detail only', source=st, detail=f'{case} {ds} {split}'))
                continue
            cohort = records[0][2]
            y = t.anchors[cohort]
            seeds = sorted(r[1] for r in records)
            pred = average_prob([r[3] for r in records])
            own = np.array([(r[4]['auroc'],r[4]['ap']) for r in records])
            aggregation = 'Probability mean over seeds' if len(seeds)>1 else 'Single saved predictor'
        src = rel(V3/'results/preds') + f'/{st}{"_f*" if is_cts else ""}/{case}_s*.npz'
        t.measured('master',ds,cohort,protocol,split,f'{st} / {case}',src,y,pred, task_detail=True,
                   family='SMILESGNN v3–v5 study', stage=st, case=case,
                   input_views=records[0][4]['input_views'], predictor_type=kind, aggregation=aggregation,
                   n_models=len(seeds)*(5 if is_cts else 1), n_seeds=len(seeds), n_folds=5 if is_cts else None,
                   seeds=','.join(map(str,seeds)), mean_seed_auroc=np.nanmean(own[:,0]) if np.isfinite(own[:,0]).any() else None,
                   mean_seed_ap=np.nanmean(own[:,1]) if np.isfinite(own[:,1]).any() else None,
                   seed_sd_auroc=np.nanstd(own[:,0]) if np.isfinite(own[:,0]).any() else None,
                   metric_origin='Saved predictions', checkpoint_status='Prediction archive')


def safe_number(value):
    try:
        n = float(value)
    except (TypeError,ValueError):
        return None
    return n if np.isfinite(n) else None


def fixed_record(t, ds, split, name, file, auroc, ap=None, **fields):
    return t.recorded('master', ds, fixed_cohort(ds,split), protocol_name(ds,split),split,name,rel(file),
                      auroc, ap, n_molecules=FIXED_N[(ds,split)], **fields)


def from_saved(t, ds, split, name, source, p, **fields):
    cohort = fixed_cohort(ds, split)
    return t.measured('master', ds, cohort, protocol_name(ds,split), split, name, source,
                      t.anchors[cohort], p, task_detail=True, **fields)


def prior_baselines(t):
    file = V3/'results/baselines.json'
    for key, m in json.loads(file.read_text()).items():
        ds, pool, kind = key.split('|')
        fields = dict(n_molecules=m.get('n_test',1380), family='v3 fingerprint comparator', fit_pool=pool,
                      metric_origin='Recorded baseline', predictor_type='Classical baseline',
                      valid_tasks=len(m.get('per_task',[None])), checkpoint_status='Metrics only',
                      auroc_ci_low=m.get('ci',[None,None])[0], auroc_ci_high=m.get('ci',[None,None])[1])
        name = f'v3 bits / {kind} ({pool})'
        if ds.startswith('clintox_f'):
            fold = int(ds[-1])
            t.recorded('runs','clintox',cts_fold_cohort(fold,'test'), 'CTS5 parent-filtered scaffold folds',
                       'test',name,rel(file),m['auroc'], fold=fold, **fields)
        elif ds=='cts5_pooled':
            t.recorded('master','clintox','clintox_cts5_pooled_test','CTS5 parent-filtered scaffold folds',
                       'test',name,rel(file),m['auroc'], n_folds=5, n_positive=59, mean_fold_auroc=m.get('per_fold_mean'), aggregation='Pooled out-of-fold', **fields)
        else:
            data = t.recorded('master',ds,fixed_cohort(ds,'test'),protocol_name(ds,'test'),'test',name,rel(file),
                              m['auroc'],**fields)
            for task, auc in zip(task_names(ds),m.get('per_task',[]),strict=True):
                t.tasks.append({k: data[k] for k in ('dataset','cohort','protocol','split','model','source')} |
                               dict(task=task,auroc=auc,metric_origin='Recorded baseline'))

    file = V3/'results/ext_baselines.npz'
    with np.load(file,allow_pickle=False) as z:
        cohort = t.labels('herg_external_chembl37',z['y'])
        assert cohort=='herg_external_chembl37'
        for key in (k for k in z.files if '|' in k):
            kind,pool = key.split('|')
            from_saved(t,'herg','external',f'v3 bits / {kind} ({pool})',rel(file),z[key],
                       family='v3 fingerprint comparator', fit_pool=pool, predictor_type='Classical baseline',
                       metric_origin='Saved predictions', checkpoint_status='Prediction archive')

    for ds in ('herg','tox21'):
        for directory, name in [('offsets','v4 RF bank offset'), ('offsets_v5','v5 improved base'),
                                ('offsets_v5x','v5 improved base + level 2')]:
            if ds=='herg' and directory=='offsets_v5x':
                continue
            file = V3/'results'/directory/f'{ds}.npz'
            with np.load(file,allow_pickle=False) as z:
                for split,key in [('validation','val'),('test','test')]:
                    from_saved(t,ds,split,name,rel(file),z[key][:,COLS[ds]],
                               family='v4/v5 tabular base', predictor_type='Tabular baseline',
                               metric_origin='Saved logits', checkpoint_status='Prediction archive')
    file = V3/'analysis/out_da12_v4_final.txt'
    txt = file.read_text()
    if (found:=re.search(r'EXT hERG[^\n]*\n\s+R alone ([0-9.]+)',txt)) or (
            found:=re.search(r'external[^\n]*\n\s+R alone ([0-9.]+)',txt,re.I)):
        fixed_record(t,'herg','external','v4 RF bank offset',file,float(found[1]),family='v4/v5 tabular base',
                     predictor_type='Tabular baseline',metric_origin='Recorded baseline',precision=4)
    pred,y = [],[]
    for fold in range(5):
        file = V3/f'results/offsets/cts5_f{fold}.npz'
        with np.load(file,allow_pickle=False) as z:
            pred.append(z['test'][:,13])
        y.append(t.anchors[cts_fold_cohort(fold,'test')])
    t.measured('master','clintox','clintox_cts5_pooled_test','CTS5 parent-filtered scaffold folds','test',
               'v4 RF bank offset',rel(V3/'results/offsets')+'/cts5_f*.npz',np.concatenate(y),np.concatenate(pred),
               family='v4/v5 tabular base', predictor_type='Tabular baseline', metric_origin='Saved logits',
               checkpoint_status='Prediction archive', aggregation='Pooled out-of-fold', n_folds=5)

    file = V3/'analysis/da4_feature_families.csv'
    for row in pd.read_csv(file).itertuples(index=False):
        name = f'v3 feature bank / {row.learner} {row.family}'
        common = dict(family='Classical feature study',predictor_type='Classical baseline',
                      metric_origin='Recorded baseline',checkpoint_status='Metrics only')
        for ds,split,val in [('herg','test',row.herg_test), ('herg','external',row.herg_ext),
                             ('tox21','test',row.tox21_macro)]:
            if np.isfinite(val):
                fixed_record(t,ds,split,name,file,val,**common)
        if np.isfinite(row.cts5_pooled):
            t.recorded('master','clintox','clintox_cts5_pooled_test','CTS5 parent-filtered scaffold folds',
                       'test',name,rel(file),row.cts5_pooled,aggregation='Pooled out-of-fold',
                       n_folds=5,n_molecules=1380,mean_fold_auroc=row.cts5_foldmean,**common)

    file = V3/'analysis/out_da16_clintox_more.txt'
    for name, val, auc in re.findall(r'^\s*(.*?)\s+val ([0-9.]+)\s+test pooled ([0-9.]+)',file.read_text(),re.M):
        t.recorded('master','clintox','clintox_cts5_pooled_test','CTS5 parent-filtered scaffold folds',
                   'test',f'v5 CTS5 / {name}',rel(file),float(auc),family='v5 classical heads',
                   n_folds=5,n_molecules=1380,n_positive=59,mean_fold_val_auroc=float(val),
                   aggregation='Pooled out-of-fold',predictor_type='Classical baseline',
                   checkpoint_status='Metrics only',metric_origin='Recorded baseline',precision=3)


def v5_baselines(t):
    import ast
    definition = V3/'analysis/da17_base_ensembles.py'
    tree = ast.parse(definition.read_text())
    ens = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and
               any(isinstance(k,ast.Name) and k.id=='ENS' for k in n.targets))
    file = V3/'analysis/v5_base_preds.npz'
    ref = pd.read_csv(V3/'analysis/v5_base_scores.csv').set_index(['dataset','features','learner'])
    fields = dict(family='v5 tabular base', metric_origin='Saved predictions', checkpoint_status='Prediction archive')
    with np.load(file,allow_pickle=False) as z:
        for key in z.files:
            bank, learner, dataset, side = key.split('|')
            ds, split = dataset.lower(), 'validation' if side=='val' else 'test'
            row = from_saved(t,ds,split,f'v5 {bank} / {learner}',rel(file),z[key],
                             predictor_type='Classical baseline',**fields)
            t.verify_value('v5 baseline AUROC',row['auroc'],ref.loc[(dataset,bank,learner),side],rel(file))
        for dataset, variants in ens.items():
            for model, members in variants.items():
                for side in ('val','test'):
                    pp = [rankdata(z[f'{b}|{c}|{dataset}|{side}'],axis=0)/len(z[f'{b}|{c}|{dataset}|{side}'])
                          for b,c in members]
                    from_saved(t,dataset.lower(),'validation' if side=='val' else 'test',
                               f'v5 rank / {model}',paths(file,definition),average_prob(pp),
                               predictor_type='Rank ensemble',n_models=len(members),aggregation='Mean ranks',**fields)


def key_values(file):
    return dict(re.findall(r'^([A-Za-z][\w-]*):\s*([^\n]+)',file.read_text(),re.M))


def checkpoint_eval(t):
    perf = EVAL/'out/perf_table.csv'
    stored = {row.model: row for row in pd.read_csv(perf).itertuples(index=False)}
    dual_file = ROOT/'explainer-run/investigation-2026-12-28/preds.npz'
    mol_file = EVAL/'out/preds_molformer.npz'
    base = {}
    with np.load(dual_file,allow_pickle=False) as dual, np.load(mol_file,allow_pickle=False) as mol:
        for identifier, name in LOCAL_DUAL.items():
            mid = {'ChemBERTa-v1':'chemberta-v1','ChemBERTa-quick':'chemberta-quick-v1',
                   'PubChem-v1':'pubchem-v1'}[name]
            base[name] = ({(ds,side): dual[f'herg-tox21-{mid}|{ds}|{side}']
                           for ds in ('herg','tox21') for side in ('val','test')}, rel(dual_file),
                          'Local weights', 'Checkpoint replay', 1)
        for short, name in [('full','MolFormer-full'),('quick','MolFormer-quick')]:
            base[name] = ({(ds,side): mol[f'molformer-{short}|det|{ds}|{side}']
                           for ds in ('herg','tox21') for side in ('val','test')}, rel(mol_file),
                          'Archived replay; weights absent', 'Checkpoint replay (deterministic)', 1)
            key = f'{name} (mean of 5 random-feature draws)'
            base[key] = ({(ds,'test'):average_prob([mol[f'molformer-{short}|sto{i}|{ds}|test'] for i in range(5)])
                          for ds in ('herg','tox21')},rel(mol_file),
                         'Archived replay; weights absent','Five stochastic passes of one checkpoint',1)
    for name,members in [
        ('ENS ChemBERTa-v1 + MolFormer-full (prob mean)',('ChemBERTa-v1','MolFormer-full')),
        ('ENS ChemBERTa-v1 + MolFormer-full + PubChem-v1 (prob mean)',('ChemBERTa-v1','MolFormer-full','PubChem-v1')),
    ]:
        pred = {key:average_prob([base[x][0][key] for x in members]) for key in base[members[0]][0]}
        base[name] = (pred,paths(dual_file,mol_file),'Prediction ensemble','Probability mean',len(members))

    for name,row in stored.items():
        for ds,prefix in [('herg','herg'),('tox21','tox')]:
            lo,hi = getattr(row,f'{prefix}_lo'),getattr(row,f'{prefix}_hi')
            for side,split in [('val','validation'),('test','test')]:
                recorded = getattr(row,f'{prefix}_{side}')
                if not np.isfinite(recorded):
                    continue
                common = dict(family='Checkpoint benchmark replay',valid_tasks=12 if ds=='tox21' else 1)
                if side=='test':
                    common.update(auroc_ci_low=lo,auroc_ci_high=hi,ci_method='Paired molecule bootstrap, archived')
                if name in base:
                    pred,source,available,aggregation,n_models = base[name]
                    result = from_saved(t,ds,split,name,source+' | '+rel(perf),pred[ds,side],
                                        **{k:v for k,v in common.items() if k!='valid_tasks'},
                                        predictor_type='Checkpoint' if n_models==1 else 'Ensemble',
                                        aggregation=aggregation,n_models=n_models,
                                        n_passes=5 if '5 random-feature' in name else 1,
                                        metric_origin='Saved predictions; replay AUROC verified',
                                        checkpoint_status=available)
                    t.verify_value('Replay table AUROC',result['auroc'],recorded,rel(perf))
                else:
                    if name.startswith('RF + '):
                        kind,method = 'RF hybrid','Mean ranks'
                        count = name.count(' + ')+1
                    else:
                        kind,method,count = 'Classical baseline','Single RF',1
                    fixed_record(t,ds,split,name,perf,recorded,**common,predictor_type=kind,
                                 aggregation=method,n_models=count,metric_origin='Recorded replay',
                                 checkpoint_status='Metrics only (predictions not saved here)')


def release_model(t, name, ds, split, source, m, status, verified_rank):
    auc = m.get('macro_auc_roc' if ds=='tox21' else 'auc_roc')
    raw_ap = m.get('macro_pr_auc' if ds=='tox21' else 'pr_auc')
    fields = dict(n_molecules=m.get('n_samples',FIXED_N[(ds,split)]),
                  valid_tasks=m.get('num_valid_tasks',1), checkpoint_status=status,
                  accuracy=m.get('macro_accuracy' if ds=='tox21' else 'accuracy'),
                  f1=m.get('macro_f1' if ds=='tox21' else 'f1'),
                  sensitivity=m.get('sensitivity'),specificity=m.get('specificity'),threshold=m.get('threshold'),
                  positive_rate=m.get('positive_rate'), family='Recorded checkpoint releases',
                  metric_origin='Published-in-workspace checkpoint metric')
    fields.update({k:m[k] for k in ('tn','fp','fn','tp') if k in m})
    target = 'master' if verified_rank else 'archive'
    t.recorded(target,ds,fixed_cohort(ds,split),protocol_name(ds,split),split,name,rel(source),auc,raw_ap,**fields)
    if not verified_rank:
        note = 'Parallel recorded value; canonical replay is in master.'
    else:
        note = 'Archived split protocol; row identities are not independently verified.'
    fields['notes'] = note
    if not verified_rank:
        t.archive[-1]['notes'] = note
    data=m.get('task_metrics',m.get('per_task_auc_roc',{}))
    if ds=='tox21' and isinstance(data,dict):
        for task,d in data.items():
            if isinstance(d,dict):
                task_auroc=d.get('auc_roc')
                task_ap=d.get('pr_auc')
                ext={k:d.get(k) for k in ('n_valid','n_samples','accuracy','f1','threshold') if k in d}
            else:
                task_auroc=d
                task_ap=m.get('per_task_pr_auc',{}).get(task)
                ext={}
            if task_auroc is not None:
                t.tasks.append(dict(dataset='Tox21',cohort=fixed_cohort(ds,split),split=split,model=name,
                                    task=task,auroc=task_auroc,ap=task_ap,source=rel(source),
                                    metric_origin='Recorded release',**ext))


def checkpoint_archive(t):
    for artifact,name in LOCAL_DUAL.items():
        source=EXPL/'.data/models'/artifact/'pretrained_2head_herg_tox21_metrics.json'
        data=json.loads(source.read_text())
        for key,split in [('test','test'),('validation','validation')]:
            for ds in ('herg','tox21'):
                release_model(t,name,ds,split,source,data[key][ds],'Local weights',False)
    directory=INV/'ensembles'
    combined=directory/'dualhead_model_ranking.csv'
    for row in pd.read_csv(combined).itertuples(index=False):
        if row.model in ARCHIVED_DUAL:
            name=ARCHIVED_DUAL[row.model]
            status='Local weights' if row.model in LOCAL_DUAL else 'Archived metrics; weights absent'
            duplicate=row.model in LOCAL_DUAL
            if not duplicate:
                for ds,auc,ap in [('herg',row.herg_auc_roc,row.herg_pr_auc),('tox21',row.tox21_macro_auc_roc,row.tox21_macro_pr_auc)]:
                    t.recorded('archive',ds,fixed_cohort(ds,'test'),protocol_name(ds,'test'),'test',name,rel(combined),
                               auc,ap,checkpoint_status=status,family='Recorded checkpoint releases',
                               n_molecules=FIXED_N[ds,'test'],metric_origin='Recorded model ranking',
                               notes='Archived checkpoint metric; see deterministic replay where available.')
        else:
            mapping = {'dualhead_ensemble3_simple':'dualhead_ensemble3',
                       'dualhead_ensemble5_simple':'dualhead_ensemble5',
                       'dualhead_ensemble6_simple':'dualhead_ensemble6',
                       'dualhead_ensemble3_weighted':'dualhead_weighted_ensemble3'}
            sub = mapping[row.model]
            source = directory/sub/'dualhead_metrics.json'
            data = json.loads(source.read_text())
            for ds in ('herg','tox21'):
                duplicate_h = ds=='herg' and sub in ('dualhead_ensemble5','dualhead_ensemble6')
                release_model(t,row.model,ds,'test',source,data[ds],
                              'Ensemble of archived members',not duplicate_h)
                if duplicate_h:
                    t.archive[-1]['notes'] = 'Same two hERG members and scores as dualhead_ensemble3_simple.'
        t.releases.append(dict(model=row.model, type=row.type, reported_rank_beta3=row.rank,
                               tox21_macro_auroc=row.tox21_macro_auc_roc,tox21_macro_ap=row.tox21_macro_pr_auc,
                               herg_auroc=row.herg_auc_roc,herg_ap=row.herg_pr_auc,
                               joint_unweighted=row.joint_auc_unweighted,joint_beta3=row.joint_auc_beta3,
                               source=rel(combined),recorded_source=row.source))

    for folder in ('tox21_ensemble','tox21_ensemble5','tox21_ensemble6','tox21_weighted_ensemble'):
        source=next((directory/folder).glob('*metrics.txt'))
        vals=key_values(source)
        for key,value in vals.items():
            if not key.endswith('_mean_auc_roc'):
                continue
            prefix=key.removesuffix('_mean_auc_roc')
            label=folder if folder!='tox21_weighted_ensemble' else f'{folder} / {prefix}'
            t.recorded('archive','tox21','tox21_legacy_ensemble_test','Legacy ensemble test (cohort not matched to frozen v3)',
                       'test',label,rel(source),float(value),safe_number(vals.get(prefix+'_mean_pr_auc')),
                       family='Legacy model ensembles',predictor_type='Ensemble',checkpoint_status='Archived metrics only',
                       metric_origin='Recorded ensemble metric',precision=4,
                       notes='Exact test row identity not verifiable from archived ensemble metrics.')
            key_prefix='weighted' if prefix=='weighted_ensemble' else prefix
            for task in TASKS:
                auc=safe_number(vals.get(f'{key_prefix}_auc_{task}'))
                if auc is not None:
                    t.tasks.append(dict(dataset='Tox21',cohort='tox21_legacy_ensemble_test',split='test',
                                        model=label,task=task,auroc=auc,source=rel(source),metric_origin='Recorded release'))
        if 'best_combo' in vals:
            t.recorded('archive','tox21','tox21_legacy_ensemble_test','Legacy ensemble test','test',
                       f'{folder} best combo / {vals["best_combo"]}',rel(source),safe_number(vals['best_combo_auc']),
                       family='Legacy model ensembles',metric_origin='Recorded test-selected combo',
                       notes='Combo chosen on this same test set; preserved outside the leaderboard.')

    file=INV/'clintox/served_v1_2026-03-31/smilesgnn_model_metrics.txt'
    m=key_values(file)
    t.recorded('archive','clintox','clintox_paper_raw_format_diagnostic','Paper split (format-sensitive)','test',
               'ClinTox SMILESGNN served v1 / original format',rel(file),float(m['test_auc_roc']),
               float(m['test_pr_auc']),family='Recorded checkpoint releases',n_molecules=148,n_positive=10,
               checkpoint_status='Local weights',accuracy=float(m['test_accuracy']),f1=float(m['test_f1']),
               metric_origin='Recorded checkpoint metric',notes='Raw-format diagnostic. The tokenizer sensitivity prevents comparison with CTS5.')


def diagnostic_scores(t):
    file=EVAL/'out/clintox_probe_preds.npz'
    log=EVAL/'out/clintox_probe.log'
    labels=['Raw input','Canonical','RDKit writer, input order','Random atom order 1','Random atom order 2',
            'Neutralised, input order','Neutralised, canonical','Standardised, input order','Standardised, canonical']
    bounds=re.findall(r'([0-9.]+) \[([0-9.]+), ([0-9.]+)\]',log.read_text())
    with np.load(file,allow_pickle=False) as z:
        y=z['y']
        keys=[k for k in z.files if k!='y']
        assert len(keys)==len(labels)==len(bounds)
        for key,label,b in zip(keys,labels,bounds,strict=True):
            t.measured('archive','clintox','clintox_paper_raw_format_diagnostic','Paper split (format sensitivity)',
                       'test',f'ClinTox served v1 probe / {label}',paths(file,log),y,z[key],
                       family='Checkpoint format sensitivity', checkpoint_status='Local weights',
                       metric_origin='Saved diagnostic probabilities',auroc_ci_low=float(b[1]),
                       auroc_ci_high=float(b[2]),ci_method='Archived paired molecule bootstrap',
                       notes='Diagnostic views of the same 148 molecules and checkpoint.')
    log=EVAL/'out/robust_smiles.log'
    pattern=r'^(.+?)\s+hERG canonical ([0-9.]+) -> random order ([0-9.]+).*?Tox21 macro ([0-9.]+) -> ([0-9.]+)'
    for name,h0,h1,t0,t1 in re.findall(pattern,log.read_text(),re.M):
        for ds,a,b in [('herg',h0,h1),('tox21',t0,t1)]:
            t.recorded('archive',ds,f'{ds}_atom_order_diagnostic', 'Random atom-order probe','test',
                       name.strip(),rel(log),float(b),reference_auroc=float(a),
                       metric_origin='Recorded diagnostic',family='Checkpoint format sensitivity',
                       notes='Random SMILES probe, displayed alongside the canonical reference only.')


def cached_labels(ds, side):
    return pd.read_csv(V3/'data/splits'/f'{ds}_{side}.csv').iloc[:,1:].to_numpy(dtype=np.float32)


def cv_summary(t, ds, cohort, model, bundle, source, family, predictor_type):
    expected = set(range(CV_K[ds]))
    assert set(bundle)==expected, (model, set(bundle))
    all_rows = np.concatenate([bundle[f][0] for f in sorted(bundle)])
    np.testing.assert_array_equal(np.sort(all_rows), np.arange(CV_N[ds]))
    all_tasks = []
    one = []
    folds = CV_K[ds]
    counts = set()
    for f,(rows, y, ps, src, seeds) in sorted(bundle.items()):
        pred = average_prob(ps)
        all_tasks.append(discrimination(y,pred))
        stats = [score_pair(y,p) for p in ps]
        one.extend(stats)
        counts.add(len(ps))
        for seed,p in zip(seeds,ps,strict=True):
            t.measured('runs',ds,cohort,'Scaffold CV within training pool','CV holdout',model,src,y,p,
                       family=family, fold=f, seed=seed, predictor_type=predictor_type,
                       metric_origin='Saved fold predictions',checkpoint_status='Prediction archive')
    assert len(counts)==1
    per = np.stack(all_tasks)
    task = np.concatenate([np.nanmean(per[:,:,:2],axis=0),per[:,:,2:].sum(0)],axis=1)
    values = stats_values(task)
    result = t.recorded('master',ds,cohort,'Scaffold CV within training pool','CV holdout',model,source,
                        **values, family=family,predictor_type=predictor_type,n_molecules=CV_N[ds],
                        n_folds=folds,n_models=next(iter(counts)), n_seeds=next(iter(counts)),
                        aggregation='Mean over scaffold folds; probability mean within each fold',
                        mean_seed_auroc=float(np.nanmean(np.asarray(one)[:,0])),
                        mean_seed_ap=float(np.nanmean(np.asarray(one)[:,1])),
                        metric_origin='Saved fold predictions',checkpoint_status='Prediction archive')
    for name,(auc,ap,n,pos) in zip(task_names(ds),task,strict=True):
        t.tasks.append({k: result[k] for k in ('dataset','cohort','protocol','split','model','source')} |
                       dict(task=name,auroc=auc,ap=ap,n_labelled=int(n),n_positive=int(pos),
                            metric_origin='Fold-macro discrimination'))
    return result


def v6_scores(t, train, val):
    val_ledger = pd.read_csv(V6/'tables/summary.csv').set_index(['dataset','case'])
    fold_ledger = pd.read_csv(V6/'tables/combined_cv.csv').set_index(['dataset','case'])
    for ds in ('herg','tox21'):
        # v6's newly trained heads. The old comparators in summary.csv are already in the v3–v5 archive.
        names = {p.stem.split('_')[1] for p in (V6/'out').glob(ds+'_*_0.npz')}
        for case in sorted(names):
            files = [V6/f'out/{ds}_{case}_{k}.npz' for k in range(3)]
            pp = []
            for seed,file in enumerate(files):
                with np.load(file,allow_pickle=False) as z:
                    p = z['p'][0]
                t.measured('runs',ds,fixed_cohort(ds,'validation'),protocol_name(ds,'validation'),'validation',
                           f'v6 {case}',rel(file),val[ds],p,seed=seed,family='SMILESGNN v6',
                           checkpoint_status='Prediction archive',metric_origin='Saved validation predictions')
                pp.append(p)
            r = from_saved(t,ds,'validation',f'v6 {case}',rel(V6/'out')+f'/{ds}_{case}_*.npz',
                           average_prob(pp),family='SMILESGNN v6',predictor_type='Neural head',
                           n_models=3,n_seeds=3,aggregation='Probability mean over seeds',
                           metric_origin='Saved predictions',checkpoint_status='Prediction archive')
            t.verify_value('v6 validation table match',r['auroc'],val_ledger.loc[ds,case]['ensemble'],r['source'])

        by_case = defaultdict(dict)
        for dirname in ('cv','bridge'):
            regex = re.compile(rf'^{ds}_(.+)_(?:fold)?(\d+|val)\.npz$')
            for file in sorted((V6/dirname).glob(ds+'_*.npz')):
                match = regex.fullmatch(file.name)
                assert match,file
                case, fold = match.groups()
                with np.load(file,allow_pickle=False) as saved:
                    rows = saved['row']
                    pp = saved['p']
                    if pp.ndim==4:
                        pp = pp[:,0]
                if fold=='val':
                    np.testing.assert_array_equal(rows,np.arange(len(val[ds])))
                    from_saved(t,ds,'validation',f'v6 {case}',rel(file),average_prob(pp),
                               family='SMILESGNN v6',predictor_type='Neural head',n_models=len(pp),
                               aggregation='Probability mean over seeds',metric_origin='Saved predictions',
                               checkpoint_status='Prediction archive')
                else:
                    by_case[case][int(fold)] = (rows,train[ds][rows],pp,rel(file),list(range(len(pp))))
        for case, bundle in sorted(by_case.items()):
            model = RF6 if case=='RF' else f'v6 {case}'
            family = 'Scaffold RF baseline' if case=='RF' else 'SMILESGNN v6'
            kind = 'Classical baseline' if case=='RF' else 'Neural head'
            r = cv_summary(t,ds,cv_cohort(ds),model,bundle,rel(V6/'tables/combined_cv.csv'),family,kind)
            t.verify_value('v6 fold-macro table match',r['auroc'],fold_ledger.loc[ds,case]['ensemble'],r['source'])


def v7_checkpoints(t, train, val):
    import torch
    by_model = defaultdict(lambda:defaultdict(list))
    source_dir = V7_FULL/'downstream'
    for file in sorted(source_dir.glob('*.pt')):
        state = torch.load(file,map_location='cpu',weights_only=True,mmap=True)
        cfg = state['cfg']
        ds,side,case,init,seed = (cfg[k] for k in ('dataset','split','case','init','seed'))
        assert cfg['smoke'] is False
        pred, rows = state['p'].numpy(),state['rows'].numpy()
        y = (val if side=='val' else train)[ds][rows]
        name = f'v7 {case} ({init})'
        cohort = fixed_cohort(ds,'validation') if side=='val' else cv_cohort(ds)
        fold = None if side=='val' else int(side[1:])
        protocol = protocol_name(ds,'validation') if side=='val' else 'Scaffold CV within training pool'
        result = t.measured('runs',ds,cohort,protocol,'validation' if side=='val' else 'CV holdout',
                            name,rel(file),y,pred,fold=fold,seed=seed, family='SMILESGNN v7',
                            predictor_type='Neural checkpoint', checkpoint_status='Local weights',
                            checkpoint=rel(file),epochs=cfg['epochs'],metric_origin='Probabilities stored in checkpoint')
        t.verify_value('v7 checkpoint AUROC',result['auroc'],state['auroc'],rel(file))
        if side!='val':
            assert set(rows).isdisjoint(set(state['train_rows'].tolist()))
        by_model[ds,init,case][fold].append((seed,rows,y,pred))
    first = pd.read_csv(V7_FULL/'scores.csv').set_index(['dataset','init','case','split'])
    for (ds,init,case),members in sorted(by_model.items()):
        name = f'v7 {case} ({init})'
        if None in members:
            group=members[None]
            seeds=[x[0] for x in group]
            assert sorted(seeds)==[0,1,2]
            for _,rows,y,_ in group:
                np.testing.assert_array_equal(rows,np.arange(len(val[ds])))
                np.testing.assert_array_equal(y,val[ds])
            src=rel(source_dir)+f'/{init}_p*_{case}_{ds}_val_s*.pt'
            r=from_saved(t,ds,'validation',name,src,average_prob([x[3] for x in group]),
                         family='SMILESGNN v7',predictor_type='Neural checkpoint ensemble',
                         n_models=len(seeds),n_seeds=len(seeds),aggregation='Probability mean over seeds',
                         checkpoint_status='Local member weights',metric_origin='Probabilities stored in checkpoints')
            t.verify_value('v7 validation table match',r['auroc'],first.loc[ds,init,case,'val']['ensemble'],src)
        cv_members = {k:v for k,v in members.items() if k is not None}
        if cv_members:
            means=[]
            per_fold=[]
            for fold, group in cv_members.items():
                assert sorted(x[0] for x in group)==[0,1,2]
                _,rows,y,_=group[0]
                for _,others,_,_ in group:
                    np.testing.assert_array_equal(rows,others)
                with np.load(V6/f'cv/{ds}_RF_fold{fold}.npz',allow_pickle=False) as aligned:
                    np.testing.assert_array_equal(rows,aligned['row'])
                per = discrimination(y,average_prob([x[3] for x in group]))
                per_fold.append(per)
                metric = per[:,:2].mean(0)
                t.verify_value('v7 original CV fold rank input',metric[0],
                               first.loc[ds,init,case,f'f{fold}']['ensemble'],rel(source_dir))
                means.append(metric)
            assert set(cv_members)==set(range(CV_K[ds]))
            auc,ap=np.mean(means,axis=0)
            t.recorded('master',ds,cv_cohort(ds),'Scaffold CV within training pool','CV holdout',name,
                       paths(V7_FULL/'cv_mean.csv',source_dir),auc,ap,
                       family='SMILESGNN v7',predictor_type='Neural checkpoint ensemble',
                       n_molecules=CV_N[ds],n_folds=len(cv_members),n_models=3,n_seeds=3,
                       aggregation='Mean over scaffold folds; probability mean within fold',
                       metric_origin='Probabilities stored in checkpoints',checkpoint_status='Local member weights')
            values = np.stack(per_fold)
            per_task = np.concatenate([values[:,:,:2].mean(0),values[:,:,2:].sum(0)],axis=1)
            for task,(a,b,n,p) in zip(task_names(ds),per_task,strict=True):
                t.tasks.append(dict(dataset=LABEL[ds],cohort=cv_cohort(ds),split='CV holdout',model=name,
                                    task=task,auroc=a,ap=b,n_labelled=int(n),n_positive=int(p),
                                    source=paths(V7_FULL/'cv_mean.csv',source_dir),
                                    metric_origin='Saved checkpoint probabilities; mean across folds'))


def cv_table(t, file, aliases, new=False, exclude=(), predicate=None):
    for row in pd.read_csv(file).itertuples(index=False):
        ds, name = row.dataset, row.model
        if name in exclude or (predicate is not None and not predicate(row)):
            continue
        model = aliases.get(name, 'v7 '+name)
        matched = re.search(r'\((\d)\)$',name)
        if matched:
            nmodels = int(matched[1])
        elif name in ('P1a+P1b','P1b+P1d','P1b + P1d') or name.startswith('P1b + P1d'):
            nmodels = 6
        else:
            nmodels = 1 if name=='RF' else 4 if name.startswith('RF+') else 3
        blend = name.startswith('RF+') or nmodels==6
        if name=='RF':
            family,method,status='Scaffold RF baseline','Classical baseline','Prediction archive'
        else:
            family,method,status='SMILESGNN v7 follow-up','Ensemble' if blend else 'Neural model','Metric tables'
        if new and name!='RF':
            status='Saved fold predictions'
        split = 'CV holdout'
        protocol = 'Second scaffold partition within training pool' if new else 'Scaffold CV within training pool'
        t.recorded('master',ds,cv_cohort(ds,new),protocol,split,model,rel(file),row.auroc,
                   getattr(row,'macro_ap',None),family=family,predictor_type=method,
                   n_molecules=CV_N[ds],n_folds=getattr(row,'folds',CV_K[ds]),n_models=nmodels,
                   aggregation='Mean over scaffold folds; probability mean within fold',
                   metric_origin='Recorded CV summary',checkpoint_status=status)


def v7_followup(t):
    base = ['P1a','P1b','P1c','P1d','P1s','RF','v6-Aug','v6-NoCtx','v6-PairG']
    cv_table(t,V7_RESCUE/'cv_mean.csv',{'P1b+P1d':'v7 P1b + P1d (8 epoch)'},exclude=base)
    cv_table(t,CONTEXT/'cv_mean.csv',{'P1d tuned':'v7 P1d (tuned per dataset)'},
             exclude=['P1b','P1b replay 8','P1b tuned','P1d','RF','v6 Aug'])
    cv_table(t,FOLLOW/'task_readout_cv_mean.csv',{},exclude=['P1b + CNN residual','P1b balanced','RF'])
    cv_table(t,FOLLOW/'shared_query_cv_mean.csv',{},predicate=lambda r:r.model=='Shared pooling query')
    cv_table(t,FOLLOW/'neural_ensemble_cv_mean.csv',{'P1b + P1d (6)':'v7 P1b + P1d (tuned, 6 models)'},
             predicate=lambda r:r.model=='P1b + P1d (6)' and r.similarity=='all')
    cv_table(t,REPART/'cv_mean.csv',{'P1b':'v7 P1b (tuned per dataset)','P1d':'v7 P1d (tuned per dataset)',
                                    'RF':'RF refit on second partition','P1b + P1d':'v7 P1b + P1d (tuned, 6 models)'},
             new=True)
    cv_table(t,REPART/'exploratory_shared_query/cv_mean.csv',{},new=True,
             predicate=lambda r:r.model=='Shared pooling query')
    for file, new in [(FOLLOW/'neural_ensemble_cv_mean.csv',False),
                      (REPART/'herg_equal_budget_fold_scores.csv',True)]:
        df=pd.read_csv(file)
        if new:
            df=df.groupby('model',as_index=False).agg(auroc=('auroc','mean')).assign(dataset='herg',similarity='all',
                                                                                   folds=5,macro_ap=np.nan)
        for row in df.itertuples(index=False):
            if row.similarity!='all' or not re.match(r'[12] P1b \+ [12] P1d',row.model):
                continue
            t.recorded('archive',row.dataset,cv_cohort(row.dataset,new),'Equal model budget analysis','CV holdout',
                       row.model,rel(file),row.auroc,safe_number(row.macro_ap),
                       n_models=3,n_folds=row.folds, family='SMILESGNN v7 follow-up',
                       aggregation='Mean score across seed swaps and folds',metric_origin='Recorded CV summary',
                       notes='Average over distinct three-model variants; not a single fixed predictor.')


def additional_task_evidence(t, train):
    candidates = {(r['cohort'],r['model']):r for r in t.master}
    seen = {(r['cohort'],r['model'],r['task']) for r in t.tasks}
    inputs = [
        (V7_RESCUE/'tox21_tasks.csv', False, {'RF': RF6, 'P1b+P1d':'v7 P1b+P1d (8 epoch)'}),
        (FOLLOW/'diagnose_context_task.csv', False,
         {'RF':RF6, 'P1b+P1d':'v7 P1b + P1d (tuned, 6 models)',
          'P1b+CNN residual':'v7 P1b + CNN residual'}),
        (REPART/'tox21_task_scores.csv', True, {'P1b':'v7 P1b (tuned per dataset)',
                                               'RF':'RF refit on second partition'}),
    ]
    for source,new,aliases in inputs:
        data=pd.read_csv(source)
        if 'dataset' not in data:
            data['dataset']='tox21'
        measures=['auroc']+(['ap'] if 'ap' in data else [])
        for (ds,name,task),group in data.groupby(['dataset','model','task']):
            cohort=cv_cohort(ds,new)
            if 'diagnose_context' in source.name and name in ('P1b','P1d'):
                name={'P1b': 'P1b-16epochs' if ds=='herg' else 'P1b-balanced',
                      'P1d': 'P1d (tuned per dataset)'}[name]
            display=aliases.get(name, f'v7 {name}')
            key=(cohort,display,task)
            if key in seen or (cohort,display) not in candidates or len(group)!=CV_K[ds]:
                continue
            seen.add(key)
            row=candidates[cohort,display]
            t.tasks.append(dict(dataset=LABEL[ds],cohort=cohort,protocol=row['protocol'],
                                split=row['split'],model=display,task=task,source=rel(source),
                                metric_origin='Recorded task metrics; mean over folds',
                                **{m:group[m].mean() for m in measures}))
    ds='tox21'
    split=pd.read_csv(REPART/'folds.csv')
    fold_ids=split[split.dataset==ds].sort_values('row').fold.to_numpy()
    weights_dir=REPART/'exploratory_shared_query/predictions'
    prior=[]
    for fold in range(CV_K[ds]):
        rows=np.flatnonzero(fold_ids==fold)
        members=[]
        for seed in (0,1,2):
            with np.load(weights_dir/f'tox21_Shared_pooling_query_f{fold}_s{seed}.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['row'],rows)
                members.append(z['p'])
        prior.append(discrimination(train[ds][rows],average_prob(members)))
    values=np.stack(prior)
    for task,(a,b,n,p) in zip(TASKS,np.concatenate([values[:,:,:2].mean(0),values[:,:,2:].sum(0)],axis=1),strict=True):
        t.tasks.append(dict(dataset='Tox21',cohort=cv_cohort(ds,True),
                            protocol='Second scaffold partition within training pool',split='CV holdout',
                            model='v7 Shared pooling query',task=task,auroc=a,ap=b,n_labelled=int(n),
                            n_positive=int(p),source=rel(weights_dir),metric_origin='Saved fold predictions'))


def archived_blends(t):
    path=V3/'results/logs/blends.log'
    for section in re.split(r'(?=^(?:herg|tox21|clintox): blend of )',path.read_text(),flags=re.M):
        header=re.match(r'^(herg|tox21|clintox): blend of (.+?) \(([^,]+),',section)
        if not header:
            continue
        ds,model,stage=header.groups()
        for kind,auc,sd in re.findall(r'^\s*(mean|fitted)\s+(\d+\.\d+) ± (\d+\.\d+)',section,re.M):
            cohort='clintox_cts5_pooled_test' if ds=='clintox' else fixed_cohort(ds,'test')
            protocol='CTS5 parent-filtered scaffold folds' if ds=='clintox' else protocol_name(ds,'test')
            t.recorded('archive',ds,cohort,protocol,'test',f'v3 {stage} {model} ({kind})',rel(path),float(auc),
                       seed_sd_auroc=float(sd),family='v3 blend diagnostics',aggregation='Mean AUROC over seeds',
                       metric_origin='Recorded blend summary',
                       notes='Mean of seed scores, not AUROC of an averaged probability predictor.')


def paired_evidence():
    prior = [
        (V6/'tables/paired.csv','Frozen validation'),
        (V7_RESCUE/'paired_scaffold.csv','Original train scaffold CV'),
        (CONTEXT/'paired_scaffold.csv','Original train scaffold CV'),
        (FOLLOW/'neural_ensemble_paired_scaffold.csv','Original train scaffold CV'),
        (FOLLOW/'task_readout_paired_scaffold.csv','Original train scaffold CV'),
        (FOLLOW/'shared_query_paired_scaffold.csv','Original train scaffold CV'),
        (REPART/'paired_scaffold.csv','Second train scaffold partition'),
        (REPART/'herg_equal_budget_paired.csv','Second train scaffold partition'),
        (REPART/'herg_similarity_paired.csv','Second train scaffold partition'),
        (REPART/'exploratory_shared_query/paired_scaffold.csv','Second train scaffold partition'),
        (REPART/'tox21_positive_weight_bootstrap.csv','Second train scaffold partition'),
    ]
    frames=[]
    for path,scope in prior:
        data=pd.read_csv(path).rename(columns={'diff':'delta','complete':'valid_draws','draws':'valid_draws',
                                               'valid_bootstrap':'valid_draws'})
        data['scope']=scope
        data['source']=rel(path)
        if 'dataset' not in data:
            data['dataset']='tox21' if 'tox21' in path.name else 'herg'
        frames.append(data)
    return pd.concat(frames,ignore_index=True)


def inventory(t):
    import os

    manifest = pd.read_csv(INV/'INVENTORY.tsv',sep='\t')
    fetched = defaultdict(list)
    for row in manifest.itertuples(index=False,name=None):
        old,size,checksum,notes,in_zip = row
        suffix=Path(old).suffix.lower()
        if suffix in {'.pt','.pth','.safetensors','.ckpt','.onnx','.joblib'} or (
                suffix=='.pkl' and 'tokenizer' not in old.lower()):
            fetched[checksum].append((old,int(size),notes,in_zip))
    known_run = {r['checkpoint']:r for r in t.runs if 'checkpoint' in r}
    results=[]
    seen_hash=set()
    for directory, dirs, files in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in {'.venv','.git','.pytest_cache','__pycache__','node_modules',OUT.name}]
        for fname in sorted(files):
            suffix=Path(fname).suffix.lower()
            if suffix not in {'.pt','.pth','.safetensors','.ckpt','.onnx','.joblib','.pkl'} or 'tokenizer' in fname.lower():
                continue
            path=Path(directory)/fname
            local=rel(path)
            fields=dict(checkpoint=local, availability='Local weights',bytes=path.stat().st_size)
            if local.startswith('smilesgnn-v7/runs/smoke/'):
                fields.update(model='v7 smoke run', discrimination_status='Smoke only; no benchmark score')
            elif local in known_run:
                r=known_run[local]
                fields.update({k:r.get(k) for k in ('model','dataset','cohort','split','fold','seed','auroc','ap')})
                fields['discrimination_status']='Stored downstream evaluation'
            elif local.startswith('smilesgnn-v7/runs/full/joint_s0/') or local.startswith(rel(V3)+'/'):
                fields.update(model=path.stem, discrimination_status='Pretraining/backbone; no standalone AUROC/AP')
            elif path.parent.name in LOCAL_DUAL:
                model=LOCAL_DUAL[path.parent.name]
                fields.update(model=model, discrimination_status='Ranked by endpoint and split',
                              evidence='Master ranking and recorded release rows')
            elif path.parent.name=='served_v1_2026-03-31':
                fields.update(model='ClinTox SMILESGNN served v1',discrimination_status='Raw-format diagnostic',
                              dataset='ClinTox',auroc=0.9993,ap=0.9909,
                              evidence='Paper raw split only; excluded from CTS5 ranking')
            elif path.parent.name=='older_xsmiles_2026-03-27':
                fields.update(model='ClinTox older XSMILES checkpoint',discrimination_status='No matched metric artifact')
            else:
                fields.update(model=path.stem,discrimination_status='No matched metric artifact')
            if local.startswith(rel(EXPL)+"/.data/models/") or local.startswith(rel(INV)+"/clintox/"):
                with path.open('rb') as h:
                    checksum=hashlib.file_digest(h,'sha256').hexdigest()
                fields['sha256']=checksum
                if checksum in fetched:
                    fields['inventory_aliases']=' | '.join(x[0] for x in fetched[checksum])
                    seen_hash.add(checksum)
                else:
                    t.checks.append(dict(check='Local registry checkpoint missing hash match',source=local,
                                         detail=checksum))
            results.append(fields)
    for digest,entries in fetched.items():
        if digest in seen_hash:
            continue
        old,size,_,_=entries[0]
        model=ARCHIVED_DUAL.get(Path(old).parent.name,Path(old).parent.name)
        scores='Recorded metric or saved replay' if any(r['model']==model for r in t.master+t.archive) else 'No matched standalone metric'
        results.append(dict(checkpoint=old,model=model,availability='Registry / weights absent from workspace',
                            bytes=size,sha256=digest,discrimination_status=scores,
                            inventory_aliases=' | '.join(x[0] for x in entries)))
    return pd.DataFrame(results).sort_values(['availability','checkpoint'])


def with_ranks(df, groups):
    df=df.copy()
    for metric in ('auroc','ap'):
        df[f'{metric}_rank'] = df.groupby(groups,dropna=False)[metric].transform(
            lambda q:q.round(10).rank(method='min',ascending=False)).astype('Int64')
        df[f'{metric}_ranked_n'] = df.groupby(groups,dropna=False)[metric].transform('count')
    return df


def write_tables(t):
    ck=inventory(t)
    master=with_ranks(pd.DataFrame(t.master),['cohort'])
    assert not master.duplicated(['cohort','model']).any(), master[master.duplicated(['cohort','model'],False)]
    local=master.checkpoint_status.isin(['Local weights','Local member weights'])
    master['local_auroc_rank']=pd.Series(pd.NA,index=master.index,dtype='Int64')
    master.loc[local,'local_auroc_rank']=master[local].groupby('cohort')['auroc'].transform(
        lambda s:s.round(10).rank(method='min',ascending=False)).astype('Int64')
    rank_cols=['dataset','cohort','protocol','split','auroc_rank','ap_rank','model','family',
               'auroc','ap','auroc_ci_low','auroc_ci_high','n_molecules','n_labelled','n_positive','valid_tasks',
               'n_folds','n_models','n_seeds','mean_seed_auroc','mean_seed_ap','seed_sd_auroc',
               'aggregation','predictor_type','checkpoint_status','local_auroc_rank',
               'auroc_ranked_n','ap_ranked_n','metric_origin','source']
    master=master.reindex(columns=rank_cols+[c for c in master if c not in rank_cols])
    master=master.sort_values(['dataset','cohort','auroc_rank','ap_rank','model'])
    runs=with_ranks(pd.DataFrame(t.runs),['cohort','fold']).sort_values(['dataset','cohort','fold','auroc_rank','model','seed'])
    task=pd.DataFrame(t.tasks).sort_values(['dataset','cohort','task','auroc'],ascending=[True,True,True,False])
    task_key = ['cohort','model']
    ranked_models = pd.MultiIndex.from_frame(master[task_key])
    eligible = pd.MultiIndex.from_frame(task[task_key]).isin(ranked_models)
    eligible &= ~task.duplicated(['cohort','model','task'])
    task['task_auroc_rank'] = pd.Series(pd.NA,index=task.index,dtype='Int64')
    task['task_ap_rank'] = pd.Series(pd.NA,index=task.index,dtype='Int64')
    for metric in ('auroc','ap'):
        task.loc[eligible,'task_'+metric+'_rank'] = task[eligible].groupby(['cohort','task'])[metric].transform(
            lambda scores:scores.round(10).rank(method='min',ascending=False)).astype('Int64')
    archive=pd.DataFrame(t.archive).sort_values(['dataset','cohort','auroc'],ascending=[True,True,False])
    leaders=[]
    for cohort,data in master.groupby('cohort'):
        for metric in ('auroc','ap'):
            valid=data[data[metric].notna()]
            if valid.empty:
                continue
            best=valid[valid[f'{metric}_rank']==1]
            for row in best.itertuples(index=False):
                leaders.append(dict(dataset=row.dataset,cohort=cohort,protocol=row.protocol,split=row.split,
                                    metric=metric.upper(),score=getattr(row,metric),model=row.model,
                                    n_models_ranked=len(valid),n_molecules=row.n_molecules,
                                    checkpoint_status=row.checkpoint_status,source=row.source))
    files = {'master_discrimination.csv':master, 'leaderboard.csv': pd.DataFrame(leaders),
             'checkpoint_runs.csv':runs, 'checkpoint_inventory.csv':ck, 'per_task_discrimination.csv':task,
             'archive_diagnostics.csv':archive, 'recorded_dualhead_ranking.csv':pd.DataFrame(t.releases),
             'paired_comparisons.csv':paired_evidence()}
    if t.checks:
        files['validation_checks.csv']=pd.DataFrame(t.checks)
    for name,data in files.items():
        path=OUT/name
        pending=path.with_suffix('.pending')
        data.to_csv(pending,index=False,float_format='%.12g')
        pending.replace(path)
        print(name,len(data),flush=True)
    summary=dict(master=len(master),cohorts=master.cohort.nunique(),checkpoints_local=int(ck.availability.eq('Local weights').sum()),
                 checkpoints_registry_only=int(ck.availability.ne('Local weights').sum()),runs=len(runs),tasks=len(task),
                 ap_ranks=int(master.ap.notna().sum()),checks=len(t.checks))
    (OUT/'build_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)


def main():
    t=Tables()
    for fn in (read_trials,prior_baselines,v5_baselines,checkpoint_eval,checkpoint_archive,diagnostic_scores):
        fn(t)
        print(fn.__name__,len(t.master),len(t.archive),flush=True)
    train={ds:cached_labels(ds,'train') for ds in CV_K}
    val={ds:cached_labels(ds,'val') for ds in CV_K}
    for ds in CV_K:
        np.testing.assert_array_equal(val[ds],t.anchors[fixed_cohort(ds,'validation')])
    v6_scores(t,train,val)
    print('v6 completed',len(t.master),flush=True)
    v7_checkpoints(t,train,val)
    v7_followup(t)
    additional_task_evidence(t,train)
    archived_blends(t)
    print('v7 completed',len(t.master),flush=True)
    write_tables(t)


if __name__=='__main__':
    main()
