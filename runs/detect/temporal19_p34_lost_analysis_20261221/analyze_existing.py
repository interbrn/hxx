"""Trace target losses in the verified temporal19 C/P3/P4/P3+P4 comparison."""
from pathlib import Path
import json

import numpy as np
import pandas as pd


RUN = Path('/home/huangxinxin/undergraduate-github/runs/detect')
SOURCE = RUN / 'temporal19_p34_p4_diagnostics_20261220'
OUT = Path(__file__).resolve().parent / 'existing'
OUT.mkdir(exist_ok=True)
MODES = ('C', 'three', 'four', 'three_four')
DIRS = {'C': RUN/'temporal_cde_diagnostics_20261218/full1',
        'three': RUN/'temporal_cross6_diagnostics_20261219/full1',
        'four': SOURCE/'four', 'three_four': SOURCE/'three_four'}
LAYERS = ('AlignedIR_P3', 'AlignedIR_P4', 'Fused_P2', 'Fused_P3', 'Fused_P4',
          'Neck_P2', 'HeadCls_P2', 'HeadBox_P2')
KEYS = ['frame', 'target', 'class']


def save(name, data):
    pd.DataFrame(data).to_csv(OUT/f'{name}.csv', index=False, encoding='utf-8-sig')


def cause(frame, mode):
    q = frame[mode+'_max_raw_iou'] >= .5
    high = frame[mode+'_qualified_score'] >= .25
    return np.select([frame[mode+'_hit'], ~q, ~high],
                     ['hit', 'localization', 'low_score'], default='postprocess')


def median(a):
    return float(a.median()) if len(a) else np.nan


pair = pd.read_csv(SOURCE/'summary/paired_targets.csv')
verification = json.loads((SOURCE/'summary/verification.json').read_text())
assert len(pair) == 2749 and not pair.duplicated(KEYS).any()
assert verification['groups']['three_four'] == {'P2':'P2','P3':'P2','P4':'P3','P5':'P5'}
assert all(verification['regions'][m] == verification['regions']['C'] for m in MODES)
pair['cohort'] = np.select([pair.C_hit & ~pair.three_four_hit, ~pair.C_hit & pair.three_four_hit,
                            pair.C_hit & pair.three_four_hit],
                           ['lost', 'gained', 'both_hit'], default='both_missed')
for m in MODES:
    pair[m+'_reason'] = cause(pair, m)
for m in MODES[1:]:
    pair[m+'_score_delta_C'] = pair[m+'_qualified_score'] - pair.C_qualified_score
    pair[m+'_iou_delta_C'] = pair[m+'_max_raw_iou'] - pair.C_max_raw_iou

assert len(pair[(pair['class']=='person') & (pair.cohort=='lost')]) == 55
assert len(pair[(pair['class']=='person') & (pair.cohort=='gained')]) == 57

det_rows = []
for (category, cohort), rows in pair.groupby(['class', 'cohort']):
    for mode in MODES:
        counts = rows[mode+'_reason'].value_counts()
        qual = rows[mode+'_max_raw_iou'] >= .5
        both = qual & (rows.C_max_raw_iou >= .5)
        det_rows.append(dict(category=category, cohort=cohort, mode=mode, n=len(rows),
                             hits=int(counts.get('hit', 0)), low_score=int(counts.get('low_score', 0)),
                             localization=int(counts.get('localization', 0)), postprocess=int(counts.get('postprocess', 0)),
                             qualified=int(qual.sum()), both_qualified=int(both.sum()),
                             score_median=median(rows.loc[both, mode+'_qualified_score']),
                             score_delta_C=median(rows.loc[both, mode+'_qualified_score']-rows.loc[both, 'C_qualified_score']),
                             max_iou=median(rows[mode+'_max_raw_iou']),
                             max_iou_delta_C=median(rows[mode+'_max_raw_iou']-rows.C_max_raw_iou),
                             best_P2=int((rows[mode+'_best_raw_stage']=='P2').sum())))
save('cohort_detection', det_rows)

lost = pair[pair.cohort=='lost'].copy()
lost['single_detection'] = np.select([lost.three_hit & lost.four_hit, lost.three_hit, lost.four_hit],
                                    ['both', 'only_P3', 'only_P4'], default='neither')
save('lost_patterns', lost.groupby(['class','single_detection','three_four_reason']).size().rename('n').reset_index())
save('size_video', pair.groupby(['class','cohort','size','video']).size().rename('n').reset_index())

# The original diagnostics write ground-truth ROIs and detection rows in the same
# frame/annotation order; validate identity and area before pairing any feature.
feature_tables = {}
area = pair.area.to_numpy()
for mode in MODES:
    det = pd.read_csv(DIRS[mode]/f'{mode}_detections.csv')
    assert det[KEYS].equals(pair[KEYS]) and np.allclose(det.area, area, atol=1e-4)
    spatial = pd.read_csv(DIRS[mode]/f'{mode}_spatial.csv')
    spatial = spatial[spatial.layer.isin(LAYERS)]
    columns = ['frame','class','area','relative_rms','relative_spatial_variation']
    features = pair[KEYS].copy()
    for layer in LAYERS:
        values = spatial[spatial.layer==layer][columns]
        fg = values[values['class']!='unannotated_background'].reset_index(drop=True)
        assert fg[['frame','class']].equals(pair[['frame','class']]), (mode, layer)
        assert np.allclose(fg.area, area, atol=1e-4), (mode, layer)
        bg = values[values['class']=='unannotated_background'].groupby('frame').relative_rms.median()
        features[layer+'_rms'] = fg.relative_rms
        features[layer+'_spatial'] = fg.relative_spatial_variation
        features[layer+'_contrast'] = fg.relative_rms-fg.frame.map(bg)
    feature_tables[mode] = features

feature_rows = []
for (category, cohort), rows in pair.groupby(['class','cohort']):
    for layer in LAYERS:
        for metric in ('rms','spatial','contrast'):
            col = f'{layer}_{metric}'
            for mode in MODES:
                a = feature_tables[mode].loc[rows.index, col]
                c = feature_tables['C'].loc[rows.index, col]
                d = a-c
                feature_rows.append(dict(category=category, cohort=cohort, layer=layer,
                                         metric=metric, mode=mode, n=int(a.notna().sum()),
                                         median=median(a), delta_C=median(d), increased_fraction=float((d.dropna()>0).mean())))
save('cohort_features', feature_rows)

association = []
for category in ('fire','person'):
    for size in ('all','tiny','small','medium'):
        select = pair['class']==category
        if size!='all': select &= pair['size']==size
        for layer in LAYERS:
            for metric in ('rms','spatial','contrast'):
                col = f'{layer}_{metric}'
                for mode in MODES[1:]:
                    x = feature_tables[mode][col]-feature_tables['C'][col]
                    y = pair[mode+'_score_delta_C']
                    q = select & x.notna() & (pair.C_max_raw_iou>=.5) & (pair[mode+'_max_raw_iou']>=.5)
                    association.append(dict(category=category,size=size,mode=mode,layer=layer,metric=metric,
                                            n=int(q.sum()),spearman=x[q].corr(y[q],method='spearman')))
save('feature_score_association', association)

for mode, f in feature_tables.items():
    lost = lost.join(f.drop(columns=KEYS).add_prefix(mode+'_'), how='left')
save('lost_details', lost)
save('paired_cohorts', pair)
(OUT/'verification.json').write_text(json.dumps({'groups':verification['groups'],
    'regions':verification['regions']['C'], 'target_pairing':'frame/class/order/area verified against detections',
    'contrast':'target RMS / whole-frame RMS minus median normalized RMS of same-frame unannotated ROIs'},indent=2))
print(pd.DataFrame(det_rows).query("category=='person' and cohort in ['lost','gained']").to_string(index=False))
print(lost.groupby(['class','single_detection','three_four_reason']).size().to_string())
print(pd.DataFrame(feature_rows).query("category=='person' and cohort in ['lost','gained'] and metric=='contrast' and mode in ['C','three_four']").to_string(index=False))
