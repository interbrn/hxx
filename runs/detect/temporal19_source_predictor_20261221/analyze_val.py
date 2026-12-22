"""Paired source-route analysis at fixed confidence and equal false-candidate budgets."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch


BATCH = Path(__file__).resolve().parent
CAL = BATCH/'calibration'
OUT = BATCH/'analysis_val'
OUT.mkdir(exist_ok=False)
ROUTES = ('C_original','SS','XS','SX','XX')
KEYS = ['frame','target','class']
CLASSES = ('fire','person')
PAIRS = [('C_original','SS'),('C_original','XS'),('C_original','SX'),('C_original','XX'),
         ('SS','XS'),('SS','SX'),('SS','XX'),('XS','XX'),('SX','XX')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_sha(state):
    digest=hashlib.sha256()
    for name,value in sorted(state.items()):
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save(name, data):
    pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')


def med(s):
    return float(s.median()) if len(s) else np.nan


def reason(pair, route):
    return np.select([pair[route+'_hit'],pair[route+'_max_raw_iou']<.5,pair[route+'_qualified_score']<.25],
                     ['hit','localization','low_score'],default='postprocess')


def xyxy(row):
    x,y,w,h=row['bbox'];return np.array([x,y,x+w,y+h],dtype=np.float64)


completed=json.loads((CAL/'completed.json').read_text())
manifest=json.loads((CAL/'manifest.json').read_text())
layout=json.loads((CAL/'layout_preflight.json').read_text())
training=pd.read_csv(CAL/'results.csv')
assert completed['epochs']==100 and completed['base_state_verified'] and len(training)==100
assert (training[[r+'_batches' for r in ROUTES[1:]]]==102).all().all()
assert int(training.loc[training.mean_VAL_AP.idxmax(),'epoch'])==completed['best_shared_epoch']==51
assert len(list((CAL/'weights').glob('epoch*.pt')))==100
assert sha(manifest['base_checkpoint'])==manifest['base_sha256']
checkpoints={}
for name in ('epoch0.pt','best.pt','last.pt'):
    ckpt=torch.load(CAL/'weights'/name,map_location='cpu',weights_only=False)
    assert state_sha(ckpt['base_state'])==manifest['base_state_sha256']
    assert ckpt['base_sha256']==manifest['base_sha256']
    checkpoints[name]=dict(epoch=int(ckpt['epoch'])+1,base_state_sha=state_sha(ckpt['base_state']),
                           adapter_state_sha=state_sha(ckpt['ema_adapters']))
assert checkpoints['best.pt']['epoch']==51
assert checkpoints['epoch0.pt']['adapter_state_sha']!=checkpoints['best.pt']['adapter_state_sha']
for route in ROUTES:
    expected={'p2':'p2','p3':'p2' if route in ('XS','XX') else 'p3',
              'p4':'p3' if route in ('SX','XX') else 'p4','p5':'p5'}
    assert {p:v['ir_source'] for p,v in layout['routes'][route].items()}==expected
    assert all(v['aligned_shape']==v['rgb_shape'] for v in layout['routes'][route].values())

split='val'; folder=CAL/split
counts=json.loads((folder/'counts.json').read_text())
assert counts=={'images':2799,'targets':4211,'split_sha256':manifest['data_sha256']['val'],'batch':1}
raw={r:pd.read_csv(folder/(r+'_detections.csv')) for r in ROUTES}
pair=raw['SS'][KEYS+['video','area','size']].copy()
assert len(pair)==4211 and not pair.duplicated(KEYS).any()
for route,d in raw.items():
    assert d[KEYS+['video','size']].equals(pair[KEYS+['video','size']])
    assert np.allclose(d.area,pair.area,atol=1e-4)
    for col in ('hit','max_raw_iou','qualified_score','best_raw_stage'):
        pair[route+'_'+col]=d[col]
    pair[route+'_reason']=reason(pair,route)
    assert (pair.loc[pair[route+'_hit'],route+'_max_raw_iou']>=.5-1e-5).all()
save('paired_targets',pair)

fp={r:pd.read_csv(folder/(r+'_fp.csv')).groupby('class').fp.sum().to_dict() for r in ROUTES}
ap=pd.read_csv(folder/'coco_size.csv')
detection=[]
for r in ROUTES:
    for label in (*CLASSES,'all'):
        a=pair if label=='all' else pair[pair['class']==label]
        b=a[r+'_reason'].value_counts()
        detection.append(dict(route=r,category=label,n=len(a),hit=int(b.get('hit',0)),
                              low_score=int(b.get('low_score',0)),localization=int(b.get('localization',0)),
                              postprocess=int(b.get('postprocess',0)),
                              false_candidates=sum(fp[r].values()) if label=='all' else int(fp[r][label]),
                              AP=float(ap[(ap.route==r)&(ap.area=='all')&((ap['class']==label) if label!='all' else True)].AP.mean()*100)))
save('val_detection',detection)

transitions=[]
for before,after in PAIRS:
    for category in (*CLASSES,'all'):
        subset=pair if category=='all' else pair[pair['class']==category]
        for size in ('all','tiny','small','medium','large'):
            s=subset if size=='all' else subset[subset['size']==size]
            for video,a in [('all',s),*s.groupby('video')]:
                if a.empty: continue
                h0,h1=a[before+'_hit'],a[after+'_hit']
                score0,score1=a[before+'_qualified_score'],a[after+'_qualified_score']
                q0,q1=a[before+'_max_raw_iou']>=.5,a[after+'_max_raw_iou']>=.5
                low=~h0&q0&(score0<.25)
                low_both=low&q1
                gained,lost=~h0&h1,h0&~h1
                reason1=a[after+'_reason']
                both_qual=q0&q1
                transitions.append(dict(before=before,after=after,category=category,size=size,video=video,n=len(a),
                    before_hit=int(h0.sum()),after_hit=int(h1.sum()),gained=int(gained.sum()),lost=int(lost.sum()),net=int((h1.astype(int)-h0.astype(int)).sum()),
                    original_low=int(low.sum()),low_both_qualified=int(low_both.sum()),
                    low_score_raised=int((low_both&(score1-score0>1e-6)).sum()),
                    low_score_raised_005=int((low_both&(score1-score0>=.05)).sum()),
                    low_score_raised_010=int((low_both&(score1-score0>=.10)).sum()),
                    low_crossed_025=int((low_both&(score1>=.25)).sum()),low_actually_recovered=int((low&h1).sum()),
                    low_lost_qualified=int((low&~q1).sum()),low_paired_delta=med((score1-score0)[low_both]),
                    lost_low_score=int((lost&(reason1=='low_score')).sum()),lost_localization=int((lost&(reason1=='localization')).sum()),
                    lost_postprocess=int((lost&(reason1=='postprocess')).sum()),
                    lost_both_qualified=int((lost&both_qual).sum()),lost_score_before=med(score0[lost&both_qual]),lost_score_after=med(score1[lost&both_qual]),
                    regained_both_qualified=int((gained&both_qual).sum()),gain_score_before=med(score0[gained&both_qual]),gain_score_after=med(score1[gained&both_qual]),
                    before_hit_score_dropped=int((h0&both_qual&(score1<score0-1e-6)).sum()),
                    before_hit_iou_dropped=int((h0&(a[after+'_max_raw_iou']<a[before+'_max_raw_iou']-1e-6)).sum())))
save('val_transitions',transitions)


# Greedy same-class matching at every score, so each prefix yields the same
# matches as an independent fixed confidence run. Never tune against TEST.
gt=json.loads((folder/'ground_truth.json').read_text())
image_path={i['id']:i['file_name'] for i in gt['images']}
truth=defaultdict(list)
for t in gt['annotations']: truth[t['image_id']].append(t)
truth_rows=[]
for image_id,targets in truth.items():
    for k,t in enumerate(targets):
        truth_rows.append({'frame':image_path[image_id],'target':k,'class':CLASSES[t['category_id']-1],'area_gt':t['area']})
gt_check=pair.merge(pd.DataFrame(truth_rows),on=KEYS,validate='one_to_one')
assert len(gt_check)==len(pair) and np.allclose(gt_check.area,gt_check.area_gt,atol=1e-4)
events={}
fixed_audit=[]
for route in ROUTES:
    pmap=defaultdict(list)
    for pred in json.loads((folder/(route+'_predictions.json')).read_text()): pmap[pred['image_id']].append(pred)
    ev=[]
    for image_id,pred in pmap.items():
        targets=truth[image_id]; boxes=np.array([xyxy(t) for t in targets]).reshape(-1,4)
        classes=np.array([t['category_id'] for t in targets]); used=np.zeros(len(targets),dtype=bool)
        order=np.argsort(-np.array([p['score'] for p in pred]))
        for i in order:
            p=pred[i];c=p['category_id'];ids=np.flatnonzero((classes==c)&~used)
            pred_box=xyxy(p); b=boxes[ids]
            wh=np.maximum(np.minimum(pred_box[2:],b[:,2:])-np.maximum(pred_box[:2],b[:,:2]),0)
            inter=wh.prod(1)
            ious=inter/(np.prod(pred_box[2:]-pred_box[:2])+np.prod(b[:,2:]-b[:,:2],axis=1)-inter+1e-7)
            hit=bool(len(ious) and ious.max()>=.5)
            k=int(ids[ious.argmax()]) if hit else -1
            if hit: used[k]=True
            ev.append(dict(frame=image_path[image_id],target=k,category=CLASSES[c-1],score=p['score'],hit=hit,
                           area=targets[k]['area'] if hit else -1))
    e=pd.DataFrame(ev);events[route]=e
    for category in CLASSES:
        a=e[(e.category==category)&(e.score>=.25)]
        fixed_hitset=set(zip(a.loc[a.hit,'frame'],a.loc[a.hit,'target']))
        f=pair[(pair['class']==category)&pair[route+'_hit']]
        saved_hitset=set(zip(f.frame,f.target))
        assert fixed_hitset==saved_hitset,(route,category,len(fixed_hitset),len(saved_hitset),len(fixed_hitset^saved_hitset))
        assert int((~a.hit).sum())==fp[route][category]
        fixed_audit.append(dict(route=route,category=category,hit_count=len(fixed_hitset),FP=int((~a.hit).sum()),matched_target_ids_verified=True))
save('fixed_threshold_audit',fixed_audit)


def budget_point(route,category,limit):
    a=events[route][events[route].category==category].copy()
    z=a.assign(fp=~a.hit).sort_values('score',ascending=False)
    steps=z.groupby('score',sort=False).agg(fp=('fp','sum'),hits=('hit','sum')).cumsum()
    ok=steps[steps.fp<=limit]
    if ok.empty:
        return {'threshold':float('inf'),'fp':0,'hits':set(),'tiny':0,'small':0,'medium':0,'large':0}
    threshold=float(ok.index[-1]); b=a[a.score>=threshold]; h=b[b.hit]
    return {'threshold':threshold,'fp':int((~b.hit).sum()),'hits':set(zip(h.frame,h.target)),
            'tiny':int((h.area<256).sum()),'small':int(((h.area>=256)&(h.area<1024)).sum()),
            'medium':int(((h.area>=1024)&(h.area<9216)).sum()),'large':int((h.area>=9216).sum())}


equal_fp=[]
for reference in ('C_original','SS'):
    for category in CLASSES:
        limit=fp[reference][category]
        base=budget_point(reference,category,limit)
        for r in ROUTES:
            a=budget_point(r,category,limit)
            equal_fp.append(dict(reference=reference,route=r,category=category,budget=limit,actual_fp=a['fp'],threshold=a['threshold'],
                hits=len(a['hits']),gained=len(a['hits']-base['hits']),lost=len(base['hits']-a['hits']),net=len(a['hits'])-len(base['hits']),
                tiny=a['tiny'],small=a['small'],medium=a['medium'],large=a['large']))
save('val_equal_fp',equal_fp)


patterns=[]; overlaps=[]
for label in (*CLASSES,'all'):
    a=pair if label=='all' else pair[pair['class']==label]
    ss,xs,sx,xx=(a[r+'_hit'] for r in ROUTES[1:])
    codes=ss.astype(int).astype(str)+xs.astype(int).astype(str)+sx.astype(int).astype(str)+xx.astype(int).astype(str)
    for code,n in codes.value_counts().sort_index().items():patterns.append(dict(category=label,pattern_SS_XS_SX_XX=code,n=int(n)))
    g3=~ss&xs;g4=~ss&sx;gj=~ss&xx
    l3=ss&~xs;l4=ss&~sx;lj=ss&~xx
    overlaps.append(dict(category=label,base_hits=int(ss.sum()),P3_gain=int(g3.sum()),P4_gain=int(g4.sum()),gain_overlap=int((g3&g4).sum()),
        gain_union=int((g3|g4).sum()),joint_gain=int(gj.sum()),joint_gain_retained=int((gj&(g3|g4)).sum()),joint_gain_unique=int((gj&~(g3|g4)).sum()),
        singles_gain_not_retained=int(((g3|g4)&~gj).sum()),P3_loss=int(l3.sum()),P4_loss=int(l4.sum()),loss_overlap=int((l3&l4).sum()),
        loss_union=int((l3|l4).sum()),joint_loss=int(lj.sum()),joint_loss_retained=int((lj&(l3|l4)).sum()),joint_loss_unique=int((lj&~(l3|l4)).sum()),
        singles_loss_restored=int(((l3|l4)&~lj).sum())))
save('val_four_route_patterns',patterns);save('val_combination_overlap',overlaps)

interactions=[]
detdf=pd.DataFrame(detection)
for category in (*CLASSES,'all'):
    d=detdf[detdf.category==category].set_index('route')
    for metric in ('AP','hit','false_candidates'):
        x={r:float(d.loc[r,metric]) for r in ROUTES[1:]}
        interactions.append(dict(category=category,metric=metric,SS=x['SS'],XS=x['XS'],SX=x['SX'],XX=x['XX'],
            P3_when_P4_same=x['XS']-x['SS'],P3_when_P4_cross=x['XX']-x['SX'],P4_when_P3_same=x['SX']-x['SS'],
            P4_when_P3_cross=x['XX']-x['XS'],joint_net=x['XX']-x['SS'],additive_expected=x['XS']+x['SX']-x['SS'],
            interaction=x['XX']-x['XS']-x['SX']+x['SS']))
for category in CLASSES:
    for size in ('tiny','small','medium'):
        q=ap[(ap['class']==category)&(ap.area==size)].set_index('route').AP*100
        x={r:float(q.loc[r]) for r in ROUTES[1:]}
        interactions.append(dict(category=category,metric=size+'_AP',**x,P3_when_P4_same=x['XS']-x['SS'],P3_when_P4_cross=x['XX']-x['SX'],
            P4_when_P3_same=x['SX']-x['SS'],P4_when_P3_cross=x['XX']-x['XS'],joint_net=x['XX']-x['SS'],
            additive_expected=x['XS']+x['SX']-x['SS'],interaction=x['XX']-x['XS']-x['SX']+x['SS']))
save('val_interactions',interactions)


# Retrospective comparison only: the independently trained TEST outcomes were
# already known before this experiment. Keep the same model meanings and AP evaluator.
actual_path=BATCH.parent/'temporal19_p34_p4_diagnostics_20261220/summary/official_comparison.csv'
actual=pd.read_csv(actual_path).set_index('mode')
comparison=pd.read_csv(CAL/'comparison.csv').set_index('route')
mapping={'SS':'C','XS':'three','SX':'four','XX':'three_four'}
result=[]
for r,m in mapping.items():
    result.append(dict(route=r,actual_model=m,frozen_VAL_AP=comparison.loc[r,'val_AP'],frozen_TEST_AP=comparison.loc[r,'test_AP'],
        retrained_TEST_AP=actual.loc[m,'overall_AP'],frozen_VAL_delta_SS=comparison.loc[r,'val_AP']-comparison.loc['SS','val_AP'],
        retrained_delta_C=actual.loc[m,'overall_AP']-actual.loc['C','overall_AP']))
save('retrospective_prediction_check',result)
(OUT/'verification.json').write_text(json.dumps({'checkpoints':checkpoints,'VAL':counts,'layouts':manifest['routes'],
    'frozen_reference_replay_error':layout['original_replay_error'],'identity_same_replay_error':layout['identity_same_replay_error'],
    'paired_regions_verified':True,'fixed_threshold_reconstruction_verified':True,'routes_per_epoch':102,
    'split_used_for_target_analysis':'val','threshold':.25,'iou':.5,'score_improvement_tolerance':1e-6},indent=2))

print('VAL DETECTION');print(detdf.to_string(index=False))
print('VAL TRANSITIONS');print(pd.DataFrame(transitions).query("before in ['C_original','SS'] and size=='all' and video=='all'")[[
    'before','after','category','original_low','low_both_qualified','low_score_raised','low_score_raised_005','low_crossed_025','low_actually_recovered',
    'gained','lost','net','lost_low_score','lost_localization','lost_postprocess']].to_string(index=False))
print('VAL EQUAL FP');print(pd.DataFrame(equal_fp).query("reference=='SS'").to_string(index=False))
print('VAL COMBINATION');print(pd.DataFrame(overlaps).to_string(index=False));print(pd.DataFrame(interactions).query("metric in ['AP','hit','false_candidates']").to_string(index=False))
print('RETROSPECTIVE');print(pd.DataFrame(result).to_string(index=False))
