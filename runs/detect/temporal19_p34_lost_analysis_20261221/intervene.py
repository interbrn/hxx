"""Four fixed-weight P3/P4 spatial interventions on the verified P3+P4 model."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path('/home/huangxinxin/undergraduate-github')
RUN = ROOT/'runs/detect'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RUN/'temporal19_downsampling_control_20261220'))
from tools.ratio2_complement_runtime import configure_cuda_visibility, check_cuda_visibility

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', required=True)
parser.add_argument('--check', action='store_true')
args = parser.parse_args()
uuid = subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=uuid','--format=csv,noheader'], text=True).strip()
configure_cuda_visibility(uuid, True, cpu=False)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from ultralytics import YOLO
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou
import protocol as p

torch.set_num_threads(2)
check_cuda_visibility(uuid, torch.cuda.device_count())
device = torch.device('cuda:0')
OUT = Path(args.output).resolve()
OUT.mkdir(parents=True, exist_ok=False)
p.OUT, p.device, p.args = OUT, device, args
MODEL_RUN = RUN/'temporal19_cross_p34_20261220/three_four'
PRIOR = RUN/'temporal19_p34_p4_diagnostics_20261220'
CONDITIONS = {'baseline': (), 'P3_coarse': ('p3',), 'P4_coarse': ('p4',), 'P34_coarse': ('p3','p4')}
LAYERS = ('UsedIR_P3','UsedIR_P4','Fused_P2','Fused_P3','Fused_P4','Neck_P2','HeadCls_P2','HeadBox_P2')
keys = ['frame','target','class']

data = yaml.safe_load((MODEL_RUN/'args.yaml').read_text())['data']
test = PRIOR/'three_four/test.txt'
test_sha = p.sha(test)
assert test_sha == p.sha(data['test']) == '6a24d42cf28d13adcac70965a978ee7ffb2a3928659beb12da976f463a31cf5e'
pair = pd.read_csv(PRIOR/'summary/paired_targets.csv')
annotations_prior = pair[keys+['C_hit','three_four_hit']].copy()
annotations_prior['cohort'] = np.select([annotations_prior.C_hit & ~annotations_prior.three_four_hit,
    ~annotations_prior.C_hit & annotations_prior.three_four_hit, annotations_prior.C_hit & annotations_prior.three_four_hit],
    ['lost','gained','both_hit'], default='both_missed')
if args.check:
    selected = pair[(pair['class']=='person') & (pair.C_hit != pair.three_four_hit)]
    stems = {Path(s).stem for s in selected.frame.iloc[::15]}
    entries = test.read_text().splitlines()
    test = OUT/'test_check.txt'
    test.write_text('\n'.join(s for s in entries if Path(s).stem in stems)+'\n')
total_frames = len(test.read_text().splitlines())
checkpoint = MODEL_RUN/'weights/best.pt'
manifest = json.loads((PRIOR/'three_four/manifest.json').read_text())
assert manifest['weights']['three_four'] == p.sha(checkpoint)
model = YOLO(str(checkpoint)).model.float().eval().to(device)
model.fuse(verbose=False)
layout = {f'P{i}':getattr(model.fusion_convs[f'p{i}'],'ir_stage',f'p{i}').upper() for i in range(2,6)}
assert layout == {'P2':'P2','P3':'P2','P4':'P3','P5':'P5'}


def parameter_hash():
    digest = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


before_hash = parameter_hash()
capture, handles = {}, []
state = {'mode':'baseline'}
max_errors = defaultdict(float)
propagation = defaultdict(list)


def coarse(x):
    h,w = x.shape[-2:]
    low = F.interpolate(F.adaptive_avg_pool2d(x, ((h+1)//2,(w+1)//2)), size=(h,w), mode='bilinear', align_corners=False)
    mu = x.mean((-2,-1),keepdim=True)
    sd = x.std((-2,-1),unbiased=False,keepdim=True)
    low_sd = low.std((-2,-1),unbiased=False,keepdim=True)
    return (low-low.mean((-2,-1),keepdim=True))*(sd/low_sd.clamp_min(1e-8))+mu


def prehook(stage):
    def hook(_module, inputs):
        rgb, ir = inputs
        capture['RGB_'+stage] = rgb.detach()
        capture['OriginalIR_'+stage] = ir.detach()
        if stage in CONDITIONS[state['mode']]:
            used = coarse(ir)
            assert used.shape==ir.shape and used.dtype==ir.dtype and torch.isfinite(used).all()
            capture['UsedIR_P'+stage[-1]] = used.detach()
            return rgb, used
        capture['UsedIR_P'+stage[-1]] = ir.detach()
        return None
    return hook


for i in range(2,6):
    stage = f'p{i}'
    fusion = model.fusion_convs[stage]
    handles.append(fusion.register_forward_pre_hook(prehook(stage)))
    handles.append(fusion.register_forward_hook(lambda m,x,y,n=f'Fused_P{i}':capture.__setitem__(n,y.detach())))
for name, module in [('Neck_P2',model.model[18]),('HeadCls_P2',model.model[-1].cv3[0][-2]),('HeadBox_P2',model.model[-1].cv2[0][-2])]:
    handles.append(module.register_forward_hook(lambda m,x,y,n=name:capture.__setitem__(n,y.detach())))


def compare_control(baseline, mode):
    changed = CONDITIONS[mode]
    fixed = [f'{prefix}_p{i}' for prefix in ('RGB','OriginalIR') for i in range(2,6)]
    fixed += [f'{prefix}_P{i}' for prefix in ('Fused','UsedIR') for i in range(2,6) if f'p{i}' not in changed]
    for layer in fixed:
        error = float((capture[layer]-baseline[layer]).abs().max())
        max_errors[(mode,layer)] = max(max_errors[(mode,layer)], error)
        assert error < 1e-6, (mode,layer,error)
    for layer in LAYERS:
        a,b = baseline[layer], capture[layer]
        ratio = (a-b).float().square().flatten(1).mean(1).sqrt()/a.float().square().flatten(1).mean(1).sqrt().clamp_min(1e-8)
        propagation[(mode,layer)].extend(ratio.cpu().tolist())


def roi_grid(prepared):
    regions = []
    for frame,_,boxes,_ in prepared:
        bg = p.backgrounds(boxes,frame)
        regions.append(np.array([*boxes,*bg],dtype=np.float32).reshape(-1,4))
    n = max(1,max(map(len,regions)))
    fraction = (torch.arange(5,device=device)+.5)/5
    xy = torch.zeros((len(regions),n,25,2),device=device)
    for j,boxes in enumerate(regions):
        b = torch.as_tensor(boxes,device=device)
        xs = b[:,0,None]+(b[:,2]-b[:,0])[:,None]*fraction
        ys = b[:,1,None]+(b[:,3]-b[:,1])[:,None]*fraction
        xy[j,:len(boxes)] = torch.stack((xs[:,None,:].expand(-1,5,-1),ys[:,:,None].expand(-1,-1,5)),dim=-1).reshape(-1,25,2)
    return xy, regions


def spatial_rows(mode, xy, regions, prepared, rows):
    for layer in LAYERS:
        feat = capture[layer].float()
        level = int(layer[-1])
        step = 2**level
        grid = ((xy-.5)/step+.5)*xy.new_tensor([2/feat.shape[-1],2/feat.shape[-2]])-1
        z = F.grid_sample(feat,grid,padding_mode='border',align_corners=False).reshape(feat.shape[0],feat.shape[1],xy.shape[1],5,5)
        rms = z.square().mean((1,3,4)).sqrt()
        relative = rms/feat.square().mean((1,2,3)).sqrt().clamp_min(1e-8)[:,None]
        variation = z.var((3,4),unbiased=False).mean(1).sqrt()/rms.clamp_min(1e-8)
        relative, variation = relative.cpu().numpy(), variation.cpu().numpy()
        for j,(frame,_,boxes,cls) in enumerate(prepared):
            bg = relative[j,len(boxes):len(regions[j])]
            background = float(np.median(bg)) if len(bg) else np.nan
            for k,c in enumerate(cls):
                rows.append(dict(mode=mode,frame=frame,target=k,category=p.names[int(c)],layer=layer,
                                 relative_rms=float(relative[j,k]),contrast=float(relative[j,k]-background),spatial=float(variation[j,k])))


def detection_rows(mode, output, prepared, offset, rows, fps, preds, fixed_anchors):
    post = validator.postprocess(output[0].clone())
    ends = np.cumsum([x.shape[-2]*x.shape[-1] for x in output[1]])
    anchors = []
    for j,(frame,item,boxes,classes) in enumerate(prepared):
        kept = validator._prepare_pred(post[j],item).cpu().numpy()
        hits, false = p.actual_hit(kept,boxes,classes)
        raw = output[0][j].T
        raw_boxes = ops.scale_boxes(item['imgsz'],ops.xywh2xyxy(raw[:,:4]),item['ori_shape'],ratio_pad=item['ratio_pad'])
        ious = box_iou(torch.as_tensor(boxes,device=device),raw_boxes) if len(boxes) else None
        anchor_indices = []
        for k,(box,c) in enumerate(zip(boxes,classes)):
            w,h = float(box[2]-box[0]),float(box[3]-box[1])
            iou,score = ious[k],raw[:,4+int(c)]
            qual = iou>=.5
            best = int(torch.where(qual,score,-1.).argmax()) if qual.any() else -1
            anchor_indices.append(best)
            anchor = best if fixed_anchors is None else fixed_anchors[j][k]
            stage_scores = [float(score[a:b][qual[a:b]].max()) if qual[a:b].any() else 0. for a,b in zip([0,*ends[:-1]],ends)]
            rows.append({'mode':mode,'frame':frame,'target':k,'class':p.names[int(c)],'video':Path(frame).stem.split('_frame_')[0],
                         'area':w*h,'size':p.area_bin(w*h),'hit':bool(hits[k]),'max_iou':float(iou.max()),'score':max(stage_scores),
                         'best_stage':f'P{2+np.searchsorted(ends,best,side="right")}' if best>=0 else '',
                         'baseline_anchor':anchor,'anchor_score':float(score[anchor]) if anchor>=0 else np.nan,
                         'anchor_iou':float(iou[anchor]) if anchor>=0 else np.nan,
                         **{f'P{i}_score':s for i,s in zip(range(2,6),stage_scores)}})
        anchors.append(anchor_indices)
        for c in (0,1): fps.append(dict(mode=mode,frame=frame,category=p.names[c],fp=false[c]))
        for x1,y1,x2,y2,score,c in kept:
            preds.append({'image_id':offset+j+1,'category_id':int(c)+1,'bbox':[float(x1),float(y1),float(x2-x1),float(y2-y1)],'score':float(score)})
    return anchors


validator,loader = p.validator_for(data,test,8)
validator.init_metrics(model)
det, fp, spatial = [],[],[]
predictions = defaultdict(list)
images, truth = [],[]
seen = 0
p.log('PID',os.getpid(),'physical GPU 3',uuid,'frames',total_frames,'layout',layout,'conditions',CONDITIONS)
with torch.inference_mode():
    for batch in loader:
        batch = validator.preprocess(batch)
        prepared = []
        for j,frame in enumerate(batch['im_file']):
            item = validator._prepare_batch(j,batch)
            assert tuple(item['ori_shape'])==(480,640)
            boxes,classes = item['bbox'].cpu().numpy(),item['cls'].cpu().numpy().astype(int)
            prepared.append((frame,item,boxes,classes))
            image_id = seen+j+1
            images.append({'id':image_id,'width':640,'height':480,'file_name':frame})
            for box,c in zip(boxes,classes):
                w,h=float(box[2]-box[0]),float(box[3]-box[1])
                truth.append({'id':len(truth)+1,'image_id':image_id,'category_id':int(c)+1,'bbox':[float(box[0]),float(box[1]),w,h],'area':w*h,'iscrowd':0})
        xy,regions = roi_grid(prepared)
        fixed_anchors = None
        for mode in CONDITIONS:
            state['mode'] = mode
            capture.clear()
            output = model(batch['img'])
            if mode=='baseline':
                baseline = {k:v.clone() for k,v in capture.items()}
            else:
                compare_control(baseline, mode)
            anchors = detection_rows(mode,output,prepared,seen,det,fp,predictions[mode],fixed_anchors)
            if mode=='baseline': fixed_anchors = anchors
            spatial_rows(mode,xy,regions,prepared,spatial)
        seen += len(prepared)
        if seen%200==0 or seen==total_frames: p.log('TEST',seen,total_frames)
assert seen==total_frames
assert before_hash == parameter_hash()
for handle in handles: handle.remove()

frame = pd.DataFrame(det)
baseline_frame = frame[frame['mode']=='baseline'].merge(pair, on=keys,validate='one_to_one')
assert len(baseline_frame)==len(frame[frame['mode']=='baseline'])
assert (baseline_frame.hit==baseline_frame.three_four_hit).all()
score_error = float((baseline_frame.score-baseline_frame.three_four_qualified_score).abs().max())
iou_error = float((baseline_frame.max_iou-baseline_frame.three_four_max_raw_iou).abs().max())
assert score_error<1e-4 and iou_error<1e-4,(score_error,iou_error)
if not args.check: assert len(baseline_frame)==2749 and seen==1713
frame.to_csv(OUT/'per_target.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(spatial).to_csv(OUT/'spatial.csv',index=False,encoding='utf-8-sig')
p.table('false_candidates.csv',fp)
p.table('propagation.csv',[dict(mode=mode,layer=layer,median_delta=float(np.median(v)),max_delta=float(np.max(v))) for (mode,layer),v in propagation.items()])
if not args.check:
    metrics = []
    for mode,pred in predictions.items():
        metrics.extend(dict(mode=mode,**row) for row in p.eval_coco(images,truth,pred))
        (OUT/f'{mode}_predictions.json').write_text(json.dumps(pred))
    (OUT/'ground_truth.json').write_text(json.dumps({'images':images,'annotations':truth}))
    p.table('coco_size.csv',metrics)

grouped = frame.merge(annotations_prior,on=keys,validate='many_to_one')
summary = []
for (mode,category,cohort), rows in grouped.groupby(['mode','class','cohort']):
    base = grouped[(grouped['mode']=='baseline') & (grouped['class']==category) & (grouped.cohort==cohort)]
    matched = rows.merge(base[keys+['score','anchor_score','anchor_iou','hit']],on=keys,suffixes=('','_baseline'),validate='one_to_one')
    summary.append(dict(mode=mode,category=category,cohort=cohort,n=len(rows),hits=int(rows.hit.sum()),
                        score_median=float(rows.score.median()),score_delta=float((matched.score-matched.score_baseline).median()),
                        anchor_score_delta=float((matched.anchor_score-matched.anchor_score_baseline).median()),
                        anchor_iou_delta=float((matched.anchor_iou-matched.anchor_iou_baseline).median()),
                        score_increased=int((matched.score>matched.score_baseline).sum())))
p.table('cohort_intervention.csv',summary)
(OUT/'verification.json').write_text(json.dumps({'layout':layout,'physical_gpu':3,'gpu_uuid':uuid,'weight_sha256':p.sha(checkpoint),
    'parameter_hash':before_hash,'test_sha256':test_sha,'frames':seen,'targets':len(baseline_frame),
    'baseline_hit_exact':True,'baseline_max_score_error':score_error,'baseline_max_iou_error':iou_error,
    'max_fixed_errors':{'/'.join(k):v for k,v in max_errors.items()},'conditions':CONDITIONS,'check':args.check},indent=2))
print(pd.DataFrame(summary).query("category=='person' and cohort in ['lost','gained']").to_string(index=False),flush=True)
p.log('COMPLETE',OUT)
