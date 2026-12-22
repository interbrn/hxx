"""Individual and complementary deep IR source recovery on the 517-frame reference cohort."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path('/home/huangxinxin/undergraduate-github')
PREVIOUS = ROOT/'runs/detect/temporal19_downsampling_control_20261220'
REFERENCE = PREVIOUS/'reference_ratio1'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PREVIOUS))
from tools.ratio2_complement_runtime import configure_cuda_visibility, check_cuda_visibility

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', required=True)
parser.add_argument('--gpu', type=int, default=3, choices=range(4))
parser.add_argument('--check', action='store_true')
parser.add_argument('--layer', type=int, choices=(3,4,5), required=True)
args = parser.parse_args()
uuid = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
configure_cuda_visibility(uuid, True, cpu=False)

import cv2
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
cv2.setNumThreads(0)
device = torch.device('cuda:0')
check_cuda_visibility(uuid, torch.cuda.device_count())
OUT = Path(args.output).resolve()
OUT.mkdir(parents=True, exist_ok=False)
p.OUT, p.device, p.args = OUT, device, args
other=tuple(f'p{i}' for i in (3,4,5) if i!=args.layer)
interventions=[(f'P{args.layer}_low_fine','L_input',(f'p{args.layer}',)),
               (f'P{"".join(s[1:] for s in other)}_low_fine','L_input',other),
               ('P345_low_fine','L_input',('p3','p4','p5'))]
MODES = ('H', 'L_input', 'L_feature', *(mode for mode,_,_ in interventions))
prior = json.loads((REFERENCE/'A_ratio1_manifest.json').read_text())
weights = Path(prior['weights'])
assert p.sha(weights) == prior['sha256']
data = yaml.safe_load((ROOT/'runs/detect/temporal19_20261215_223002_WyTgo4x7/temporal_feature_up/args.yaml').read_text())['data']
test_path = REFERENCE/'test.txt'
keys = test_path.read_text().splitlines()
assert len(keys)==517 and len(set(keys))==517
if args.check:
    # Include several of the actual previously lost-person frames in the smoke test.
    pair = pd.read_csv(PREVIOUS/'reference_summary/A_ratio1_H_L_feature_paired_targets.csv')
    focus = pair[(pair['class']=='person') & (pair.area<1024) & pair.lost]
    assert len(focus)==13
    rgb_root = Path(data['path'])/data['rgb_dir']
    focus_keys = [str(Path(s).relative_to(rgb_root).with_suffix('')) for s in focus.frame]
    chosen = set(keys[:8]+focus_keys)
    keys = [k for k in keys if k in chosen]
    test_path = OUT/'test_check.txt'
    test_path.write_text('\n'.join(keys)+'\n')


def parameter_hash(model):
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


model = YOLO(str(weights)).model.float().eval().to(device)
model.fuse(verbose=False)
assert model.resolution_ratio==1 and model.fusion_type=='concat' and not model.yaml.get('upsample_ir_input')
parameter_before = parameter_hash(model)
capture = {}
replacement = {}
handles = []


def fusion_input(stage):
    def hook(module, inputs):
        rgb, ir = inputs
        capture[(stage, 'rgb')] = rgb.detach()
        capture[(stage, 'ir_original')] = ir.detach()
        injected = replacement.get(stage, ir)
        assert injected.shape==ir.shape and injected.dtype==ir.dtype and injected.device==ir.device
        capture[(stage, 'ir_used')] = injected.detach()
        return (rgb, injected) if stage in replacement else None
    return hook


for level in range(2,6):
    stage=f'p{level}'
    fusion=model.fusion_convs[stage]
    assert type(fusion).__name__=='DirectConcatFusion' and not getattr(fusion, 'uses_native_ir', False)
    assert getattr(fusion, 'ir_stage', stage)==stage
    handles.append(fusion.register_forward_pre_hook(fusion_input(stage)))
    handles.append(fusion.register_forward_hook(lambda m,x,y,s=stage: capture.__setitem__((s,'fused'),y.detach())))
handles.append(model.backbone_ir[2].register_forward_hook(lambda m,x,y: capture.__setitem__(('p2','ir_native'),y.detach())))
handles.append(model.backbone_ir[0].register_forward_pre_hook(lambda m,x: capture.__setitem__(('input','ir'),x[0].detach())))
handles.append(model.model[18].register_forward_hook(lambda m,x,y: capture.__setitem__(('p2','neck'),y.detach())))
handles.append(model.model[-1].cv3[0][-2].register_forward_hook(lambda m,x,y: capture.__setitem__(('p2','head_cls'),y.detach())))


def run_route(rgb, high, low, route, inject=None):
    capture.clear()
    replacement.clear()
    if inject:
        replacement.update(inject)
    model.resolution_ratio=1 if route=='H' else 2
    model.yaml['upsample_ir_input']=route=='L_input'
    output=model.forward_pair(rgb, high if route=='H' else low)
    expected=high if route=='H' else F.interpolate(low,scale_factor=2,mode='bilinear',align_corners=False) if route=='L_input' else low
    assert torch.equal(capture['input','ir'],expected)
    return output, dict(capture)


def check_equal(actual, expected, label, max_errors):
    err=float((actual-expected).abs().max())
    max_errors[label]=max(err,max_errors.get(label,0.))
    if err>1e-5:
        raise RuntimeError(f'{label} failed, max error {err}')


def extract_detection(v, output, prepared, batch, seen, det, fp, preds, fixed_anchors=None):
    post=v.postprocess(output[0].clone())
    ends=np.cumsum([x.shape[-2]*x.shape[-1] for x in output[1]])
    best_anchors=[]
    for j,(item,boxes,cls) in enumerate(prepared):
        frame=batch['im_file'][j]
        kept=v._prepare_pred(post[j],item).cpu().numpy()
        hit,fps=p.actual_hit(kept,boxes,cls)
        raw=output[0][j].T
        raw_boxes=ops.scale_boxes(item['imgsz'],ops.xywh2xyxy(raw[:,:4]),item['ori_shape'],ratio_pad=item['ratio_pad'])
        iou=box_iou(torch.as_tensor(boxes,device=device),raw_boxes) if len(boxes) else None
        frame_anchors=[]
        for k,(box,c) in enumerate(zip(boxes,cls)):
            w,h=float(box[2]-box[0]),float(box[3]-box[1])
            qualified=iou[k]>=.5
            score=raw[:,4+int(c)]
            stage_scores=[float(score[a:b][qualified[a:b]].max()) if qualified[a:b].any() else 0. for a,b in zip([0,*ends[:-1]],ends)]
            best=int(torch.where(qualified,score,-1.).argmax()) if qualified.any() else -1
            frame_anchors.append(best)
            anchor=best if fixed_anchors is None else fixed_anchors[j][k]
            det.append({'frame':frame,'target':k,'class':p.names[int(c)],'video':Path(frame).stem.split('_frame_')[0],
                        'area':w*h,'size':p.area_bin(w*h),'short_edge':min(w,h),'hit':bool(hit[k]),
                        'max_raw_iou':float(iou[k].max()),'qualified_score':max(stage_scores),
                        'best_raw_stage':f'P{2+np.searchsorted(ends,best,side="right")}' if best>=0 else '',
                        'fixed_low_anchor_index':anchor,'fixed_low_anchor_score':float(score[anchor]) if anchor>=0 else None,
                        'fixed_low_anchor_iou':float(iou[k,anchor]) if anchor>=0 else None,
                        **{f'P{stage}_score': s for stage,s in zip(range(2,6),stage_scores)}})
        best_anchors.append(frame_anchors)
        for x1,y1,x2,y2,sc,c in kept:
            preds.append({'image_id':seen+j+1,'category_id':int(c)+1,'bbox':[float(x1),float(y1),float(x2-x1),float(y2-y1)],'score':float(sc)})
        for c in (0,1):
            fp.append({'frame':frame,'class':p.names[c],'fp':fps[c]})
    return best_anchors


def spatial_regions(prepared, frames):
    """Use the identical 5x5 physical-coordinate target and neighboring background ROIs as prior diagnostics."""
    all_regions=[]; nearest=[]
    for frame,(_,boxes,_) in zip(frames,prepared):
        bg=p.backgrounds(boxes,frame)
        rois=np.asarray([*boxes,*bg],dtype=np.float32).reshape(-1,4)
        all_regions.append(rois)
        center=(rois[:,:2]+rois[:,2:])/2
        wh=(rois[:,2:]-rois[:,:2]).clip(1e-4)
        indices=[]
        for k in range(len(boxes)):
            if len(rois)==len(boxes):
                indices.append(-1)
                continue
            distance=np.linalg.norm((center[len(boxes):]-center[k])/wh[k].clip(8),axis=1)
            size_cost=np.abs(np.log(wh[len(boxes):]/wh[k])).sum(1)
            indices.append(len(boxes)+int(np.argmin(distance+2*size_cost)))
        nearest.append(indices)
    n=max(map(len,all_regions))
    frac=(torch.arange(5,device=device)+.5)/5
    physical=torch.zeros((len(all_regions),n,25,2),device=device)
    for j,boxes in enumerate(all_regions):
        b=torch.as_tensor(boxes,device=device)
        xs=b[:,0,None]+(b[:,2]-b[:,0])[:,None]*frac
        ys=b[:,1,None]+(b[:,3]-b[:,1])[:,None]*frac
        physical[j,:len(b)]=torch.stack((xs[:,None,:].expand(-1,5,-1),ys[:,:,None].expand(-1,-1,5)),dim=-1).reshape(-1,25,2)
    return physical,nearest


def measure_p2_spatial(cap, prepared, frames, physical, nearest, rows):
    """Observe whether deeper source intervention increases target relative to nearby background at P2."""
    for name,key in [('Fused_P2',('p2','fused')),('Neck_P2',('p2','neck')),('HeadCls_P2',('p2','head_cls'))]:
        feat=cap[key].float()
        assert feat.shape[-2:]==(120,160)
        grid=((physical-.5)/4+.5)*physical.new_tensor([2/feat.shape[-1],2/feat.shape[-2]])-1
        z=F.grid_sample(feat,grid,padding_mode='border',align_corners=False).reshape(feat.shape[0],feat.shape[1],physical.shape[1],5,5)
        rms=z.square().mean((1,3,4)).sqrt()
        relative=rms/feat.square().mean((1,2,3)).sqrt().clamp_min(1e-8)[:,None]
        gradient=((z.diff(dim=-1).square().mean((1,3,4))+z.diff(dim=-2).square().mean((1,3,4)))/2).sqrt()/rms.clamp_min(1e-8)
        relative,gradient=relative.cpu().numpy(),gradient.cpu().numpy()
        for j,(frame,(_,boxes,cls)) in enumerate(zip(frames,prepared)):
            for k,(box,c) in enumerate(zip(boxes,cls)):
                near=nearest[j][k]
                rows.append({'frame':frame,'target':k,'class':p.names[int(c)],'layer':name,
                             'relative_rms':float(relative[j,k]),'relative_gradient':float(gradient[j,k]),
                             'local_contrast':float(relative[j,k]-relative[j,near]) if near>=0 else None})


det={r:[] for r in MODES}; fp={r:[] for r in MODES}; preds={r:[] for r in MODES}; spatial={r:[] for r in MODES}
images,annotations=[],[]
errors={}; shapes={}; injected_delta={m:[] for m,_,_ in interventions}
v,loader=p.validator_for(data,test_path,8)
v.init_metrics(model)
p.log('PID',os.getpid(),'physical GPU',args.gpu,uuid,'frames',len(keys),'modes',MODES)
seen=0
with torch.inference_mode():
    for batch in loader:
        batch=v.preprocess(batch)
        rgb,high=batch['img'][:,3:],batch['img'][:,:3]
        # Verification uses the exact same raw native canvas and area-reduced input as the previous replay.
        rgb_root=Path(data['path'])/data['rgb_dir']
        ir_root=Path(data['path'])/data['thermal_dir']
        originals=[]
        for frame in batch['im_file']:
            raw=cv2.imread(str(ir_root/Path(frame).relative_to(rgb_root)))
            assert raw is not None and raw.shape==(480,640,3)
            originals.append(raw[:,:,::-1].transpose(2,0,1).copy())
        original=torch.from_numpy(np.stack(originals)).to(device).float()/255
        check_equal(high,original,'original_canvas',errors)
        low=F.interpolate(high,scale_factor=.5,mode='area')
        prepared=[]
        for j,frame in enumerate(batch['im_file']):
            item=v._prepare_batch(j,batch)
            assert tuple(item['ori_shape'])==tuple(item['imgsz'])==(480,640)
            boxes,cls=item['bbox'].cpu().numpy(),item['cls'].cpu().numpy().astype(int)
            prepared.append((item,boxes,cls))
            images.append({'id':seen+j+1,'width':640,'height':480,'file_name':frame})
            for box,c in zip(boxes,cls):
                w,h=float(box[2]-box[0]),float(box[3]-box[1])
                annotations.append({'id':len(annotations)+1,'image_id':seen+j+1,'category_id':int(c)+1,
                                    'bbox':[float(box[0]),float(box[1]),w,h],'area':w*h,'iscrowd':0})
        base={}; base_outputs={}
        physical,nearest=spatial_regions(prepared,batch['im_file'])
        for route in MODES[:3]:
            output,cap=run_route(rgb,high,low,route)
            base[route]=cap
            base_outputs[route]=output
            shapes[route]=[list(cap['p2','ir_native'].shape[1:]),list(cap['p2','ir_used'].shape[1:])]
            measure_p2_spatial(cap,prepared,batch['im_file'],physical,nearest,spatial[route])
            if route=='H':
                high_raw=output[0].clone()
            elif route=='L_feature':
                low_raw=output[0].clone()
        low_anchors=extract_detection(v,base_outputs['L_feature'],prepared,batch,seen,det['L_feature'],fp['L_feature'],preds['L_feature'])
        for route in ('H','L_input'):
            extract_detection(v,base_outputs[route],prepared,batch,seen,det[route],fp[route],preds[route],low_anchors)
        low_cap=base['L_feature']
        for mode,donor,stages in interventions:
            sources={s:base[donor][s,'ir_used'] for s in stages}
            output,cap=run_route(rgb,high,low,'L_feature',sources)
            stage_deltas=[]
            for stage in ('p2','p3','p4','p5'):
                check_equal(cap[stage,'rgb'],low_cap[stage,'rgb'],f'{mode}_{stage}_rgb',errors)
                check_equal(cap[stage,'ir_original'],low_cap[stage,'ir_original'],f'{mode}_{stage}_ir_before_hook',errors)
                if stage not in sources:
                    check_equal(cap[stage,'ir_used'],low_cap[stage,'ir_used'],f'{mode}_{stage}_ir_used',errors)
                    check_equal(cap[stage,'fused'],low_cap[stage,'fused'],f'{mode}_{stage}_fused',errors)
                else:
                    check_equal(cap[stage,'ir_used'],sources[stage],f'{mode}_{stage}_source',errors)
                    stage_deltas.append(float((cap[stage,'ir_used']-low_cap[stage,'ir_used']).square().mean().sqrt()))
            check_equal(cap['p2','ir_native'],low_cap['p2','ir_native'],f'{mode}_p2_native',errors)
            assert min(stage_deltas)>0
            injected_delta[mode].append(float(np.mean(stage_deltas)))
            extract_detection(v,output,prepared,batch,seen,det[mode],fp[mode],preds[mode],low_anchors)
            measure_p2_spatial(cap,prepared,batch['im_file'],physical,nearest,spatial[mode])
        if seen==0:
            # On the first batch, all four high aligned IR inputs must exactly reconstruct H.
            sources={s:base['H'][s,'ir_used'] for s in ('p2','p3','p4','p5')}
            output,_=run_route(rgb,high,low,'L_feature',sources)
            check_equal(output[0],high_raw,'all_high_sources_reproduce_H',errors)
            output,_=run_route(rgb,high,low,'L_feature',{'p2':low_cap['p2','ir_used']})
            check_equal(output[0],low_raw,'identity_hook_reproduces_L_feature',errors)
            sources={s:base['L_input'][s,'ir_used'] for s in ('p2','p3','p4','p5')}
            output,_=run_route(rgb,high,low,'L_feature',sources)
            check_equal(output[0],base_outputs['L_input'][0],'all_low_fine_sources_reproduce_L_input',errors)
            p.log('shapes [native, aligned]',shapes,'identity checks passed')
        seen+=len(prepared)
        if seen%80==0 or seen==len(keys):
            p.log('TEST progress',seen,len(keys))

assert seen==len(keys)
for h in handles:
    h.remove()
assert parameter_hash(model)==parameter_before and p.sha(weights)==prior['sha256']
for mode in MODES:
    p.table(mode+'_targets.csv',det[mode])
    p.table(mode+'_fp.csv',fp[mode])
    p.table(mode+'_p2_spatial.csv',spatial[mode])
    p.dump(mode+'_pred.json',preds[mode])
    if not args.check:
        p.table(mode+'_coco.csv',p.eval_coco(images,annotations,preds[mode]))

p.dump('annotations.json',{'images':images,'annotations':annotations})
verification={}
for route in MODES[:3]:
    old=pd.read_csv(REFERENCE/f'A_ratio1_{route}_targets.csv')
    current=pd.DataFrame(det[route])
    pair=current.merge(old,on=['frame','target','class'],validate='one_to_one',suffixes=('_new','_old'))
    assert len(pair)==len(current) and (args.check or len(pair)==len(old)==822)
    hit_mismatch=int((pair.hit_new!=pair.hit_old).sum())
    score_err=float((pair.qualified_score_new-pair.qualified_score_old).abs().max())
    iou_err=float((pair.max_raw_iou_new-pair.max_raw_iou_old).abs().max())
    verification[route]={'n':len(pair),'hit_mismatch':hit_mismatch,'score_max_error':score_err,'iou_max_error':iou_err}
    if not args.check:
        assert hit_mismatch==0 and score_err<2e-5 and iou_err<2e-5,verification
p.dump('manifest.json',{'weights':str(weights),'weight_sha256':prior['sha256'],'parameters_unchanged':True,
                        'physical_gpu':args.gpu,'tested_layer':args.layer,'gpu_uuid':uuid,'frames':seen,'n_targets':len(annotations),'test_sha256':p.sha(test_path),
                        'shapes_native_and_aligned':shapes,'max_verification_errors':errors,
                        'baseline_replay':verification,'intervention_sources':{mode:{'donor':donor,'stages':list(stages)} for mode,donor,stages in interventions},
                        'injected_rms_difference':{k:{'median':float(np.median(v)),'min':float(np.min(v))} for k,v in injected_delta.items()}})
p.log('COMPLETED',OUT)
