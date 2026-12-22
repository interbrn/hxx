"""Frozen P235 seed-specific dependence on individual native IR source grids."""
import argparse, json, os, subprocess, sys
from collections import defaultdict
from pathlib import Path

ROOT=Path('/home/huangxinxin/undergraduate-github').resolve();RUN=ROOT/'runs/detect'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(RUN/'temporal19_downsampling_control_20261220'))
from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility
parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=(0,1,2),required=True);parser.add_argument('--gpu',type=int,choices=(1,2,3),required=True);parser.add_argument('--output',required=True);parser.add_argument('--check',action='store_true');args=parser.parse_args()
uuid=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip();configure_cuda_visibility(uuid,True,cpu=False)
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from ultralytics import YOLO
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou
import protocol as p

torch.set_num_threads(2);check_cuda_visibility(uuid,torch.cuda.device_count());device=torch.device('cuda:0')
OUT=Path(args.output).resolve();OUT.mkdir(parents=True,exist_ok=False);p.OUT,p.args,p.device=OUT,args,device
BASE=OUT.parent/f'seed{args.seed}'
manifest=json.loads((BASE/'manifest.json').read_text());weight=Path(manifest['weights']['P235']['path']);assert p.sha(weight)==manifest['weights']['P235']['sha256']
root=weight.parent.parent;data=yaml.safe_load((root/'args.yaml').read_text())['data'];test=BASE/'test.txt';expected_count=len(test.read_text().splitlines());assert expected_count==1713
if args.check:
    test=OUT/'test_check.txt';test.write_text('\n'.join((BASE/'test.txt').read_text().splitlines()[:24])+'\n');expected_count=24
model=YOLO(str(weight)).model.float().eval().to(device);model.fuse(verbose=False)
assert [getattr(model.fusion_convs[f'p{i}'],'ir_stage',f'p{i}') for i in range(2,6)]==['p1','p2','p4','p4']
CONDITIONS=('baseline','P2_coarse','P3_coarse','P5_coarse')
capture={};handles=[];condition='baseline';moments=defaultdict(list);max_unchanged=defaultdict(float);deltas=defaultdict(list)


def coarsen(x):
    h,w=x.shape[-2:];low=F.interpolate(F.adaptive_avg_pool2d(x,((h+1)//2,(w+1)//2)),size=(h,w),mode='bilinear',align_corners=False)
    mu=x.mean((-2,-1),keepdim=True);sd=x.std((-2,-1),unbiased=False,keepdim=True);low_sd=low.std((-2,-1),unbiased=False,keepdim=True)
    result=(low-low.mean((-2,-1),keepdim=True))*(sd/low_sd.clamp_min(1e-8))+mu
    return result


for level in range(2,6):
    def hook(module,inputs,level=level):
        rgb,ir=inputs;capture[f'RGB_P{level}']=rgb.detach();capture[f'IR_before_P{level}']=ir.detach();changed=ir
        if condition==f'P{level}_coarse':
            changed=coarsen(ir)
            muerr=(changed.mean((-2,-1))-ir.mean((-2,-1))).abs().max();sderr=(changed.std((-2,-1),unbiased=False)-ir.std((-2,-1),unbiased=False)).abs().max()
            moments[condition].append((float(muerr),float(sderr)))
        capture[f'IR_used_P{level}']=changed.detach();return (rgb,changed) if condition==f'P{level}_coarse' else None
    handles.append(model.fusion_convs[f'p{level}'].register_forward_pre_hook(hook))
    handles.append(model.fusion_convs[f'p{level}'].register_forward_hook(lambda m,x,y,level=level:capture.__setitem__(f'Fused_P{level}',y.detach())))
for name,module in [('Neck_P2',model.model[18]),('HeadCls_P2',model.model[-1].cv3[0][-2]),('HeadBox_P2',model.model[-1].cv2[0][-2])]:
    handles.append(module.register_forward_hook(lambda m,x,y,k=name:capture.__setitem__(k,y.detach())))


def relative_delta(a,b):return (a.float()-b.float()).square().flatten(1).mean(1).sqrt()/a.float().square().flatten(1).mean(1).sqrt().clamp_min(1e-8)
v,loader=p.validator_for(data,test,8);v.init_metrics(model)
rows={c:[] for c in CONDITIONS};preds={c:[] for c in CONDITIONS};fps={c:[] for c in CONDITIONS};images=[];annotations=[];seen=0
p.log('seed',args.seed,'GPU',args.gpu,'frames',expected_count)
with torch.inference_mode():
    for batch in loader:
        batch=v.preprocess(batch);prepared=[]
        for j,frame in enumerate(batch['im_file']):
            item=v._prepare_batch(j,batch);assert tuple(item['ori_shape'])==tuple(item['imgsz'])==(480,640)
            boxes=item['bbox'].cpu().numpy();cls=item['cls'].cpu().numpy().astype(int);prepared.append((item,boxes,cls));imgid=seen+j+1
            images.append({'id':imgid,'width':640,'height':480,'file_name':frame})
            for box,c in zip(boxes,cls):
                w,h=float(box[2]-box[0]),float(box[3]-box[1]);annotations.append({'id':len(annotations)+1,'image_id':imgid,'category_id':int(c)+1,'bbox':[float(box[0]),float(box[1]),w,h],'area':w*h,'iscrowd':0})
        baseline={};baseline_anchors=[]
        for condition in CONDITIONS:
            capture.clear();output=model(batch['img'])
            if condition=='baseline':baseline=dict(capture)
            else:
                layer=int(condition[1]);changed=f'IR_used_P{layer}'
                for key,z in capture.items():
                    if key.startswith(('RGB_P','IR_before_P')) or (key.startswith(('IR_used_P','Fused_P')) and not key.endswith(f'P{layer}')):
                        err=float((z-baseline[key]).abs().max());max_unchanged[condition]=max(max_unchanged[condition],err);assert err<1e-5,(condition,key,err)
                for name in (changed,f'Fused_P{layer}','Neck_P2','HeadCls_P2','HeadBox_P2'):
                    deltas[condition,name].extend(relative_delta(baseline[name],capture[name]).cpu().tolist())
            ends=np.cumsum([x.shape[-2]*x.shape[-1] for x in output[1]]);post=v.postprocess(output[0].clone())
            for j,(item,boxes,cls) in enumerate(prepared):
                frame=batch['im_file'][j];video=Path(frame).stem.split('_frame_')[0];pred=v._prepare_pred(post[j],item).cpu().numpy();hit,fp=p.actual_hit(pred,boxes,cls)
                raw=output[0][j].T;raw_boxes=ops.scale_boxes(item['imgsz'],ops.xywh2xyxy(raw[:,:4]),item['ori_shape'],ratio_pad=item['ratio_pad']);ious=box_iou(torch.as_tensor(boxes,device=device),raw_boxes) if len(boxes) else None
                anchors=[]
                for k,(box,c) in enumerate(zip(boxes,cls)):
                    q=ious[k]>=.5;score=raw[:,4+int(c)];best=int(torch.where(q,score,-1.).argmax()) if q.any() else -1;idx=best if best>=0 else int(ious[k].argmax());anchors.append(idx)
                    anchor=idx if condition=='baseline' else baseline_anchors[j][k]
                    w,h=float(box[2]-box[0]),float(box[3]-box[1]);area=w*h
                    rows[condition].append({'frame':frame,'target':k,'class':p.names[int(c)],'video':video,'area':area,'size':p.area_bin(area),'hit':bool(hit[k]),'max_raw_iou':float(ious[k].max()),
                                           'qualified_score':float(score[best]) if best>=0 else 0.,'best_raw_stage':f'P{2+int(np.searchsorted(ends,best,side="right"))}' if best>=0 else '',
                                           'fixed_anchor_score':float(score[anchor]),'fixed_anchor_iou':float(ious[k,anchor])})
                if condition=='baseline':baseline_anchors.append(anchors)
                for x1,y1,x2,y2,sc,c in pred:preds[condition].append({'image_id':seen+j+1,'category_id':int(c)+1,'bbox':[float(x1),float(y1),float(x2-x1),float(y2-y1)],'score':float(sc)})
                for c in (0,1):fps[condition].append({'frame':frame,'class':p.names[c],'fp':fp[c]})
        seen+=len(prepared)
        if seen%200==0 or seen==expected_count:p.log('TEST',seen,expected_count)
assert seen==expected_count
for h in handles:h.remove()
prior=pd.read_csv(BASE/'P235_targets.csv');current=pd.DataFrame(rows['baseline']);pair=current.merge(prior,on=['frame','target','class'],suffixes=('_now','_prior'),validate='one_to_one')
assert len(pair)==len(current) and (args.check or len(pair)==2749)
errors={'hit_mismatches':int((pair.hit_now!=pair.hit_prior).sum()),'max_score_error':float((pair.qualified_score_now-pair.qualified_score_prior).abs().max()),'max_iou_error':float((pair.max_raw_iou_now-pair.max_raw_iou_prior).abs().max())}
if not args.check:assert errors['hit_mismatches']==0 and max(errors['max_score_error'],errors['max_iou_error'])<2e-5,errors
for c in CONDITIONS:
    p.table(c+'_targets.csv',rows[c]);p.table(c+'_fp.csv',fps[c]);p.dump(c+'_pred.json',preds[c])
    if not args.check:p.table(c+'_coco_size.csv',p.eval_coco(images,annotations,preds[c]))
assert p.sha(weight)==manifest['weights']['P235']['sha256']
p.table('propagation.csv',[{'condition':c,'layer':layer,'median_relative_RMS_delta':float(np.median(x))} for (c,layer),x in deltas.items()]);p.dump('ground_truth.json',{'images':images,'annotations':annotations})
p.dump('manifest.json',{'seed':args.seed,'gpu':args.gpu,'weights':str(weight),'weights_sha256':p.sha(weight),'frames':seen,'targets':len(annotations),'baseline_replay':errors,
                       'unchanged_branch_max_error':dict(max_unchanged),'moment_error':{k:{'mean_max_error':max(a for a,b in v),'std_max_error':max(b for a,b in v)} for k,v in moments.items()}})
p.log('COMPLETE',OUT)
