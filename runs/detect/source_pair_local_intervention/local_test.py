"""Fixed-weight matched-region interventions on representative actual cross-layer models."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT=Path('/home/huangxinxin/undergraduate-github');sys.path.insert(0,str(ROOT))
from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility
parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--quota',type=int,default=40);parser.add_argument('--check',action='store_true');args=parser.parse_args()
UUID=subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=uuid','--format=csv,noheader'],text=True).strip();configure_cuda_visibility(UUID,True,cpu=False)
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou
check_cuda_visibility(UUID,torch.cuda.device_count());torch.set_num_threads(2);device=torch.device('cuda:0')
out=Path(args.output).resolve();out.mkdir(exist_ok=False,parents=True)
runroot=ROOT/'runs/detect';fixed=runroot/'temporal19_cross3_fixed_20261219';old=runroot/'temporal19_cross6_20261218'
models=[('P2',fixed/'two_fixed'),('P3',old/'three'),('P4',fixed/'two_four_fixed'),('P5',old/'two_three_five')]
names={0:'fire',1:'person'}


def rank(s):return hashlib.sha256(s.encode()).digest()
def area_bin(a):return 'tiny' if a<256 else 'small' if a<1024 else 'medium' if a<9216 else 'large'


def select_frames(data):
    path=Path(data['test']);root=Path(data['path']);entries=[x for x in path.read_text().splitlines() if x.strip()];groups=defaultdict(list)
    for e in entries:
        rel=Path(e);label=root/data['label_dir']/rel.with_suffix('.txt')
        if not label.is_file():continue
        rows=[x.split() for x in label.read_text().splitlines() if x.strip()]
        if rows:groups[rel.stem.split('_frame_')[0]].append((e,sorted({int(float(x[0])) for x in rows})))
    chosen={};quota=3 if args.check else args.quota
    for video,items in sorted(groups.items()):
        ranked=sorted(items,key=lambda x:rank('local/'+x[0]));used=set()
        for c in (0,1):
            subset=[e for e,classes in ranked if c in classes and e not in used][:quota//2]
            for e in subset:chosen[e]=c;used.add(e)
        for e,classes in ranked:
            if len(used)>=quota:break
            if e not in used:chosen[e]=min(classes,key=lambda c:rank(e+str(c)));used.add(e)
    output=out/'test.txt';output.write_text('\n'.join(e for e in entries if e in chosen)+'\n')
    # Dataset loader uses absolute RGB paths; map the relative stem to selected class.
    return output,{Path(e).stem:c for e,c in chosen.items()}


def rectangle(box,h,w):
    x1,y1,x2,y2=box
    l=max(0,min(w-1,int(np.floor(x1*w/640))));r=min(w,max(l+1,int(np.ceil(x2*w/640))))
    t=max(0,min(h-1,int(np.floor(y1*h/480))));b=min(h,max(t+1,int(np.ceil(y2*h/480))))
    return t,b,l,r


def matched_regions(boxes,j,h,w):
    target=rectangle(boxes[j],h,w);t,b,l,r=target;bh,bw=b-t,r-l
    occupied=np.zeros((h,w),bool)
    for box in boxes:
        y1,y2,x1,x2=rectangle(box,h,w);occupied[y1:y2,x1:x2]=True
    integral=np.pad(occupied.astype(int),((1,0),(1,0))).cumsum(0).cumsum(1)
    sums=integral[bh:,bw:]-integral[:-bh,bw:]-integral[bh:,:-bw]+integral[:-bh,:-bw]
    y,x=np.where(sums==0)
    if not len(y):return target,None
    # Closest equal-grid-size unannotated rectangle, avoiding all labelled boxes.
    dist=(y-t)**2+(x-l)**2;index=int(np.argmin(dist));yy,xx=int(y[index]),int(x[index]);return target,(yy,yy+bh,xx,xx+bw)


def match(pred,boxes,classes):
    hit=np.zeros(len(boxes),bool);p=pred[pred[:,4]>=.25]
    for row in p[np.argsort(-p[:,4])]:
        ids=np.flatnonzero((classes==int(row[5]))&~hit)
        if len(ids):
            iou=box_iou(torch.tensor(row[:4],dtype=torch.float32)[None],torch.tensor(boxes[ids],dtype=torch.float32)).numpy()[0];best=int(iou.argmax())
            if iou[best]>=.5:hit[ids[best]]=True
    return hit


def validator(data,path):
    v=DetectionValidator(save_dir=out,args={'split':'test','imgsz':[480,640],'batch':8,'workers':0,'half':False,'conf':.001,'iou':.7,'max_det':300,'rect':True,'plots':False});v.device,v.training,v.stride=device,False,32
    v.data={**data,'test':str(path),'cache_dir':str(out/'cache')};loader=v.get_dataloader(str(path),8);v.dataloader=loader
    return v,loader


def main():
    data=yaml.safe_load((models[0][1]/'args.yaml').read_text())['data'];path,selected=select_frames(data)
    print('selected',len(selected),'frames; GPU3',UUID,flush=True)
    testhash=hashlib.sha256(Path(data['test']).read_bytes()).hexdigest();rows=[];selected_ids={}
    for stage,run in models:
        data=yaml.safe_load((run/'args.yaml').read_text())['data'];assert hashlib.sha256(Path(data['test']).read_bytes()).hexdigest()==testhash
        model=YOLO(str(run/'weights/best.pt')).model.float().eval().to(device);model.fuse(verbose=False)
        fusion=model.fusion_convs[stage.lower()];src=getattr(fusion,'ir_stage',stage.lower());assert src==f'p{int(stage[1:])-1}',(stage,src)
        state={'condition':'baseline','boxes':[],'indices':[],'eligible':[],'dose':[],'patches':[]}
        def hook(module,inputs):
            rgb,ir=inputs
            if state['condition']=='baseline':return None
            h,w=ir.shape[-2:];low=F.interpolate(F.adaptive_avg_pool2d(ir,((h+1)//2,(w+1)//2)),size=(h,w),mode='bilinear',align_corners=False)
            delta=low-ir;changed=ir.clone();eligible=[];doses=[];patches=[]
            for i,(boxes,j) in enumerate(zip(state['boxes'],state['indices'])):
                target,bg=matched_regions(boxes,j,h,w);eligible.append(bg is not None)
                if bg is None:doses.append(0.);patches.append(0);continue
                t,b,l,r=target;yt,yb,xl,xr=bg;d0=delta[i,:,t:b,l:r];d1=delta[i,:,yt:yb,xl:xr];n0=d0.norm();n1=d1.norm();dose=torch.minimum(n0,n1)
                doses.append(float(dose/(ir[i].norm().clamp_min(1e-8))));patches.append((b-t)*(r-l))
                if state['condition']=='target':changed[i,:,t:b,l:r]+=d0*(dose/n0.clamp_min(1e-8))
                else:changed[i,:,yt:yb,xl:xr]+=d1*(dose/n1.clamp_min(1e-8))
            state['eligible']=eligible;state['dose']=doses;state['patches']=patches
            return rgb,changed
        handle=fusion.register_forward_pre_hook(hook);v,loader=validator(data,path);v.init_metrics(model);seen=0
        for batch in loader:
            batch=v.preprocess(batch);prepared=[];indices=[];boxes_list=[]
            for j,frame in enumerate(batch['im_file']):
                p=v._prepare_batch(j,batch);boxes=p['bbox'].cpu().numpy();cc=p['cls'].cpu().numpy().astype(int);key=Path(frame).stem;eligible=np.flatnonzero(cc==selected[key]);assert len(eligible),(key,selected[key],cc)
                idx=min(eligible,key=lambda k:rank(key+str(k)));idx=int(idx);identity=(idx,int(cc[idx]),float((boxes[idx,2]-boxes[idx,0])*(boxes[idx,3]-boxes[idx,1])))
                if key in selected_ids:assert selected_ids[key]==identity
                else:selected_ids[key]=identity
                prepared.append((p,boxes,cc,key));indices.append(idx);boxes_list.append(boxes)
            state['indices']=indices;state['boxes']=boxes_list
            batch_rows={}
            for condition in ('baseline','target','background'):
                state['condition']=condition
                with torch.inference_mode():
                    output=model(batch['img']);pred=v.postprocess(output[0].clone());current=[]
                    for j,(p,boxes,cc,key) in enumerate(prepared):
                        idx=indices[j];c=int(cc[idx]);raw=output[0][j].T;rawb=ops.scale_boxes(p['imgsz'],ops.xywh2xyxy(raw[:,:4]),p['ori_shape'],ratio_pad=p['ratio_pad']);iou=box_iou(torch.as_tensor(boxes[idx:idx+1],device=device),rawb)[0];q=iou>=.5
                        pr=v._prepare_pred(pred[j],p).cpu().numpy();actual=match(pr,boxes,cc);area=selected_ids[key][2]
                        current.append(dict(model=run.name,stage=stage,source=src,condition=condition,frame=key,category=names[c],target=idx,area=area,size=area_bin(area),hit=bool(actual[idx]),max_iou=float(iou.max()),score=float(raw[q,4+c].max()) if q.any() else 0.))
                    batch_rows[condition]=current
                if condition=='target':target_meta=(list(state['eligible']),list(state['dose']),list(state['patches']))
                if condition=='background':assert target_meta==(state['eligible'],state['dose'],state['patches'])
            for condition,group in batch_rows.items():
                for i,row in enumerate(group):row.update(eligible=target_meta[0][i],dose=target_meta[1][i],cells=target_meta[2][i]);rows.append(row)
            seen+=len(prepared)
            if seen%160==0:print(stage,seen,len(selected),flush=True)
        handle.remove();assert seen==len(selected);print(stage,run.name,seen,'complete',flush=True);del model;torch.cuda.empty_cache()
    with (out/'paired_local.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'manifest.json').write_text(json.dumps({'gpu':UUID,'test_sha256':testhash,'selected':len(selected),'models':[(p,str(r)) for p,r in models],'conditions':['baseline','target','background'],'selection':'deterministic per-video class-balanced one annotated GT per frame; nearest equally sized nonoverlapping unannotated rectangle; pair-matched perturbation L2 dose'},indent=2))
    print('COMPLETE',out,flush=True)


if __name__=='__main__':main()
