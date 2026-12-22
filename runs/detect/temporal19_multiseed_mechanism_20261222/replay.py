"""Same-seed C/E/P235 frozen replay: target candidates, box/score exchanges and aligned feature probes."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path('/home/huangxinxin/undergraduate-github').resolve()
RUN=ROOT/'runs/detect'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(RUN/'temporal19_downsampling_control_20261220'))
from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--seed',type=int,choices=(0,1,2),required=True)
parser.add_argument('--gpu',type=int,choices=(1,2,3),required=True)
parser.add_argument('--output',required=True);parser.add_argument('--check',action='store_true')
args=parser.parse_args()
uuid=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
configure_cuda_visibility(uuid,True,cpu=False)
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from ultralytics import YOLO
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou
import protocol as p

torch.set_num_threads(2);check_cuda_visibility(uuid,torch.cuda.device_count())
device=torch.device('cuda:0');OUT=Path(args.output).resolve();OUT.mkdir(parents=True,exist_ok=False);p.OUT,p.args,p.device=OUT,args,device
BASE=RUN/'temporal19_20261215_223002_WyTgo4x7'
MULTI=RUN/'temporal19_multiseed_20261221'
PARENTS={'C':BASE/'temporal_feature_up','E':BASE/'temporal_input_up','P235':RUN/'temporal19_cross6_20261218/two_three_five'}
GROUPS={'C':'C','E':'E','P235':'two_three_five'}
MODES=tuple(GROUPS)
HYBRIDS={'Ebox_P235score':('E','P235'),'P235box_Escore':('P235','E'),'Cbox_Escore':('C','E'),'Ebox_Cscore':('E','C')}
EVAL=(*MODES,*HYBRIDS)
data=yaml.safe_load((PARENTS['C']/'args.yaml').read_text())['data']
selections=p.samples(data)


def checkpoint(mode):
    return PARENTS[mode] if args.seed==0 else MULTI/f'{GROUPS[mode]}_s{args.seed}'


models={}; layers={}; captures={}; handles=[]; weights={}; source_maps={}
for mode in MODES:
    root=checkpoint(mode); a=yaml.safe_load((root/'args.yaml').read_text())
    assert int(a['seed'])==args.seed and all(p.sha(a['data'][s])==p.sha(data[s]) for s in selections)
    pt=root/'weights/best.pt';weights[mode]={'path':str(pt),'sha256':p.sha(pt)}
    model=YOLO(str(pt)).model.float().eval().to(device);model.fuse(verbose=False)
    expected=['p1','p2','p4','p4'] if mode=='P235' else ['p2','p3','p4','p5']
    actual=[getattr(model.fusion_convs[f'p{i}'],'ir_stage',f'p{i}') for i in range(2,6)]
    assert actual==expected and bool(model.yaml.get('upsample_ir_input'))==(mode=='E')
    models[mode]=model;source_maps[mode]=actual;capture={};captures[mode]=capture;items={}
    ir_scale=1 if mode=='E' else 2
    for level,i in zip(range(1,6),(0,2,4,6,8)):
        if level>=2:items[f'RGBBackbone_P{level}']=(model.backbone_rgb[i],level,1)
        items[f'IRBackbone_P{level}']=(model.backbone_ir[i],level,ir_scale)
    for level,i in zip(range(2,6),(18,21,24,27)):
        fusion=model.fusion_convs[f'p{level}']
        items[f'Fused_P{level}']=(fusion,level,1)
        items[f'AlignedIR_P{level}']=(getattr(fusion,'ir_project',None),level,1)
        items[f'Neck_P{level}']=(model.model[i],level,1)
        items[f'HeadCls_P{level}']=(model.model[-1].cv3[level-2][-2],level,1)
    layers[mode]=items
    for key,(module,level,scale) in items.items():
        if module is None:handles.append(model.fusion_convs[f'p{level}'].register_forward_pre_hook(lambda m,x,k=key,c=capture:c.__setitem__(k,x[1].detach())))
        else:handles.append(module.register_forward_hook(lambda m,x,y,k=key,c=capture:c.__setitem__(k,y.detach())))
    p.log('loaded',mode,args.seed,actual)


def region_metadata(v,batch):
    local=[];meta=[];prepared=[];nearest=[]
    for j,frame in enumerate(batch['im_file']):
        item=v._prepare_batch(j,batch);assert tuple(item['ori_shape'])==tuple(item['imgsz'])==(480,640)
        boxes=item['bbox'].cpu().numpy();cls=item['cls'].cpu().numpy().astype(int)
        bg=p.backgrounds(boxes,frame);rois=np.asarray([*boxes,*bg],dtype=np.float32).reshape(-1,4)
        video=Path(frame).stem.split('_frame_')[0];local.append(rois);prepared.append((item,boxes,cls))
        for k,(box,c) in enumerate(zip(rois,[*cls,*([2]*len(bg))])):
            meta.append({'frame':frame,'id':k if k<len(boxes) else k-len(boxes),'class':p.names[int(c)],'video':video,'area':float((box[2]-box[0])*(box[3]-box[1]))})
        center=(rois[:,:2]+rois[:,2:])/2;wh=(rois[:,2:]-rois[:,:2]).clip(1e-4);near=[]
        for k in range(len(boxes)):
            if not len(bg):near.append(-1);continue
            dist=np.linalg.norm((center[len(boxes):]-center[k])/wh[k].clip(8),axis=1)
            size=np.abs(np.log(wh[len(boxes):]/wh[k])).sum(1)
            near.append(len(boxes)+int(np.argmin(dist+2*size)))
        nearest.append(near)
    n=max(map(len,local));frac=(torch.arange(5,device=device)+.5)/5
    physical=torch.zeros((len(local),n,25,2),device=device)
    for j,boxes in enumerate(local):
        b=torch.as_tensor(boxes,device=device);xs=b[:,0,None]+(b[:,2]-b[:,0])[:,None]*frac;ys=b[:,1,None]+(b[:,3]-b[:,1])[:,None]*frac
        physical[j,:len(b)]=torch.stack((xs[:,None,:].expand(-1,5,-1),ys[:,:,None].expand(-1,-1,5)),dim=-1).reshape(-1,25,2)
    return local,meta,prepared,nearest,physical


def measure(mode,local,meta,prepared,nearest,physical,test,rows):
    result={}
    for layer,feature in captures[mode].items():
        _,level,scale=layers[mode][layer];step=2**level*scale
        grid=((physical-.5*scale)/step+.5)*physical.new_tensor([2/feature.shape[-1],2/feature.shape[-2]])-1
        z=F.grid_sample(feature.float(),grid,padding_mode='border',align_corners=False)
        pooled=z.mean(-1);result[layer]=torch.cat([pooled[j,:,:len(x)].T for j,x in enumerate(local)]).cpu().numpy()
        if not test:continue
        z=z.reshape(z.shape[0],z.shape[1],physical.shape[1],5,5);rms=z.square().mean((1,3,4)).sqrt()
        relative=rms/feature.float().square().mean((1,2,3)).sqrt().clamp_min(1e-8)[:,None]
        spatial=z.var(dim=(3,4),unbiased=False).mean(1).sqrt()/rms.clamp_min(1e-8)
        rel,sv=relative.cpu().numpy(),spatial.cpu().numpy();offset=0
        for j,rois in enumerate(local):
            n_gt=len(prepared[j][1])
            for k in range(len(rois)):
                near=nearest[j][k] if k<n_gt else -1
                rows.append({'layer':layer,**meta[offset+k],'relative_rms':float(rel[j,k]),'relative_spatial_variation':float(sv[j,k]),
                             'local_contrast':float(rel[j,k]-rel[j,near]) if near>=0 else None})
            offset+=len(rois)
    for level in range(2,6):result[f'Joint_P{level}']=np.concatenate((result[f'RGBBackbone_P{level}'],result[f'AlignedIR_P{level}']),axis=1)
    return result


def write_probe(data,labels,areas,mode,layer,rows):
    """Same 16-dimensional PCA/ridge protocol; TEST tiny bin shares TRAIN/VAL fit."""
    src=np.asarray(data['train'],dtype=np.float64);mu=src.mean(0);sd=src.std(0).clip(1e-6);z=(src-mu)/sd
    q=min(16,z.shape[1],z.shape[0]-1);_,vec=np.linalg.eigh(z.T@z/max(1,len(z)));proj=vec[:,-q:]
    scale=(z@proj).std(0).clip(1e-6)
    x={s:((np.asarray(a,dtype=np.float64)-mu)/sd)@proj/scale for s,a in data.items()}
    def ba(pred,y):return float(np.mean([(pred[y==c]==c).mean() for c in (0,1)])) if len(np.unique(y))==2 else np.nan
    for task,(pos,neg) in p.TASKS.items():
        select={s:np.isin(y,(pos,neg)) for s,y in labels.items()}
        ys={s:(labels[s][v]==pos).astype(int) for s,v in select.items()}
        xs={s:np.pad(x[s][select[s]],((0,0),(0,1)),constant_values=1) for s in labels}
        if any(len(np.unique(y))!=2 for y in ys.values()):continue
        y=ys['train'];w=np.where(y==1,.5/(y==1).sum(),.5/(y==0).sum());gram=xs['train'].T@(w[:,None]*xs['train']);rhs=xs['train'].T@(w*y)
        fits=[]
        for alpha in (.001,.01,.1,1.):
            reg=np.eye(gram.shape[0])*alpha;reg[-1,-1]=0;beta=np.linalg.solve(gram+reg,rhs)
            fits.append((ba(xs['val']@beta>=.5,ys['val']),alpha,beta))
        val,alpha,beta=max(fits,key=lambda r:r[0]);pred=xs['test']@beta>=.5;y=ys['test'];a=areas[select['test']]
        for size,mask in [('all',np.ones(len(y),bool)),('tiny',a<256),('small_combined',a<1024)]:
            yy=y[mask];pp=pred[mask]
            if len(np.unique(yy))<2:continue
            rows.append({'mode':mode,'layer':layer,'task':task,'size':size,'dimensions':q,'val_ba':val,'alpha':alpha,'test_ba':ba(pp,yy),
                         'positive_n':int((yy==1).sum()),'negative_n':int((yy==0).sum()),'positive_recall':float(pp[yy==1].mean()),'negative_recall':float((~pp[yy==0]).mean())})


def model_candidates(raw,prepared,ends):
    records=[]
    for j,(item,boxes,cls) in enumerate(prepared):
        value=raw[j].T;raw_boxes=ops.scale_boxes(item['imgsz'],ops.xywh2xyxy(value[:,:4]),item['ori_shape'],ratio_pad=item['ratio_pad'])
        iou=box_iou(torch.as_tensor(boxes,device=device),raw_boxes) if len(boxes) else None
        local=[]
        for k,c in enumerate(cls):
            score=value[:,4+int(c)];q=iou[k]>=.5;q75=iou[k]>=.75
            best=int(torch.where(q,score,-1.).argmax()) if q.any() else -1
            best_iou=int(iou[k].argmax());anchor=best if best>=0 else best_iou
            local.append({'score_vector':score,'iou_vector':iou[k],'anchor':anchor,'anchor_qualified':best>=0,
                          'max_raw_iou':float(iou[k, best_iou]),'qualified_score':float(score[best]) if best>=0 else 0.,
                          'qualified_score75':float(score[q75].max()) if q75.any() else 0.,'score_at_max_iou':float(score[best_iou]),
                          'best_qualified_iou':float(iou[k,best]) if best>=0 else 0.,'best_anchor_index':best,
                          'best_raw_stage':f'P{2+int(np.searchsorted(ends,best,side="right"))}' if best>=0 else ''})
        records.append(local)
    return records


arrays={m:{} for m in MODES};label_by_split={};regions={};spatial={m:[] for m in MODES}
det={m:[] for m in MODES};predictions={m:[] for m in EVAL};fps={m:[] for m in EVAL};hit_rows={m:[] for m in EVAL}
gt_images=[];gt_annotations=[];grid_shapes=None;shapes={m:{} for m in MODES}
p.log('PID',os.getpid(),'seed',args.seed,'GPU',args.gpu,uuid,'selections',{s:n for s,(_,n) in selections.items()})
with torch.inference_mode():
    for split,(path,count) in selections.items():
        v,loader=p.validator_for(data,path,8);v.init_metrics(models['C'])
        feature_parts={m:defaultdict(list) for m in MODES};metadata=[];seen=0;test=split=='test'
        for batch in loader:
            batch=v.preprocess(batch)
            local,meta,prepared,nearest,physical=region_metadata(v,batch);metadata.extend(meta)
            raw_by_mode={};ends=None
            for mode in MODES:
                captures[mode].clear();output=models[mode](batch['img'])
                assert set(captures[mode])==set(layers[mode])
                if not shapes[mode]:shapes[mode]={k:list(v.shape[1:]) for k,v in captures[mode].items()}
                vals=measure(mode,local,meta,prepared,nearest,physical,test,spatial[mode])
                for key,value in vals.items():feature_parts[mode][key].append(value)
                if test:
                    raw_by_mode[mode]=output[0].clone();shape=[list(x.shape[-2:]) for x in output[1]]
                    if grid_shapes is None:grid_shapes=shape
                    assert shape==grid_shapes
                    ends=np.cumsum([x.shape[-2]*x.shape[-1] for x in output[1]])
                    assert raw_by_mode[mode].shape[1]==6 and raw_by_mode[mode].shape[2]==ends[-1]
                captures[mode].clear()
            if test:
                candidates={m:model_candidates(raw_by_mode[m],prepared,ends) for m in MODES}
                for j,(item,boxes,cls) in enumerate(prepared):
                    frame=batch['im_file'][j];imgid=seen+j+1
                    gt_images.append({'id':imgid,'width':640,'height':480,'file_name':frame})
                    for box,c in zip(boxes,cls):
                        w,h=float(box[2]-box[0]),float(box[3]-box[1]);gt_annotations.append({'id':len(gt_annotations)+1,'image_id':imgid,'category_id':int(c)+1,'bbox':[float(box[0]),float(box[1]),w,h],'area':w*h,'iscrowd':0})
                for hybrid,(box_mode,score_mode) in HYBRIDS.items():raw_by_mode[hybrid]=torch.cat((raw_by_mode[box_mode][:,:4],raw_by_mode[score_mode][:,4:]),dim=1)
                for mode in EVAL:
                    predicted=v.postprocess(raw_by_mode[mode].clone())
                    for j,(item,boxes,cls) in enumerate(prepared):
                        frame=batch['im_file'][j];video=Path(frame).stem.split('_frame_')[0]
                        pred=v._prepare_pred(predicted[j],item).cpu().numpy();hit,fp=p.actual_hit(pred,boxes,cls)
                        for x1,y1,x2,y2,sc,c in pred:predictions[mode].append({'image_id':seen+j+1,'category_id':int(c)+1,'bbox':[float(x1),float(y1),float(x2-x1),float(y2-y1)],'score':float(sc)})
                        for c in (0,1):fps[mode].append({'frame':frame,'class':p.names[c],'fp':fp[c]})
                        for k,(box,c) in enumerate(zip(boxes,cls)):
                            w,h=float(box[2]-box[0]),float(box[3]-box[1]);area=w*h
                            row={'frame':frame,'target':k,'class':p.names[int(c)],'video':video,'area':area,'size':p.area_bin(area),'hit':bool(hit[k])}
                            hit_rows[mode].append(row)
                            if mode not in MODES:continue
                            raw=candidates[mode][j][k];info={key:value for key,value in raw.items() if key not in ('score_vector','iou_vector','anchor','anchor_qualified')}
                            for ref in ('C','E'):
                                r=candidates[ref][j][k];anchor=r['anchor']
                                info[f'{ref}_reference_anchor']=anchor;info[f'{ref}_reference_qualified']=r['anchor_qualified']
                                info[f'{ref}_anchor_score']=float(raw['score_vector'][anchor]);info[f'{ref}_anchor_iou']=float(raw['iou_vector'][anchor])
                            det[mode].append({**row,**info,'short_edge':min(w,h)})
            seen+=len(local)
            if seen%200==0 or seen==count:p.log(split,seen,count)
        assert seen==count
        for mode in MODES:arrays[mode][split]={k:np.concatenate(x) for k,x in feature_parts[mode].items()}
        label_by_split[split]=np.asarray([{'fire':0,'person':1,'unannotated_background':2}[a['class']] for a in metadata]);regions[split]=metadata
        p.log(split,'complete',len(metadata),'regions')

for h in handles:h.remove()
regions_audit={s:{'n':len(r),'counts':dict(Counter(a['class'] for a in r)),'signature':hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()} for s,r in regions.items()}
if not args.check:
    old=json.loads((RUN/'temporal_cde_diagnostics_20261218/full1/C_regions.json').read_text());assert regions_audit==old,(regions_audit,old)
    assert len(gt_images)==1713 and len(gt_annotations)==2749
areas=np.asarray([a['area'] for a in regions['test']]);probe=[]
for mode in MODES:
    p.table(f'{mode}_targets.csv',det[mode]);p.table(f'{mode}_spatial.csv',spatial[mode]);p.dump(f'{mode}_shapes.json',shapes[mode])
    for key in arrays[mode]['train']:write_probe({s:arrays[mode][s][key] for s in selections},label_by_split,areas,mode,key,probe)
p.table('probe.csv',probe)
for mode in EVAL:
    p.table(f'{mode}_hits.csv',hit_rows[mode]);p.table(f'{mode}_fp.csv',fps[mode]);p.dump(f'{mode}_pred.json',predictions[mode])
    if not args.check:p.table(f'{mode}_coco_size.csv',p.eval_coco(gt_images,gt_annotations,predictions[mode]))
p.dump('ground_truth.json',{'images':gt_images,'annotations':gt_annotations,'categories':[{'id':1,'name':'fire'},{'id':2,'name':'person'}]})
p.dump('manifest.json',{'seed':args.seed,'gpu':args.gpu,'uuid':uuid,'weights':weights,'sources':source_maps,'regions':regions_audit,'grid_shapes':grid_shapes,'check':args.check})
p.log('COMPLETED',OUT)
