"""Frozen diagnostics of actual P4 and P3+P4 layouts using the prior temporal19 protocol."""
import os, sys, argparse, hashlib, json, csv, subprocess, contextlib, io
from collections import defaultdict
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path('/home/huangxinxin/undergraduate-github')
sys.path.insert(0, str(ROOT))
from tools.ratio2_complement_runtime import configure_cuda_visibility, check_cuda_visibility
parser=argparse.ArgumentParser()
parser.add_argument('--check', action='store_true')
parser.add_argument('--output', required=True)
parser.add_argument('--gpu', type=int, required=True)
parser.add_argument('--groups', nargs='+', choices=['four','three_four'], required=True)
args=parser.parse_args()
UUID=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
configure_cuda_visibility(UUID, True, cpu=False)
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou
from tools.ratio2_ab_small_fire import coco_tools
COCO, COCOeval = coco_tools()

torch.set_num_threads(2)
check_cuda_visibility(UUID, torch.cuda.device_count())
device=torch.device('cuda:0')
RUN=ROOT/'runs/detect'
OUT=Path(args.output).resolve()
OUT.mkdir(parents=True, exist_ok=False)
GROUPS={group: {'four':'temporal19_cross_p4_20261220/four','three_four':'temporal19_cross_p34_20261220/three_four'}[group] for group in args.groups}
TASKS={'fire_background':(0,2),'person_background':(1,2),'fire_person':(0,1)}
names={0:'fire',1:'person',2:'unannotated_background'}
def log(*x): print(datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), *x, flush=True)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(name,obj): (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def table(name,rows):
    if rows:
        with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def rank(s): return hashlib.sha256(s.encode()).digest()
def area_bin(area):
    return 'tiny' if area<256 else 'small' if area<1024 else 'medium' if area<9216 else 'large'
def samples(data):
    result={}
    for split in ('train','val','test'):
        lines=[s for s in Path(data[split]).read_text().splitlines() if s.strip()]
        bins=defaultdict(list)
        for s in lines: bins[Path(s).stem.split('_frame_')[0]].append(s)
        quota=3 if args.check else {'train':80,'val':40,'test':100000}[split]
        chosen={s for v,ls in bins.items() for s in sorted(ls,key=lambda s:rank('single/'+split+'/'+s))[:quota]}
        path=OUT/(split+'.txt');path.write_text('\n'.join(s for s in lines if s in chosen)+'\n')
        result[split]=(path,len(chosen))
    return result

def backgrounds(boxes,key):
    rng=np.random.default_rng(int.from_bytes(rank(key)[:8],'little'))
    bases=boxes if len(boxes) else [[270,180,290,210],[350,260,370,280]]
    selected=[]
    for box in bases:
        x1,y1,x2,y2=map(float,box)
        w,h=min(x2-x1,80),min(y2-y1,80)
        if min(w,h)<=0: continue
        for k in range(60):
            radius=rng.uniform(1.4,3.2) if k<40 else rng.uniform(3.2,6)
            angle=rng.uniform(0,2*np.pi)
            x=np.clip((x1+x2)/2+np.cos(angle)*max(w,10)*radius-w/2,0,640-w)
            y=np.clip((y1+y2)/2+np.sin(angle)*max(h,10)*radius-h/2,0,480-h)
            b=[float(x),float(y),float(x+w),float(y+h)]
            if any(min(b[2],q[2])>max(b[0],q[0]) and min(b[3],q[3])>max(b[1],q[1]) for q in [*boxes,*selected]):continue
            selected.append(b);break
    return selected

def validator_for(data,path,batch):
    v=DetectionValidator(save_dir=OUT,args={'split':'test','imgsz':[480,640],'batch':batch,'workers':0,'half':False,'conf':.001,'iou':.7,'max_det':300,'rect':True,'plots':False})
    v.device,v.training,v.stride=device,False,32
    v.data={**data,'test':str(path),'cache_dir':str(OUT/'cache')}
    dl=v.get_dataloader(str(path),batch);v.dataloader=dl
    return v,dl

def write_probe(data,labels,rows,mode,layer):
    # PCA and centering fit TRAIN only; equal capacity across layers/modalities.
    Xsrc=np.asarray(data['train'],dtype=np.float64); mu=Xsrc.mean(0); sd=Xsrc.std(0).clip(1e-6)
    Z=(Xsrc-mu)/sd
    q=min(16,Z.shape[1],Z.shape[0]-1)
    _,vec=np.linalg.eigh(Z.T@Z/max(1,len(Z))); proj=vec[:,-q:]
    transformed={s:((np.asarray(x,dtype=np.float64)-mu)/sd)@proj for s,x in data.items()}
    tscale=transformed['train'].std(0).clip(1e-6)
    transformed={s:x/tscale for s,x in transformed.items()}
    def ba(pred,y):return float(np.mean([(pred[y==c]==c).mean() for c in (0,1)]))
    for task,(positive,negative) in TASKS.items():
        selection={s:np.isin(y,(positive,negative)) for s,y in labels.items()}
        y={s:(labels[s][selection[s]]==positive).astype(int) for s in labels}
        X={s:np.pad(transformed[s][selection[s]],((0,0),(0,1)),constant_values=1) for s in labels}
        if any(len(np.unique(z))!=2 for z in y.values()):continue
        w=np.where(y['train']==1,.5/max(1,(y['train']==1).sum()),.5/max(1,(y['train']==0).sum()))
        gram=X['train'].T@(w[:,None]*X['train']); rhs=X['train'].T@(w*y['train'])
        fits=[]
        for alpha in (.001,.01,.1,1.):
            reg=np.eye(gram.shape[0])*alpha;reg[-1,-1]=0
            beta=np.linalg.solve(gram+reg,rhs)
            fits.append((ba((X['val']@beta>=.5).astype(int),y['val']),alpha,beta))
        val,alpha,beta=max(fits,key=lambda z:z[0])
        pred=(X['test']@beta>=.5).astype(int)
        row={'modality':mode,'layer':layer,'task':task,'dimensions':q,'train_n':len(y['train']),'val_n':len(y['val']),'test_n':len(pred),'alpha':alpha,'val_ba':val,'test_ba':ba(pred,y['test']),'positive_recall':float((pred[y['test']==1]==1).mean()),'negative_recall':float((pred[y['test']==0]==0).mean())}
        rows.append(row)

def actual_hit(pred,boxes,cls):
    hit=np.zeros(len(boxes),bool); fp=Counter()
    if len(pred)==0:return hit,fp
    for p in pred[pred[:,4]>=.25][np.argsort(-pred[pred[:,4]>=.25,4])]:
        c=int(p[5]); ids=np.flatnonzero((cls==c)&~hit)
        if len(ids):
            ious=box_iou(torch.tensor(p[:4],dtype=torch.float32).reshape(1,4),torch.tensor(boxes[ids],dtype=torch.float32)).numpy()[0]
            i=int(np.argmax(ious))
            if ious[i]>=.5:hit[ids[i]]=True;continue
        fp[c]+=1
    return hit,fp
from collections import Counter

def eval_coco(images,annotations,predictions):
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO();gt.dataset={'images':images,'annotations':annotations,'categories':[{'id':1,'name':'fire'},{'id':2,'name':'person'}],'info':{},'licenses':[]};gt.createIndex()
        dt=gt.loadRes(predictions)
        ev=COCOeval(gt,dt,'bbox');ev.params.areaRng=[[0,1e10],[0,256],[256,1024],[1024,9216],[9216,1e10]]
        ev.params.areaRngLbl=['all','tiny','small','medium','large'];ev.evaluate();ev.accumulate()
    rows=[]
    for v in ('all','tiny','small','medium','large'):
        for c in (0,1):
            p=ev.eval['precision'][:,:,c,ev.params.areaRngLbl.index(v),-1]
            vals=p[p>=0]
            rows.append({'class':names[c],'area':v,'n':sum((r['category_id']==c+1 and (v=='all' or area_bin(r['area'])==v)) for r in annotations),'AP':float(vals.mean()) if len(vals) else None,'AP50':float(p[0][p[0]>=0].mean()) if (p[0]>=0).any() else None,'AP75':float(p[5][p[5]>=0].mean()) if (p[5]>=0).any() else None})
    return rows

def extract(mode,data,selections):
    pt=RUN/GROUPS[mode]/'weights/best.pt'
    model=YOLO(str(pt)).model.float().eval().to(device)
    model.fuse(verbose=False)
    layers={}
    ir_scale=1 if model.yaml.get('upsample_ir_input') else 2
    for p,i in zip(range(1,6),(0,2,4,6,8)):
        if p>=2:
            layers[f'RGBBackbone_P{p}']=(model.backbone_rgb[i],p,1)
        if i<len(model.backbone_ir):
            layers[f'IRBackbone_P{p}']=(model.backbone_ir[i],p,ir_scale)
    fusion_sources={}
    for p in range(2,6):
        module=model.fusion_convs[f'p{p}']
        fusion_sources[f'P{p}']=getattr(module,'ir_stage',f'p{p}').upper()
        layers[f'Fused_P{p}']=(module,p,1)
        # Measure the exact IR tensor concatenated with RGB, after any learned projection.
        layers[f'AlignedIR_P{p}']=(getattr(module,'ir_project',None),p,1)
    for p,i in zip(range(2,6),(18,21,24,27)):
        layers[f'Neck_P{p}']=(model.model[i],p,1)
    head=model.model[-1]
    for p,i in zip(range(2,6),range(4)):
        layers[f'HeadCls_P{p}']=(head.cv3[i][-2],p,1)
        layers[f'HeadBox_P{p}']=(head.cv2[i][-2],p,1)
    capture={}
    handles=[]
    for key,(module,p,scale) in layers.items():
        if module is None:
            handles.append(model.fusion_convs[f'p{p}'].register_forward_pre_hook(lambda m,x,k=key:capture.__setitem__(k,x[1].detach())))
        else:
            handles.append(module.register_forward_hook(lambda m,x,y,k=key:capture.__setitem__(k,y.detach())))
    all_features={};all_labels={};all_regions={};probe=[];stats=[];det=[];fps=[];pred_json=[];gt_anns=[];gt_images=[];shapes={}
    audited=json.loads((RUN/GROUPS[mode]/'layout_best.json').read_text())
    assert audited['forward_verified'] and fusion_sources=={p.upper():v.upper() for p,v in audited['actual_sources'].items()}, (mode,fusion_sources,audited)
    log(mode,'fusion sources',fusion_sources)
    dump(mode+'_fusion_sources.json',fusion_sources)
    for split,(path,count) in selections.items():
        v,loader=validator_for(data,path,8)
        if split=='test':v.init_metrics(model)
        feat_by_layer=defaultdict(list); labels=[]; metadata=[]; seen=0
        for batch in loader:
            batch=v.preprocess(batch)
            capture.clear()
            with torch.inference_mode():
                output=model(batch['img'])
                if set(capture)!=set(layers):raise RuntimeError('missing hook')
                if not shapes:shapes={k:list(x.shape[1:]) for k,x in capture.items()}
                predicted=v.postprocess(output[0].clone()) if split=='test' else None
                if split=='test':v.update_metrics(predicted,batch)
                local=[]
                for j,key in enumerate(batch['im_file']):
                    prepared=v._prepare_batch(j,batch)
                    if tuple(prepared['ori_shape'])!=(480,640):raise RuntimeError('unexpected original geometry')
                    boxes=prepared['bbox'].cpu().numpy()
                    cls=prepared['cls'].cpu().numpy().astype(int)
                    video=Path(key).stem.split('_frame_')[0]
                    bg=backgrounds(boxes,key)
                    rois=np.asarray([*boxes,*bg],dtype=np.float32).reshape(-1,4)
                    local.append(rois); labels.extend([*cls,*([2]*len(bg))])
                    metadata.extend({'frame':key,'id':k if k<len(boxes) else k-len(boxes),'class':names[int(c)],'video':video,'area':float((box[2]-box[0])*(box[3]-box[1]))} for k,(box,c) in enumerate(zip(rois,[*cls,*([2]*len(bg))])))
                    if split=='test':
                        pred=v._prepare_pred(predicted[j],prepared).cpu().numpy()
                        hit,fp=actual_hit(pred,boxes,cls)
                        imgid=seen+j+1
                        gt_images.append({'id':imgid,'width':640,'height':480,'file_name':key})
                        raw=output[0][j].T
                        rawb=ops.xywh2xyxy(raw[:,:4])
                        rawb=ops.scale_boxes(prepared['imgsz'],rawb,prepared['ori_shape'],ratio_pad=prepared['ratio_pad'])
                        iou=box_iou(torch.as_tensor(boxes,device=device),rawb) if len(boxes) else None
                        for k,(box,c) in enumerate(zip(boxes,cls)):
                            w,h=float(box[2]-box[0]),float(box[3]-box[1]);area=w*h
                            qualified=iou[k]>=.5
                            score=float(raw[qualified,4+int(c)].max()) if qualified.any() else 0.
                            idx=int(torch.where(qualified,raw[:,4+int(c)],-1.).argmax()) if qualified.any() else -1
                            ends=np.cumsum([x.shape[-2]*x.shape[-1] for x in output[1]])
                            raw_stage=f'P{2+int(np.searchsorted(ends,idx,side="right"))}' if idx>=0 else ''
                            det.append({'frame':key,'target':k,'class':names[c],'video':video,'area':area,'size':area_bin(area),'short_edge':min(w,h),'hit':bool(hit[k]),'max_raw_iou':float(iou[k].max()),'qualified_score':score,'best_raw_stage':raw_stage})
                            gt_anns.append({'id':len(gt_anns)+1,'image_id':imgid,'category_id':int(c)+1,'bbox':[float(box[0]),float(box[1]),w,h],'area':area,'iscrowd':0})
                        for x1,y1,x2,y2,sc,c in pred:
                            pred_json.append({'image_id':imgid,'category_id':int(c)+1,'bbox':[float(x1),float(y1),float(x2-x1),float(y2-y1)],'score':float(sc)})
                        for c in (0,1):fps.append({'frame':key,'class':names[c],'video':video,'fp':fp[c]})
                n=max(map(len,local)); frac=(torch.arange(5,device=device)+.5)/5
                physical=torch.zeros((len(local),n,25,2),device=device)
                for j,boxes in enumerate(local):
                    b=torch.as_tensor(boxes,device=device)
                    xs=b[:,0,None]+(b[:,2]-b[:,0])[:,None]*frac
                    ys=b[:,1,None]+(b[:,3]-b[:,1])[:,None]*frac
                    physical[j,:len(b)]=torch.stack((xs[:,None,:].expand(-1,5,-1),ys[:,:,None].expand(-1,-1,5)),dim=-1).reshape(-1,25,2)
                pooled_regions={}
                for layer,feature in capture.items():
                    _,p,scale=layers[layer]; step=2**p*scale
                    grid=((physical-.5*scale)/step+.5)*physical.new_tensor([2/feature.shape[-1],2/feature.shape[-2]])-1
                    region=F.grid_sample(feature.float(),grid,padding_mode='border',align_corners=False)
                    pooled=region.mean(-1)
                    pooled_regions[layer]=torch.cat([pooled[j,:,:len(x)].T for j,x in enumerate(local)]).cpu().numpy()
                    feat_by_layer[layer].append(pooled_regions[layer])
                    if split=='test':
                        z=region.reshape(region.shape[0],region.shape[1],n,5,5)
                        rms=z.square().mean((1,3,4)).sqrt()
                        frame_rms=feature.float().square().mean((1,2,3)).sqrt().clamp_min(1e-8)
                        relative=rms/frame_rms[:,None]
                        spatial=(z.var(dim=(3,4),unbiased=False).mean(1).sqrt()/rms.clamp_min(1e-8))
                        rels=torch.cat([relative[j,:len(x)] for j,x in enumerate(local)]).cpu().numpy()
                        spats=torch.cat([spatial[j,:len(x)] for j,x in enumerate(local)]).cpu().numpy()
                        for item,a,b in zip(metadata[-sum(map(len,local)):],rels,spats):
                            stats.append({'layer':layer,'class':item['class'],'frame':item['frame'],'video':item['video'],'area':item['area'],'relative_rms':float(a),'relative_spatial_variation':float(b)})
                for p in range(2,6):
                    feat_by_layer[f'Joint_P{p}'].append(np.concatenate((pooled_regions[f'RGBBackbone_P{p}'],pooled_regions[f'AlignedIR_P{p}']),axis=1))
            seen+=len(local)
            if seen%200==0: log(mode,split,seen,count)
        if seen!=count:raise RuntimeError(f'{mode} {split} {seen}/{count}')
        all_features[split]={k:np.concatenate(x) for k,x in feat_by_layer.items()}
        all_labels[split]=np.asarray(labels); all_regions[split]=metadata
        if split=='test':
            metrics={k:float(value) for k,value in v.get_stats().items()}
            dump(mode+'_ultralytics.json',metrics)
            log(mode,'TEST metrics',metrics)
        log(mode,split,'complete',seen,len(labels))
    for h in handles:h.remove()
    table(mode+'_detections.csv',det);table(mode+'_fp.csv',fps);table(mode+'_spatial.csv',stats)
    dump(mode+'_shapes.json',shapes); dump(mode+'_pred.json',pred_json)
    if not args.check:table(mode+'_coco_size.csv',eval_coco(gt_images,gt_anns,pred_json))
    for layer in all_features['train']:write_probe({s:all_features[s][layer] for s in all_features},all_labels,probe,mode,layer)
    table(mode+'_probe.csv',probe)
    # Regions IDs align precisely across modes; concise signature avoids writing huge feature arrays.
    dump(mode+'_regions.json',{s:{'n':len(r),'counts':dict(Counter(a['class'] for a in r)),'signature':hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()} for s,r in all_regions.items()})
    del model
    torch.cuda.empty_cache()
    return sha(pt)

data={k:yaml.safe_load((RUN/v/'args.yaml').read_text())['data'] for k,v in GROUPS.items()}
reference=yaml.safe_load((ROOT/'runs/detect/temporal19_20261215_223002_WyTgo4x7/temporal_feature_up/args.yaml').read_text())['data']
assert all(sha(reference[s])==sha(data[m][s]) for m in GROUPS for s in ('train','val','test'))
selections=samples(reference)
log('PID',os.getpid(),'GPU',args.gpu,UUID,'selections',{s:n for s,(p,n) in selections.items()})
weights={m:extract(m,data[m],selections) for m in GROUPS}
manifest={'weights':weights,'source_sha256':sha(__file__),'data':{s:sha(reference[s]) for s in ('train','val','test')},'selected':{s:n for s,(p,n) in selections.items()},'gpu':UUID,'pid':os.getpid(),'check':args.check}
dump('manifest.json',manifest)
log('COMPLETED',OUT)

