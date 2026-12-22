"""Shared protocol routines from temporal-cde-diagnostics-20261218/dual_cde.py."""
import hashlib, json, csv, contextlib, io
from collections import defaultdict, Counter
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import torch
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import box_iou
from tools.ratio2_ab_small_fire import coco_tools
COCO, COCOeval = coco_tools()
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


