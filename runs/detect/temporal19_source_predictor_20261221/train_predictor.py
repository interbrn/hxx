"""Calibrate four P3/P4 source routes under the same frozen temporal19 C detector."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/home/huangxinxin/undergraduate-github')
RUNS = ROOT/'runs/detect'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RUNS/'temporal19_downsampling_control_20261220'))
from tools.ratio2_complement_runtime import configure_cuda_visibility, check_cuda_visibility

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--name', required=True)
parser.add_argument('--check', action='store_true')
args = parser.parse_args()
uuid = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
configure_cuda_visibility(uuid, True, cpu=False)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.torch_utils import ModelEMA
import protocol as protocol

BATCH = Path(__file__).resolve().parent
OUT = BATCH/args.name
assert not OUT.exists(), f'Existing run: {OUT}'
BASE_RUN = RUNS/'temporal19_20261215_223002_WyTgo4x7/temporal_feature_up'
LATEST_RUN = RUNS/'temporal19_cross_p4_20261220/four'
BASE = BASE_RUN/'weights/best.pt'
ROUTES = {'SS':('same','same'),'XS':('cross','same'),'SX':('same','cross'),'XX':('cross','cross')}
REFERENCE = 'C_original'
SOURCES = {'p3':('p3','p2'),'p4':('p4','p3')}
LAYOUTS = {'SS':[], 'XS':['p3'], 'SX':['p4'], 'XX':['p3','p4']}


def sha(path):
    return protocol.sha(path)


def dump(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2))


def get_settings():
    latest = yaml.safe_load((LATEST_RUN/'args.yaml').read_text())
    base = yaml.safe_load((BASE_RUN/'args.yaml').read_text())
    hashes = {s:sha(latest['data'][s]) for s in ('train','val','test')}
    assert hashes == {s:sha(base['data'][s]) for s in hashes}
    assert hashes == {'train':'60349997fecdb2a4d664a21713ffe58440923b02c61e1f33f0ebf030c45eb70a',
                      'val':'0fd62eca90bdaa7e7f0cc72a4144b80ec0306727c3ddabc7ddcb5491d972ef24',
                      'test':'6a24d42cf28d13adcac70965a978ee7ffb2a3928659beb12da976f463a31cf5e'}
    settings = ('epochs','batch','imgsz','nbs','workers','seed','deterministic','optimizer','lr0','lrf','momentum',
                'weight_decay','warmup_epochs','warmup_momentum','warmup_bias_lr','box','cls','dfl','cos_lr','amp',
                'patience','close_mosaic','degrees','translate','scale','shear','perspective','flipud','fliplr',
                'hsv_h','hsv_s','hsv_v','bgr','mosaic','mixup','copy_paste','copy_paste_mode','auto_augment','erasing',
                'crop_fraction','rect','cache','multi_scale','fraction','save','save_best','save_period','val','val_period',
                'iou','max_det','half')
    overrides = {k:latest[k] for k in settings}
    assert overrides['epochs']==100 and overrides['batch']==16 and overrides['close_mosaic']==10
    data = dict(latest['data'])
    data['cache_dir'] = str(OUT/'cache')
    overrides.update(model=str(BASE),data=data,pretrained=False,device='',project=str(BATCH),name=args.name,
                     exist_ok=False,plots=False,resume=False)
    return overrides,hashes


class RouteStudy(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.base.use_aux_head = False
        self.base.aux_loss_weight = 0.0
        self.base._aux_rgb = self.base._aux_ir = None
        self.base.criterion = None
        assert self.base.resolution_ratio==2 and not self.base.yaml.get('upsample_ir_input')
        assert all(type(self.base.fusion_convs[f'p{i}']).__name__=='DirectConcatFusion' for i in range(2,6))
        self.adapters = nn.ModuleDict()
        self.spec = {}
        for dest,(same,cross) in SOURCES.items():
            channels = self.base._get_layer_out_channels(self.base.backbone_ir[self.base.FUSION_LAYER_INDICES[same]])
            smaller = self.base._get_layer_out_channels(self.base.backbone_ir[self.base.FUSION_LAYER_INDICES[cross]])
            assert channels==2*smaller
            same_adapter = nn.Conv2d(channels,channels,1,groups=2,bias=False)
            nn.init.dirac_(same_adapter.weight,groups=2)
            cross_adapter = nn.Conv2d(smaller,channels,1,bias=False)
            self.adapters[dest+'_same'] = same_adapter
            self.adapters[dest+'_cross'] = cross_adapter
            assert same_adapter.weight.numel()==cross_adapter.weight.numel()
            self.spec[dest] = {'same_source':same,'cross_source':cross,'same_channels':channels,
                               'cross_channels':smaller,'output_channels':channels,'same_groups':2,
                               'cross_groups':1,'params_per_adapter':same_adapter.weight.numel()}

    def training_mode(self, enabled):
        self.base.eval()
        self.base.model[-1].training = enabled  # raw logits for the original loss; its BN submodules stay frozen/eval.
        self.adapters.train(enabled)

    def from_images(self,img):
        with torch.no_grad():
            assert img.ndim==4 and img.shape[1]==6
            rgb, ir = img[:,3:], F.interpolate(img[:,:3],scale_factor=.5,mode='area')
            return self.base._forward_both_backbones(rgb,ir)

    def forward_route(self, features, route, adapters=None, return_sources=False):
        rgb,ir = features
        adapters = self.adapters if adapters is None else adapters
        choices = dict(zip(SOURCES,ROUTES[route])) if route!=REFERENCE else {}
        fused, records = {}, {}
        for dest in self.base.FUSION_LAYER_INDICES:
            choice = choices.get(dest)
            source = SOURCES[dest][int(choice=='cross')] if choice is not None else dest
            r,x = rgb[dest],ir[source]
            native = tuple(x.shape[1:])
            if choice=='cross':
                assert x.shape[-2:]==r.shape[-2:]
            elif x.shape[-2:]!=r.shape[-2:]:
                x = F.interpolate(x,size=r.shape[-2:],mode='bilinear',align_corners=False)
            if choice is not None:
                x = adapters[dest+'_'+choice](x)
            assert x.shape==r.shape,(dest,source,x.shape,r.shape)
            records[dest] = {'ir_source':source,'native_shape':native,'aligned_shape':tuple(x.shape[1:]),
                             'rgb_shape':tuple(r.shape[1:])}
            fused[dest] = self.base.fusion_convs[dest](r,x)
        y = [None]*(max(self.base.FUSION_LAYER_INDICES.values())+1)
        for dest,idx in self.base.FUSION_LAYER_INDICES.items(): y[idx]=fused[dest]
        x = fused['p5']
        for m in self.base.head:
            if m.f!=-1:
                x = y[m.f] if isinstance(m.f,int) else [x if j==-1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.base.save else None)
        return (x,records) if return_sources else x


def state_hash(model):
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_rows(path, rows):
    if rows:
        pd.DataFrame(rows).to_csv(path,index=False,encoding='utf-8-sig')


def append_rows(path, rows):
    if not rows: return
    exists=path.exists()
    with path.open('a',newline='',encoding='utf-8' if exists else 'utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        if not exists: writer.writeheader()
        writer.writerows(rows)


def value(metrics):
    return float(metrics['metrics/mAP50-95(B)'])


def make_validator(trainer, split, path):
    d=DetectionValidator(save_dir=OUT,args={'split':split,'imgsz':[480,640],'batch':1,'workers':0,
        'half':False,'conf':.001,'iou':.7,'max_det':300,'rect':True,'plots':False,'save_json':False})
    d.device,d.training,d.stride=trainer.device,False,32
    d.data={**trainer.data,split:str(path)}
    d.init_metrics(trainer.model)
    return d


@torch.inference_mode()
def evaluate(study, trainer, loader, route_names, adapters, split='val', limit=None, detailed=False):
    study.training_mode(False)
    path=trainer.data[split]
    validators={route:make_validator(trainer,split,path) for route in route_names}
    first=validators[route_names[0]]
    det=defaultdict(list); fp=defaultdict(list); preds=defaultdict(list)
    images=[]; annotations=[]; seen=0
    for batch_idx,batch in enumerate(loader):
        if limit is not None and batch_idx>=limit: break
        batch=first.preprocess(batch)
        features=study.from_images(batch['img'])
        if detailed:
            prepared=[]
            for j,frame in enumerate(batch['im_file']):
                item=first._prepare_batch(j,batch)
                assert tuple(item['ori_shape'])==(480,640)
                boxes,classes=item['bbox'].cpu().numpy(),item['cls'].cpu().numpy().astype(int)
                prepared.append((frame,item,boxes,classes))
                imgid=seen+j+1
                images.append({'id':imgid,'width':640,'height':480,'file_name':frame})
                for b,c in zip(boxes,classes):
                    w,h=float(b[2]-b[0]),float(b[3]-b[1])
                    annotations.append({'id':len(annotations)+1,'image_id':imgid,'category_id':int(c)+1,'bbox':[float(b[0]),float(b[1]),w,h],'area':w*h,'iscrowd':0})
        for route,v in validators.items():
            output=study.forward_route(features,route,adapters)
            post=v.postprocess(output[0].clone())
            v.update_metrics(post,batch)
            if detailed:
                ends=np.cumsum([x.shape[-2]*x.shape[-1] for x in output[1]])
                for j,(frame,item,boxes,classes) in enumerate(prepared):
                    raw=output[0][j].T
                    rawb=ops.scale_boxes(item['imgsz'],ops.xywh2xyxy(raw[:,:4]),item['ori_shape'],ratio_pad=item['ratio_pad'])
                    iou=box_iou(torch.as_tensor(boxes,device=trainer.device),rawb) if len(boxes) else None
                    kept=v._prepare_pred(post[j],item).cpu().numpy()
                    hits, false=protocol.actual_hit(kept,boxes,classes)
                    for k,(box,c) in enumerate(zip(boxes,classes)):
                        w,h=float(box[2]-box[0]),float(box[3]-box[1]); area=w*h
                        qual=iou[k]>=.5
                        score=float(raw[qual,4+int(c)].max()) if qual.any() else 0.
                        idx=int(torch.where(qual,raw[:,4+int(c)],-1.).argmax()) if qual.any() else -1
                        det[route].append({'frame':frame,'target':k,'class':protocol.names[int(c)],'video':Path(frame).stem.split('_frame_')[0],
                            'area':area,'size':protocol.area_bin(area),'hit':bool(hits[k]),'max_raw_iou':float(iou[k].max()),
                            'qualified_score':score,'best_raw_stage':f'P{2+int(np.searchsorted(ends,idx,side="right"))}' if idx>=0 else ''})
                    for c in (0,1): fp[route].append({'frame':frame,'class':protocol.names[c],'fp':false[c]})
                    for x1,y1,x2,y2,s,c in kept:
                        preds[route].append({'image_id':seen+j+1,'category_id':int(c)+1,'bbox':[float(x1),float(y1),float(x2-x1),float(y2-y1)],'score':float(s)})
        seen+=len(batch['im_file'])
        if detailed and seen%200==0: protocol.log(split,'detailed',seen)
    if limit is None:
        count=len(Path(path).read_text().splitlines())
        assert seen==count,(split,seen,count)
    metrics={r:{k:float(v) for k,v in validator.get_stats().items()} for r,validator in validators.items()}
    if detailed:
        dest=OUT/split
        dest.mkdir(exist_ok=False)
        rows=[]
        for r in route_names:
            save_rows(dest/(r+'_detections.csv'),det[r]); save_rows(dest/(r+'_fp.csv'),fp[r])
            metrics_coco=protocol.eval_coco(images,annotations,preds[r])
            rows.extend(dict(route=r,**row) for row in metrics_coco)
            dump(dest/(r+'_predictions.json'),preds[r])
        save_rows(dest/'coco_size.csv',rows)
        dump(dest/'ground_truth.json',{'images':images,'annotations':annotations})
        dump(dest/'ultralytics.json',metrics)
        dump(dest/'counts.json',{'images':seen,'targets':len(annotations),'split_sha256':sha(path),'batch':1})
        return metrics, pd.DataFrame(rows)
    return metrics


def verify_forward(study,device):
    study.training_mode(False)
    shape=(1,6,480,640)
    img=torch.rand(shape,device=device)
    with torch.inference_mode():
        original=study.base(img)[0]
        features=study.from_images(img)
        same,ref_sources=study.forward_route(features,REFERENCE,return_sources=True)
        adapted,ss_sources=study.forward_route(features,'SS',return_sources=True)
        error=float((same[0]-original).abs().max())
        identity_error=float((adapted[0]-original).abs().max())
        assert error<1e-5 and identity_error<1e-5,(error,identity_error)
        records={REFERENCE:ref_sources,'SS':ss_sources}
        for route in ('XS','SX','XX'):
            result,sources=study.forward_route(features,route,return_sources=True)
            assert result[0].shape==original.shape and torch.isfinite(result[0]).all()
            records[route]=sources
    return {'original_replay_error':error,'identity_same_replay_error':identity_error,'routes':records,'adapters':study.spec}


def atomic_checkpoint(path, payload):
    temp=path.with_suffix('.tmp')
    torch.save(payload,temp)
    os.replace(temp,path)


def main():
    check_cuda_visibility(uuid,torch.cuda.device_count())
    overrides,hashes=get_settings()
    trainer=DetectionTrainer(overrides=overrides)
    assert trainer.save_dir.resolve()==OUT.resolve()
    torch.set_num_threads(2)
    base=YOLO(str(BASE)).model.float().eval().to(trainer.device)
    base.fuse(verbose=False)
    base.args=trainer.args
    study=RouteStudy(base).to(trainer.device)
    trainer.model=study.base
    base_hash=state_hash(study.base)
    layout=verify_forward(study,trainer.device)
    dump(OUT/'layout_preflight.json',layout)
    protocol.log('GPU physical 0',uuid,'PID',os.getpid(),'layouts',LAYOUTS,'trainable adapter params',sum(x.numel() for x in study.adapters.parameters()))
    protocol.log('verified original C and identity same route',layout['original_replay_error'],layout['identity_same_replay_error'])
    trainer.train_loader=trainer.get_dataloader(trainer.trainset,batch_size=16,rank=-1,mode='train')
    val_loader=trainer.get_dataloader(trainer.testset,batch_size=32,rank=-1,mode='val')
    nb=len(trainer.train_loader)
    assert len(trainer.train_loader.dataset)==6518 and len(val_loader.dataset)==2799 and nb==408
    dump(OUT/'manifest.json',{'physical_gpu':0,'gpu_uuid':uuid,'base_checkpoint':str(BASE),'base_sha256':sha(BASE),
        'base_state_sha256':base_hash,'data_sha256':hashes,'latest_args':str(LATEST_RUN/'args.yaml'),
        'routes':LAYOUTS,'adapter_form':'1x1 bias-free; same grouped 2 identity init; cross dense 32/64 in; equal trainable parameters per position',
        'frozen':'all C parameters and BN buffers; original detection loss; raw head training flag only',
        'training_route_schedule':'balanced one route per augmented batch; rotate start each epoch',
        'selection':'single shared checkpoint selected by mean four-route VAL Ultralytics mAP50-95; final COCO ranking VAL before TEST',
        'test_policy':'current TEST previously explored; after VAL ranking only retrospective comparison on this batch', 'check':args.check})
    decay=trainer.args.weight_decay*trainer.args.batch*max(round(trainer.args.nbs/trainer.args.batch),1)/trainer.args.nbs
    trainer.optimizer=trainer.build_optimizer(study.adapters,name=trainer.args.optimizer,lr=trainer.args.lr0,momentum=trainer.args.momentum,decay=decay,
        iterations=math.ceil(len(trainer.train_loader.dataset)/trainer.args.nbs)*trainer.epochs)
    trainer._setup_scheduler()
    trainer.scheduler.last_epoch=-1
    optimizer=trainer.optimizer
    ema=ModelEMA(study.adapters)
    scaler=torch.amp.GradScaler('cuda',enabled=trainer.args.amp)
    optimizer.zero_grad(set_to_none=True)
    nw=max(round(trainer.args.warmup_epochs*nb),100)
    accumulate=max(round(trainer.args.nbs/trainer.args.batch),1)
    last_opt=-1; best=-1.; baseline_state={k:v.detach().cpu().clone() for k,v in study.base.state_dict().items()}
    actual_epochs=1 if args.check else trainer.epochs
    routes=list(ROUTES)
    if not args.check:
        reference=evaluate(study,trainer,val_loader,[REFERENCE],ema.ema)
        dump(OUT/'C_original_val.json',reference)
    for epoch in range(actual_epochs):
        begin=time.monotonic(); trainer.epoch=epoch
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); trainer.scheduler.step()
        if epoch==trainer.epochs-trainer.args.close_mosaic:
            trainer._close_dataloader_mosaic(); trainer.train_loader.reset()
        study.training_mode(True)
        seen_routes=Counter(); loss_total=np.zeros(5)
        pbar=tqdm(enumerate(trainer.train_loader),total=16 if args.check else nb,desc=f'{epoch+1}/{trainer.epochs}')
        used=0
        finite_gradients=Counter()
        for i,batch in pbar:
            if args.check and i>=16: break
            ni=i+nb*epoch
            if ni<=nw:
                accumulate=max(1,int(np.interp(ni,[0,nw],[1,trainer.args.nbs/trainer.args.batch]).round()))
                for group in optimizer.param_groups:
                    group['lr']=float(np.interp(ni,[0,nw],[trainer.args.warmup_bias_lr if group.get('warmup_bias',False) else 0.,group['initial_lr']*trainer.lf(epoch)]))
                    if 'momentum' in group: group['momentum']=float(np.interp(ni,[0,nw],[trainer.args.warmup_momentum,trainer.args.momentum]))
            route=routes[(i+epoch)%4]
            seen_routes[route]+=1
            batch=trainer.preprocess_batch(batch)
            with torch.autocast('cuda',enabled=trainer.args.amp):
                features=study.from_images(batch['img'])
                pred=study.forward_route(features,route)
                loss,items=study.base.loss(batch,preds=pred)
            assert torch.isfinite(loss), (epoch,i,route)
            scaler.scale(loss).backward()
            if i<16 or args.check:
                assert not any(p.grad is not None for p in study.base.parameters())
                for dest,choice in zip(SOURCES,ROUTES[route]):
                    g=study.adapters[dest+'_'+choice].weight.grad
                    assert g is not None,(dest,choice,route,'disconnected gradient')
                    finite=bool(torch.isfinite(g).all())
                    nonzero=bool(torch.any(g!=0))
                    if finite and nonzero:
                        finite_gradients[dest+'_'+choice]+=1
                    if args.check:
                        protocol.log('GRADIENT',route,dest,choice,'finite',finite,'nonzero',nonzero,'scale',scaler.get_scale())
            if ni-last_opt>=accumulate:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(study.adapters.parameters(),10.)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                ema.update(study.adapters); last_opt=ni
            used+=1; loss_total+=items.detach().cpu().numpy()
            pbar.set_description(f'{epoch+1}/{trainer.epochs} {route} box {loss_total[0]/used:.4f} cls {loss_total[1]/used:.4f} dfl {loss_total[2]/used:.4f}')
        pbar.close()
        assert set(finite_gradients)==set(study.adapters.keys()),('missing finite adapter gradient',finite_gradients)
        if not args.check: assert set(seen_routes.values())=={102},seen_routes
        assert state_hash(study.base)==base_hash,'frozen C state changed'
        protocol.log('VAL',epoch+1,'routes',dict(seen_routes))
        val=evaluate(study,trainer,val_loader,routes,ema.ema,limit=2 if args.check else None)
        avg=float(np.mean([value(val[r]) for r in routes])); seconds=time.monotonic()-begin
        append_rows(OUT/'route_val.csv',[{'epoch':epoch+1,'route':r,**val[r]} for r in routes])
        append_rows(OUT/'results.csv',[{'epoch':epoch+1,'seconds':seconds,'mean_VAL_AP':avg,'box_loss':loss_total[0]/used,'cls_loss':loss_total[1]/used,'dfl_loss':loss_total[2]/used,
                                        **{r+'_VAL_AP':value(val[r]) for r in routes},**{r+'_batches':seen_routes[r] for r in routes}}])
        checkpoint={'epoch':epoch,'base_checkpoint':str(BASE),'base_sha256':sha(BASE),'base_state':baseline_state,'base_yaml':study.base.yaml,
                    'adapters':study.adapters.state_dict(),'ema_adapters':ema.ema.state_dict(),'ema_updates':ema.updates,
                    'optimizer':optimizer.state_dict(),'scheduler':trainer.scheduler.state_dict(),'scaler':scaler.state_dict(),
                    'validation':val,'mean_val_AP':avg,'routes':LAYOUTS,'config':overrides,'layout':layout}
        epoch_path=OUT/'weights'/f'epoch{epoch}.pt'
        atomic_checkpoint(epoch_path,checkpoint); shutil.copyfile(epoch_path,OUT/'weights/last.pt')
        if avg>best:
            best=avg; shutil.copyfile(epoch_path,OUT/'weights/best.pt')
        protocol.log('EPOCH_COMPLETE',epoch+1,trainer.epochs,'seconds',round(seconds,1),'VAL_AP', {r:round(value(val[r])*100,3) for r in routes},'mean',round(avg*100,3))
    assert len(list((OUT/'weights').glob('epoch*.pt')))==actual_epochs
    if args.check:
        dump(OUT/'check_complete.json',{'frozen_base_verified':True,'route_counts':dict(seen_routes),'finite_gradient_counts':dict(finite_gradients),'val':val,'checkpoints':1})
        return

    selected=torch.load(OUT/'weights/best.pt',map_location='cpu',weights_only=False)
    study.base.load_state_dict(selected['base_state']); ema.ema.load_state_dict(selected['ema_adapters'])
    assert state_hash(study.base)==base_hash and selected['base_sha256']==sha(BASE)
    final_routes=[REFERENCE,*routes]
    protocol.log('FINAL_VAL_COCО',selected['epoch']+1)
    final_val=trainer.get_dataloader(trainer.data['val'],batch_size=1,rank=-1,mode='val')
    _,coco_val=evaluate(study,trainer,final_val,final_routes,ema.ema,split='val',detailed=True)
    ranking=coco_val[coco_val.area=='all'].groupby('route').AP.mean().sort_values(ascending=False)
    dump(OUT/'prediction_before_test.json',{'best_shared_epoch':selected['epoch']+1,'rule':'VAL COCO AP50-95 rank; no TEST selection',
        'ranking_percent':{k:float(v*100) for k,v in ranking.items()},'prediction_layouts':LAYOUTS})
    protocol.log('FINAL_TEST_COCО','VAL prediction recorded')
    final_test=trainer.get_dataloader(trainer.data['test'],batch_size=1,rank=-1,mode='val')
    _,coco_test=evaluate(study,trainer,final_test,final_routes,ema.ema,split='test',detailed=True)
    vals=coco_val[coco_val.area=='all'].pivot(index='route',columns='class',values='AP')*100
    tests=coco_test[coco_test.area=='all'].pivot(index='route',columns='class',values='AP')*100
    rows=[{'route':r,'layout':','.join(LAYOUTS.get(r,[])) or 'same','val_AP':float(vals.loc[r].mean()),'val_fire':vals.loc[r,'fire'],
           'val_person':vals.loc[r,'person'],'test_AP':float(tests.loc[r].mean()),'test_fire':tests.loc[r,'fire'],'test_person':tests.loc[r,'person']} for r in final_routes]
    save_rows(OUT/'comparison.csv',rows)
    dump(OUT/'completed.json',{'epochs':actual_epochs,'best_shared_epoch':selected['epoch']+1,'base_state_verified':state_hash(study.base)==base_hash,
                               'VAL':2799,'TEST':1713,'weights':actual_epochs,'gpu':uuid})
    protocol.log('COMPLETE',OUT)


if __name__=='__main__':
    main()
