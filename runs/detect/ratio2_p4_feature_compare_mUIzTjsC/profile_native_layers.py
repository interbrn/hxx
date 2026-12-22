"""Extract frozen native RGB P2-P5 / IR P1-P5 for information-content probes."""
import argparse,csv,hashlib,json,os,subprocess,sys
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(Path(__file__).parent)]
BASE=Path(__file__).parent
SOURCE=BASE/"cross_modal_bmobg0xv"
FRAME_SOURCE=BASE/"cross_semantic_arnzbpd2"
LEVELS={**{f"RGB_P{i}":("rgb",i,2*(i-1)) for i in range(2,6)},
        **{f"IR_P{i}":("ir",i,2*(i-1)) for i in range(1,6)}}

def log(s):
 print(datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()+" "+str(s),flush=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def state_hash(model):
 h=hashlib.sha256()
 for key,t in sorted(model.state_dict().items()):
  a=t.detach().cpu().contiguous().numpy();h.update(key.encode());h.update(a.tobytes())
 return h.hexdigest()
def save_json(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2))
def read_rows(path):
 with Path(path).open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
 for r in rows:
  for k in ("label","target_index"):r[k]=int(r[k])
  for k in ("x1","y1","x2","y2","short_edge"):r[k]=float(r[k])
  for k in ("sample","low_33","lost_fire_69"):r[k]=r[k]=="True"
 return rows
def fingerprint(r):
 return (r["rgb"],r["target_index"],r["label"],*(r[k] for k in ("x1","y1","x2","y2")))
def write_rows(p,rows):
 with Path(p).open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def physical_grid(boxes,n,device):
 import torch
 b=torch.as_tensor(boxes,device=device,dtype=torch.float32)
 frac=(torch.arange(n,device=device,dtype=torch.float32)+.5)/n
 xs=b[:,0,None]+(b[:,2]-b[:,0])[:,None]*frac
 ys=b[:,1,None]+(b[:,3]-b[:,1])[:,None]*frac
 return torch.stack((xs[:,None,:].expand(-1,n,-1),ys[:,:,None].expand(-1,-1,n)),dim=-1)
def sample_tensor(tensor,grids,original=False,level=None):
 import torch
 import torch.nn.functional as F
 lengths=[len(g) for g in grids];n=grids[0].shape[1]
 grid=tensor.new_zeros((len(grids),max(lengths),n*n,2),dtype=torch.float32)
 for i,g in enumerate(grids):
  flat=g.reshape(len(g),n*n,2)
  if original:mapped=flat*flat.new_tensor([2/640,2/480])-1
  else:
   branch,p,_=LEVELS[level];scale=1 if branch=="rgb" else 2
   origin=.5*scale;jump=scale*(2**p)
   mapped=((flat-origin)/jump+.5)*flat.new_tensor([2/tensor.shape[-1],2/tensor.shape[-2]])-1
  grid[i,:len(g)]=mapped
 values=F.grid_sample(tensor.float(),grid,padding_mode="border",align_corners=False)
 return torch.cat([values[i,:,:c].permute(1,0,2).reshape(c,tensor.shape[1],n,n) for i,c in enumerate(lengths)])
def image_targets(images,grids8,grids16):
 import cv2,numpy as np,torch
 import torch.nn.functional as F
 bands=[];descriptors=[];brightness=[]
 for i in range(len(images)):
  arr=images[i].detach().cpu().numpy();out_b=[];out_d=[];out_m=[]
  for channels,scale in ((arr[3:6],1),(arr[:3,::2,::2],2)):
   gray=np.einsum("chw,c->hw",channels,np.array([.299,.587,.114],dtype=np.float32))
   blur=[cv2.GaussianBlur(gray,(0,0),s/scale,borderType=cv2.BORDER_REFLECT_101) for s in (1,4,16)]
   b=np.stack((blur[0]-blur[1],blur[1]-blur[2]))
   dx=cv2.Sobel(blur[0],cv2.CV_32F,1,0,ksize=3)/(8*scale)
   dy=cv2.Sobel(blur[0],cv2.CV_32F,0,1,ksize=3)/(8*scale)
   def sample(a,coords):
    t=torch.from_numpy(a).to(images.device).unsqueeze(0)
    normalized=coords*coords.new_tensor([2/640,2/480])-1;n=coords.shape[1]
    v=F.grid_sample(t,normalized.reshape(1,-1,n*n,2),padding_mode="border",align_corners=False)
    return v[0].permute(1,0,2).reshape(len(coords),a.shape[0],n,n).cpu().numpy()
   out_b.append(sample(b,grids8[i]))
   full=sample(np.stack((dx,dy,b[0],b[1],gray)),grids16[i])
   mag=np.sqrt(full[:,0]**2+full[:,1]**2)
   angle=(np.arctan2(full[:,1],full[:,0])%np.pi)*8/np.pi
   hist=np.zeros((len(grids8[i]),8),np.float32)
   for k in range(8):
    d=np.abs(angle-k);d=np.minimum(d,8-d)
    hist[:,k]=(mag*np.maximum(0,1-d)).sum((1,2))
   hist/=np.maximum(hist.sum(1,keepdims=True),1e-8)
   energy=np.log(np.mean(full[:,2:4]**2,(2,3))+1e-8)
   out_d.append(np.concatenate((hist,energy),axis=1));out_m.append(full[:,4].mean((1,2)))
  bands.append(np.concatenate(out_b,axis=1));descriptors.append(np.concatenate(out_d,axis=1));brightness.append(np.stack(out_m,axis=1))
 return np.concatenate(bands),np.concatenate(descriptors),np.concatenate(brightness)
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--check",action="store_true");p.add_argument("--gpu",type=int,default=0,choices=[0])
 p.add_argument("--allow-shared-gpu",action="store_true")
 p.add_argument("--groups",nargs="+",default=["A","P2P4_cross"]);p.add_argument("--batch",type=int,default=8)
 args=p.parse_args()
 uuid=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
 from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility
 configure_cuda_visibility(uuid,args.allow_shared_gpu,cpu=False)
 import numpy as np,torch
 import evaluate_cross_layouts as e
 from evaluate_multi_cross_layouts import MISSING,loader_for
 torch.set_num_threads(2);check_cuda_visibility(uuid,torch.cuda.device_count());device=torch.device("cuda:0")
 output=Path(mkdtemp(prefix="native_profile_check_" if args.check else "native_profile_",dir=BASE))
 log(f"OUTPUT {output}; PID {os.getpid()}; GPU0 {uuid}")
 e.LAYOUTS.update(MISSING);archives=e.detector_archives()
 old_manifest=json.loads((SOURCE/"manifest.json").read_text())
 rows={s:read_rows(SOURCE/f"{s}_regions.csv") for s in ("train","val","test")}
 original_ids={s:{fingerprint(r):i for i,r in enumerate(rr)} for s,rr in rows.items()}
 if any(len(original_ids[s])!=len(rr) for s,rr in rows.items()):raise RuntimeError("Duplicate ROI fingerprint")
 frame_root=Path(archives["A"].data["path"])/archives["A"].data["rgb_dir"];frame_lists={}
 for s,rr in rows.items():
  if args.check:
   frames=defaultdict(list)
   for r in rr:frames[r["video"]].append(r["rgb"])
   chosen={sorted(set(v))[0] for v in frames.values()}
   for label in (0,1,2):
    candidates=[r["rgb"] for r in rr if r["label"]==label]
    if candidates:chosen.add(candidates[0])
   rows[s]=[r for r in rr if r["rgb"] in chosen];f=output/f"{s}_frames.txt"
   f.write_text("\n".join(sorted(str(Path(x).relative_to(frame_root).with_suffix("")) for x in chosen))+"\n")
  else:
   f=FRAME_SOURCE/f"{s}_frames.txt"
   if sha(f)!=old_manifest["sample_lists_sha256"][s]:raise RuntimeError("Frame selection hash changed")
  frame_lists[s]=f;write_rows(output/f"{s}_regions.csv",rows[s])
 manifest=dict(smoke_test=args.check,gpu_uuid=uuid,pid=os.getpid(),groups=args.groups,
  git_sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),source_script_sha256=sha(__file__),
  source=str(SOURCE),weights={},shapes={},checks={},sample_lists_sha256={s:sha(f) for s,f in frame_lists.items()},
  rows={s:len(rr) for s,rr in rows.items()},levels=LEVELS,
  coordinate_rule="RF centre .5 in branch input; IR area x2 origin1 in RGB pixels; jump=scale*2**level; align_corners=False, border.",
  target_definition="Gaussian bands sigma1-4,4-16 in RGB pixels; actual low IR native320x240. Eight-bin gradient histogram and log band energies; local statistics, not pure texture.",
  scope="Frozen native branches; given-location linear readability and spatial reconstruction; no exclusive texture/semantics labels.")
 for name in args.groups:
  archive=archives[name]
  if archive.manifest()!=old_manifest["weights"][name]:raise RuntimeError("Archived weights/data changed")
  manifest["weights"][name]=archive.manifest();model=archive.model(device).eval()
  if name in e.LAYOUTS:e.verify_routing(name,model)
  initial=state_hash(model);captured={};legacy={};cached=np.load(SOURCE/f"{name}_roi_features.npz")
  max_error=0.;max_ratio=0.
  with ExitStack() as stack,torch.inference_mode():
   for key,(branch,level,index) in LEVELS.items():
    blocks=model.backbone_rgb if branch=="rgb" else model.backbone_ir
    module=next(x for x in blocks if x.i==index)
    def hook(_m,_x,value,key=key):captured[key]=value.detach()
    stack.enter_context(module.register_forward_hook(hook))
   for stage in ("P2","P3","P4","P5"):
    def prehook(_m,values,stage=stage):
     legacy["RGB_"+stage]=values[0].detach();legacy["IR_"+stage]=values[1].detach()
    stack.enter_context(model.fusion_convs[stage.lower()].register_forward_pre_hook(prehook))
   for split,rr in rows.items():
    byframe=defaultdict(list)
    for i,r in enumerate(rr):byframe[r["rgb"]].append((i,r))
    folder=output/name/split;folder.mkdir(parents=True,exist_ok=True)
    arrays={};seen=set();target_arrays=None
    if name==args.groups[0]:
     target_arrays=dict(bands=np.zeros((len(rr),4,8,8),np.float32),
      descriptors=np.zeros((len(rr),20),np.float32),brightness=np.zeros((len(rr),2),np.float32))
    validator,loader=loader_for(frame_lists[split],archive.data,output,args.batch,device)
    for step,batch in enumerate(loader,1):
     batch=validator.preprocess(batch);indices=[];grids={}
     for n in (3,8,16):
      grids[n]=[]
      for image in batch["im_file"]:
       entries=byframe[str(Path(image).resolve())]
       grids[n].append(physical_grid([[r[k] for k in ("x1","y1","x2","y2")] for _,r in entries],n,device))
       if n==3:indices.extend(i for i,_ in entries);seen.update(i for i,_ in entries)
     captured.clear();legacy.clear();model(batch["img"])
     if len(captured)!=len(LEVELS) or len(legacy)!=8:raise RuntimeError("Native hooks incomplete")
     if step==1:
      before={key:t.clone() for key,t in captured.items()}
      model(batch["img"])
      replay_error=max(float((captured[key]-t).abs().max()) for key,t in before.items())
      if replay_error>1e-6:raise RuntimeError("Same-batch native feature replay changed")
      manifest.setdefault("same_batch_replay_max_error",{})[name+"_"+split]=replay_error
      del before
     if step==1:
      apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid","--format=csv,noheader"],text=True)
      if not any(t.split(",")[0].strip()==str(os.getpid()) and uuid in t for t in apps.splitlines()):raise RuntimeError("Wrong physical GPU")
     old_index=[original_ids[split][fingerprint(rr[i])] for i in indices]
     for key,t in legacy.items():
      actual=sample_tensor(t,grids[3],original=True).mean((2,3)).cpu().numpy()
      expected=cached[split+"__"+key][old_index];error=np.abs(actual-expected);ratio=error/(5e-4+5e-4*np.abs(expected))
      max_error=max(max_error,float(error.max()));max_ratio=max(max_ratio,float(ratio.max()))
      if float(ratio.max())>1 and not args.check:raise RuntimeError(f"Old ROI reproduction failed {name}/{key}: {error.max()}")
     for key,t in captured.items():
      if key not in arrays:
       arrays[key]=dict(mean=np.lib.format.open_memmap(folder/f"{key}.mean.npy",mode="w+",dtype="float32",shape=(len(rr),t.shape[1])),
        spatial=np.lib.format.open_memmap(folder/f"{key}.spatial.npy",mode="w+",dtype="float32",shape=(len(rr),t.shape[1],8,8)))
       manifest["shapes"][name+"_"+key]=list(t.shape[1:])
      arrays[key]["mean"][indices]=sample_tensor(t,grids[3],level=key).mean((2,3)).cpu().numpy()
      arrays[key]["spatial"][indices]=sample_tensor(t,grids[8],level=key).cpu().numpy()
     if target_arrays is not None:
      for key,value in zip(("bands","descriptors","brightness"),image_targets(batch["img"],grids[8],grids[16])):target_arrays[key][indices]=value
     if step==1 or step%25==0 or step==len(loader):log(f"{name}/{split} batch {step}/{len(loader)} rows {len(seen)}/{len(rr)}")
    if len(seen)!=len(rr):raise RuntimeError("ROI coverage changed")
    for values in arrays.values():
     for a in values.values():a.flush()
    if target_arrays is not None:np.savez_compressed(output/f"{split}_image_targets.npz",**target_arrays)
    del arrays
  final=state_hash(model)
  if initial!=final:raise RuntimeError("Frozen learned state changed")
  manifest["checks"][name]=dict(legacy_roi_max_abs_error=max_error,legacy_roi_max_tolerance_ratio=max_ratio,state_sha256=initial,state_unchanged=True)
  del model,cached;torch.cuda.empty_cache();log(f"COMPLETE {name}; prior ROI max error {max_error:.6g}; frozen state verified")
  save_json(output/"manifest.json",manifest)
 log("Completed: "+str(output/"manifest.json"))
if __name__=="__main__":main()
