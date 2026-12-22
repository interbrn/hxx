from pathlib import Path
import os,sys,json,csv,subprocess,tempfile
root=Path("/home/huangxinxin/undergraduate-github");base=root/"runs/detect/ratio2_p4_feature_compare_mUIzTjsC"
sys.path[:0]=[str(root),str(base),str(base/"wavelet_tool_deps")]
uuid=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility
configure_cuda_visibility(uuid,True,cpu=False)
import torch
import torch.nn.functional as F
from pytorch_wavelets import DWTForward,DWTInverse
import evaluate_cross_layouts as arch
from evaluate_multi_cross_layouts import MISSING,loader_for
from trace_ab import associate
from ultralytics.utils.ops import scale_boxes,xywh2xyxy
from ultralytics.utils.metrics import box_iou
torch.set_num_threads(2);check_cuda_visibility(uuid,torch.cuda.device_count());device=torch.device("cuda:0")
out=base/"wavelet_coverage_lvt5f8va"
with (out/"target_effects.csv").open(encoding="utf-8-sig") as f:
 expected=[r for r in csv.DictReader(f) if r["model"]=="P2P5_cross" and r["rgb"].endswith("video4_frame_02124.jpg") and r["target_index"]=="0"]
arch.LAYOUTS.update(MISSING);detector=arch.detector_archives()["P2P5_cross"]
model=detector.model(device).eval();arch.verify_routing("P2P5_cross",model)
folder=out/"candidate_check";folder.mkdir(exist_ok=True)
rgbroot=(Path(detector.data["path"])/detector.data["rgb_dir"]).resolve()
rgb=expected[0]["rgb"];subset=folder/"frames.txt";subset.write_text(Path(rgb).relative_to(rgbroot).with_suffix("").as_posix()+"\n")
validator,loader=loader_for(subset,detector.data,folder,1,device);validator.init_metrics(model)
dwt=DWTForward(J=2,wave="haar",mode="periodization").to(device);inv=DWTInverse(wave="haar",mode="periodization").to(device)
state={"condition":"native","phase":(0,0)};captured={}
def modify(_m,inputs):
 rgb,ir=inputs
 if state["condition"]=="native":return inputs
 h,w=ir.shape[-2:];pad=F.pad(ir.float(),(0,(-w)%4,0,(-h)%4),mode="replicate")
 phase=state["phase"];shifted=torch.roll(pad,phase,(-2,-1))
 with torch.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=False,allow_tf32=False):
  lo,hi=dwt(shifted);reference=inv((lo,hi));hi=[z.clone() for z in hi];hi[0].zero_();edited=inv((lo,hi))
 reference=torch.roll(reference,tuple(-p for p in phase),(-2,-1))[...,:h,:w]
 edited=torch.roll(edited,tuple(-p for p in phase),(-2,-1))[...,:h,:w]
 edited=ir+(edited-reference)
 if state["condition"]=="fine_off_energy":
  mean=ir.mean((-2,-1),keepdim=True);center=edited-edited.mean((-2,-1),keepdim=True)
  old=(ir-mean).double().square().sum((-2,-1),keepdim=True).sqrt()
  new=center.double().square().sum((-2,-1),keepdim=True).sqrt()
  edited=mean+center*(old/new.clamp_min(1e-12)).to(center.dtype)
 return rgb,edited.to(ir.dtype)
def stage(a):
 for s,n in zip(("P2","P3","P4","P5"),(19200,4800,1200,300)):
  if a<n:return s
  a-=n
 return "unknown"
records=[]
with torch.inference_mode(),model.fusion_convs["p5"].register_forward_pre_hook(modify):
 batch=validator.preprocess(next(iter(loader)));p=validator._prepare_batch(0,batch);gt=p["bbox"][0,None]
 cutoff=float(expected[0]["threshold"]);original_anchor=int(expected[0]["anchor"])
 for condition,phase in (("native",(0,0)),("fine_off",(0,0)),("fine_off",(1,1)),("fine_off_energy",(0,0)),("fine_off_energy",(1,1))):
  state.update(condition=condition,phase=phase)
  raw=model(batch["img"])[0];boxes=scale_boxes(p["imgsz"],xywh2xyxy(raw[0,:4].T),p["ori_shape"],ratio_pad=p["ratio_pad"])
  pred=validator._prepare_pred(validator.postprocess(raw.clone())[0],p).cpu()
  events=list(associate(pred,p["bbox"].cpu(),p["cls"].cpu(),range(len(p["cls"]))))
  order=[]
  for c in (0,1):
   ids=torch.where(pred[:,5]==c)[0];order.extend(ids[pred[ids,4].argsort(descending=True)].tolist())
  matches=[(pred[index,:4],score,iou) for index,(label,score,target,iou) in zip(order,events) if target==0 and label=="fire" and score>=cutoff]
  if len(matches)!=1:raise RuntimeError("Expected retained fire missing")
  box,score,iou=matches[0];distance=(boxes-box.to(device)[None]).abs().amax(1)+100*(raw[0,4]-score).abs();a=int(distance.argmin())
  if float((boxes[a]-box.to(device)).abs().max())>.005 or abs(float(raw[0,4,a])-score)>1e-6:raise RuntimeError("Anchor lookup failed")
  point_score=float(raw[0,4,original_anchor]);point_iou=float(box_iou(boxes[original_anchor,None],gt)[0,0])
  phase_id=0 if phase==(0,0) else 1
  ref=next(r for r in expected if r["condition"]==("reconstruct" if condition=="native" else condition) and int(r["phase"])==phase_id)
  if abs(point_score-float(ref["score"]))>2e-5 or abs(point_iou-float(ref["iou"]))>2e-5:raise RuntimeError("Does not reproduce main trial")
  row=dict(rgb=rgb,condition=condition,phase=phase_id,original_anchor=original_anchor,original_anchor_stage=stage(original_anchor),
   original_anchor_score=point_score,original_anchor_iou=point_iou,kept_anchor=a,kept_stage=stage(a),
   kept_score=float(score),kept_iou=float(iou),threshold=cutoff,anchor_changed=a!=original_anchor)
  records.append(row);print(json.dumps(row),flush=True)
with (out/"candidate_replacement_check.csv").open("w",encoding="utf-8-sig",newline="") as f:
 writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
(out/"candidate_check.json").write_text(json.dumps(dict(records=records,gpu_uuid=uuid,pid=os.getpid(),all_reproduced=True),indent=2)+"\n")
print("CANDIDATE_CHECK_COMPLETE",flush=True)
