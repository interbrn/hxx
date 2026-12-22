"""Extend the first signed-wavelet pilot to P2-P5 and outcome-independent shared cohorts."""
import argparse,csv,hashlib,json,os,subprocess,sys,time
from collections import Counter,defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
sys.path[:0]=[str(ROOT),str(BASE),str(BASE/"wavelet_tool_deps")]
JOBS=(("A_P2cross","p2","A"),("K_P2cross","p3","P2P4_cross"),
      ("P2P4_cross","p4","A_P2cross"),("P2P5_cross","p5","A_P2cross"),
      ("B","p3","A"),("A_P4cross","p4","A"),("J_P2cross","p5","K_P2cross"))
CONDITIONS=("reconstruct","fine_off","coarse_off","fine_off_energy","random_1","random_2")
PHASES=((0,0),(1,1))
LABELS=("fire","person")
def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def csvout(path,rows):
    if not rows:return
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)
def stable(s):return hashlib.sha256(("wavelet-coverage-20261215/"+s).encode()).hexdigest()
def head(model,fused):
    y=[None]*(max(model.FUSION_LAYER_INDICES.values())+1)
    for s,i in model.FUSION_LAYER_INDICES.items():y[i]=fused[s]
    x=fused["p5"]
    for module in model.head:
        if module.f!=-1:x=y[module.f] if isinstance(module.f,int) else [x if j==-1 else y[j] for j in module.f]
        x=module(x);y.append(x if module.i in model.save else None)
    return x[0] if isinstance(x,(tuple,list)) else x
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu",action="store_true")
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--allow-shared-gpu",action="store_true")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--math-only",action="store_true")
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--frames",type=int,default=40)
    args=parser.parse_args()
    from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility
    uuid=None if args.cpu else subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    configure_cuda_visibility(uuid,args.allow_shared_gpu,cpu=args.cpu)
    import numpy as np,pywt,torch
    import torch.nn.functional as F
    import pytorch_wavelets
    from pytorch_wavelets import DWTForward,DWTInverse
    torch.set_num_threads(2)
    if uuid:check_cuda_visibility(uuid,torch.cuda.device_count())
    device=torch.device("cuda:0" if uuid else "cpu")
    dwt=DWTForward(J=2,wave="haar",mode="periodization").to(device)
    inverse=DWTInverse(wave="haar",mode="periodization").to(device)
    def split(x,phase):
        h,w=x.shape[-2:]
        padded=F.pad(x.float(),(0,(-w)%4,0,(-h)%4),mode="replicate")
        shifted=torch.roll(padded,phase,(-2,-1))
        with torch.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=False,allow_tf32=False):
            lo,hi=dwt(shifted)
        return lo,hi,(h,w),padded
    def restore(lo,hi,phase,shape):
        with torch.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=False,allow_tf32=False):
            value=inverse((lo,hi))
        value=torch.roll(value,tuple(-p for p in phase),(-2,-1))
        return value[...,:shape[0],:shape[1]]
    def edit(x,condition,phase,seed):
        lo,hi,shape,padded=split(x,phase)
        reference=restore(lo,hi,phase,shape)
        hi=[z.clone() for z in hi]
        if condition in ("fine_off","fine_off_energy","random_1","random_2"):hi[0].zero_()
        if condition=="coarse_off":hi[1].zero_()
        z=x+(restore(lo,hi,phase,shape)-reference)
        mean=x.mean((-2,-1),keepdim=True)
        diag={"retained_unmatchable_channels":0,"control_relative_error":0.,"roundtrip_error":float((reference-x).abs().max())}
        if condition=="fine_off_energy":
            old=(x-mean).double().square().sum((-2,-1),keepdim=True).sqrt()
            centered=z-z.mean((-2,-1),keepdim=True)
            new=centered.double().square().sum((-2,-1),keepdim=True).sqrt()
            bad=(new<old*1e-7)&(old>1e-6)
            diag["retained_unmatchable_channels"]=int(bad.sum())
            scale=(old/new.clamp_min(1e-12)).to(z.dtype)
            z=mean+centered*scale
            z=torch.where(bad,x,z)
            diag["control_relative_error"]=float(((z-mean).double().square().sum((-2,-1),keepdim=True).sqrt()-old).abs().max()/old.max().clamp_min(1e-12))
        if condition.startswith("random"):
            generator=torch.Generator(device=device).manual_seed(seed+int(condition[-1]))
            noise=torch.randn(x.shape,device=device,generator=generator,dtype=torch.float32)
            noise-=noise.mean((-2,-1),keepdim=True)
            wanted=(z-x).double().square().sum((-2,-1),keepdim=True).sqrt()
            norm=noise.double().square().sum((-2,-1),keepdim=True).sqrt()
            noise*= (wanted/norm.clamp_min(1e-12)).to(noise.dtype)
            z=x+noise
            actual=(z-x).double().square().sum((-2,-1),keepdim=True).sqrt()
            diag["control_relative_error"]=float((actual-wanted).abs().max()/wanted.max().clamp_min(1e-12))
        diag["energy_ratio"]=float(z.double().square().sum()/x.double().square().sum().clamp_min(1e-12))
        diag["mean_max_shift"]=float((z.mean((-2,-1))-x.mean((-2,-1))).abs().max())
        diag["edit_l2"]=float((z-x).double().square().sum().sqrt())
        if diag["control_relative_error"]>2e-5:raise RuntimeError("Control normalization failed")
        if condition=="fine_off_energy" and abs(diag["energy_ratio"]-1)>2e-5:raise RuntimeError("Cropped energy control failed")
        return z.to(x.dtype),diag
    math=[]
    gen=np.random.default_rng(314)
    for h,w in ((120,160),(60,80),(30,40),(15,20)):
        x=torch.from_numpy(gen.normal(size=(1,3,h,w)).astype(np.float32)).to(device)
        for phase in PHASES:
            lo,hi,shape,padded=split(x,phase)
            z=restore(lo,hi,phase,shape)
            reference=pywt.wavedec2(torch.roll(padded,phase,(-2,-1))[0,0].cpu().numpy(),"haar",mode="periodization",level=2)
            oracle=max(float(np.max(np.abs(lo[0,0].cpu().numpy()-reference[0]))),
                *(float(np.max(np.abs(hi[j][0,0,b].cpu().numpy()-reference[2-j][b]))) for j in range(2) for b in range(3)))
            error=float((z-x).abs().max())
            if max(error,oracle)>5e-6:raise RuntimeError("Wavelet numerical oracle failed")
            for condition in CONDITIONS:
                _,diag=edit(x,condition,phase,314)
                if condition=="reconstruct" and float((edit(x,condition,phase,314)[0]-x).abs().max())>5e-6:raise RuntimeError("Reconstruction failed")
            math.append(dict(shape=[h,w],padded_shape=list(padded.shape[-2:]),phase=phase,reconstruction_error=error,oracle_error=oracle))
    if args.math_only:
        print(json.dumps({"math_checks":math,"device":str(device)}),flush=True);return
    import evaluate_cross_layouts as archive_io
    from evaluate_multi_cross_layouts import MISSING,loader_for
    from check_cross_branch_recovery import get_cases
    from compare_cross_layouts import group_by_image,to_xyxy
    from trace_ab import IMAGE_SIZE,associate
    from ultralytics.utils.metrics import box_iou
    from ultralytics.utils.ops import scale_boxes,xywh2xyxy
    from tools.run_ratio2_extensions import sha256
    started=time.time()
    archive_io.LAYOUTS.update(MISSING)
    groups=tuple(dict.fromkeys(j[0] for j in JOBS))
    archives=archive_io.detector_archives()
    targets,hits,points=get_cases(groups)
    identity={(r["rgb"],r["target_index"]):k for k,r in targets.items()}
    by_frame=defaultdict(list)
    for k,r in targets.items():by_frame[r["rgb"]].append(k)
    def cohort(key,group,parent):
        p,g=key in hits[parent],key in hits[group]
        return "common_hit" if p and g else "new_loss" if p else "recovered" if g else "common_miss"
    features={}
    totals=Counter()
    for frame,keys in by_frame.items():
        counts=Counter((group,targets[k]["label"],cohort(k,group,parent)) for group,_,parent in JOBS for k in keys)
        features[frame]=counts;totals.update(counts)
    need={k:min(2,v) for k,v in totals.items()}
    candidates=set(by_frame);chosen=[];video_count=Counter()
    # Shared frames selected before any feature extraction or wavelet result.
    while candidates and len(chosen)<args.frames and any(v>0 for v in need.values()):
        def score(frame):
            gain=sum(min(need[k],count)/(max(totals[k],1)**.5) for k,count in features[frame].items() if need[k]>0)
            video=targets[by_frame[frame][0]]["video"]
            return gain/(1+.25*video_count[video]),stable(frame)
        best=max(candidates,key=score)
        if score(best)[0]<=0:break
        chosen.append(best);candidates.remove(best)
        video_count[targets[by_frame[best][0]]["video"]]+=1
        for k,count in features[best].items():need[k]=max(0,need[k]-count)
    while candidates and len(chosen)<args.frames:
        extra=min(candidates,key=lambda f:(video_count[targets[by_frame[f][0]]["video"]],stable(f)))
        chosen.append(extra);candidates.remove(extra)
        video_count[targets[by_frame[extra][0]]["video"]]+=1
    if args.check:chosen=chosen[:1]
    chosen=sorted(chosen)
    output=Path(mkdtemp(prefix="wavelet_coverage_check_" if args.check else "wavelet_coverage_",dir=BASE))
    plan=[]
    for group,stage,parent in JOBS:
        for label in LABELS:
            for bucket in ("recovered","new_loss","common_hit","common_miss"):
                ks=[k for f in chosen for k in by_frame[f] if targets[k]["label"]==label and cohort(k,group,parent)==bucket]
                plan.append(dict(model=group,stage=stage,parent=parent,label=label,cohort=bucket,targets=len(ks),
                    videos=len({targets[k]["video"] for k in ks}),resolution_loss=sum(k in hits["R1"] and k not in hits["A"] for k in ks)))
    csvout(output/"selection_coverage.csv",plan)
    dump(output/"selection.json",dict(frames=chosen,video_counts=Counter(targets[by_frame[f][0]]["video"] for f in chosen),
        rule="Greedy shared-frame coverage of parent/model hit cohorts, both classes; target two per nonempty cell, video-diversity penalty and SHA256 tie break, then hash-selected video-balanced frames up to budget. No wavelet sensitivities used.",
        remaining_deficits=[dict(model=k[0],label=k[1],cohort=k[2],missing=v) for k,v in need.items() if v]))
    print("OUTPUT",output,"FRAMES",len(chosen),"TARGETS",sum(len(by_frame[f]) for f in chosen),flush=True)
    if args.plan_only:return
    truth=archive_io.read_json(archive_io.REFERENCE/"official_test/ground_truth.json")
    image_ids={r["file_name"]:r["id"] for r in truth["images"]}
    anns=group_by_image(truth["annotations"])
    allrows,allframes,checks,diagnostics=[],[],[],[]
    manifests={}
    expected_shapes={"p2":(120,160),"p3":(60,80),"p4":(30,40),"p5":(15,20)}
    for ji,(group,stage,parent) in enumerate(JOBS):
        folder=output/group;folder.mkdir(exist_ok=True)
        data=archives[group].data
        rgbroot=(Path(data["path"])/data["rgb_dir"]).resolve()
        keys=[Path(f).relative_to(rgbroot).with_suffix("").as_posix() for f in chosen]
        official=Path(archive_io.read_json(archive_io.REFERENCE/"manifest.json")["splits"]["official_test"]["path"])
        if not set(keys)<=set(official.read_text().splitlines()):raise RuntimeError("Selection outside official TEST")
        subset=folder/"frames.txt";subset.write_text("\n".join(keys)+"\n")
        validator,loader=loader_for(subset,data,folder,1,device)
        model=archives[group].model(device).eval()
        if group=="B":
            actual=tuple(s for s in ("p2","p3","p4","p5") if getattr(model.fusion_convs[s],"ir_stage",s)!=s)
            if actual!=("p3",):raise RuntimeError("Historical B route changed")
        else:archive_io.verify_routing(group,model)
        validator.init_metrics(model)
        manifests[group]=archives[group].manifest()
        if uuid:
            apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid","--format=csv,noheader"],text=True)
            if not any(line.split(",")[0].strip()==str(os.getpid()) and uuid in line for line in apps.splitlines()):raise RuntimeError("Wrong physical GPU")
        cut=points[group]
        def post(raw,p):
            pred=validator._prepare_pred(validator.postprocess(raw.clone())[0],p).cpu()
            events=list(associate(pred,p["bbox"].cpu(),p["cls"].cpu(),range(len(p["cls"]))))
            order=[]
            for c in (0,1):
                ids=torch.where(pred[:,5]==c)[0];order.extend(ids[pred[ids,4].argsort(descending=True)].tolist())
            if len(order)!=len(events):raise RuntimeError("Association order changed")
            matched={};fp=Counter()
            for pos,(label,score,index,iou) in zip(order,events):
                if score<cut[label]:continue
                if index is None:fp[label]+=1
                else:matched[int(index)]=(float(score),pred[pos,:4])
            return matched,fp
        def decode(raw,p):return scale_boxes(p["imgsz"],xywh2xyxy(raw[0,:4].T),p["ori_shape"],ratio_pad=p["ratio_pad"])
        group_rows=[]
        with torch.inference_mode():
            for fi,batch in enumerate(loader):
                batch=validator.preprocess(batch);path=str(Path(batch["im_file"][0]).resolve())
                p=validator._prepare_batch(0,batch)
                if tuple(p["imgsz"])!=IMAGE_SIZE or tuple(p["ori_shape"])!=IMAGE_SIZE:raise RuntimeError("Image geometry changed")
                expected=anns[image_ids[path]]
                if len(expected)!=len(p["cls"]):raise RuntimeError("GT count changed")
                for index,ann in enumerate(expected):
                    if int(p["cls"][index])!=ann["category_id"]-1 or max(abs(float(p["bbox"][index,j])-to_xyxy(ann["bbox"])[j]) for j in range(4))>.002:
                        raise RuntimeError("GT identity changed")
                captured={}
                with ExitStack() as stack:
                    for s,module in model.fusion_convs.items():
                        def save(_m,_inputs,v,s=s):captured[s]=v.detach()
                        stack.enter_context(module.register_forward_hook(save))
                    def inputs(_m,values):captured["inputs"]=tuple(v.detach() for v in values)
                    stack.enter_context(model.fusion_convs[stage].register_forward_pre_hook(inputs))
                    native=model(batch["img"])[0]
                fused={s:captured[s] for s in ("p2","p3","p4","p5")}
                replay_error=float((head(model,fused)-native).abs().max())
                if replay_error>2e-5:raise RuntimeError("Original head replay changed")
                original,old_fp=post(native,p);boxes0=decode(native,p)
                information=[]
                for j in range(len(p["cls"])):
                    key=identity[path,j];c=int(p["cls"][j]);scores=native[0,4+c]
                    ious=box_iou(boxes0,p["bbox"][j,None]).flatten();valid=ious>=.5
                    a=int(scores.masked_fill(~valid,-1).argmax() if valid.any() else ious.argmax())
                    if j in original:
                        sc,box=original[j];d=(boxes0-box.to(device)[None]).abs().amax(1)+100*(scores-sc).abs();a=int(d.argmin())
                        if float((boxes0[a]-box.to(device)).abs().max())>.005 or abs(float(scores[a])-sc)>1e-6:raise RuntimeError("Raw-anchor alignment failed")
                    if (j in original)!=(key in hits[group]):raise RuntimeError("Original hit differs from archived evaluation")
                    information.append((key,j,c,a,float(scores[a]),float(ious[a])))
                rgb,ir=captured["inputs"]
                if tuple(ir.shape[-2:])!=expected_shapes[stage] or ir.shape[-2:]!=rgb.shape[-2:]:raise RuntimeError("Cross-grid contract changed")
                reconstruction_error=0.;reconstruction_flips=0;direct_error=0.
                for phase_id,phase in enumerate(PHASES):
                    for condition in CONDITIONS:
                        edited,diag=edit(ir,condition,phase,20261215+ji*10000+fi*100+phase_id*10)
                        if condition=="reconstruct":
                            err=diag["roundtrip_error"];reconstruction_error=max(reconstruction_error,err)
                            if float((edited-ir).abs().max())!=0:raise RuntimeError("Zero intervention is not bitwise identical")
                            if err>2e-5:raise RuntimeError("Real-feature reconstruction error")
                        modified=dict(fused);modified[stage]=model.fusion_convs[stage](rgb,edited);current=head(model,modified)
                        if fi==0 and condition=="fine_off" and phase_id==0:
                            def replace(_m,values):return values[0],edited
                            with model.fusion_convs[stage].register_forward_pre_hook(replace):direct=model(batch["img"])[0]
                            e=float((direct-current).abs().max());direct_error=max(direct_error,e)
                            if e>2e-5:raise RuntimeError("Full-forward intervention mismatch")
                        matched,fp=post(current,p)
                        if condition=="reconstruct":
                            score_matches,box_matches=matched,matched
                        else:
                            score_matches,_=post(torch.cat((current[:,:4],native[:,4:]),1),p)
                            box_matches,_=post(torch.cat((native[:,:4],current[:,4:]),1),p)
                        boxes=decode(current,p)
                        diagnostics.append(dict(model=group,stage=stage,rgb=path,phase=phase_id,condition=condition,
                            height=ir.shape[-2],width=ir.shape[-1],pad_bottom=(-ir.shape[-2])%4,pad_right=(-ir.shape[-1])%4,**diag))
                        for key,j,c,a,old_score,old_iou in information:
                            score=float(current[0,4+c,a]);iou=float(box_iou(boxes[a,None],p["bbox"][j,None])[0,0])
                            hit=j in matched
                            if condition=="reconstruct":reconstruction_flips+=hit!=(j in original)
                            row={**targets[key],"model":group,"stage":stage,"parent":parent,"cohort":cohort(key,group,parent),
                                "r1_hit":key in hits["R1"],"a_hit":key in hits["A"],"parent_hit":key in hits[parent],
                                "condition":condition,"phase":phase_id,"native_hit":j in original,"hit":hit,
                                "restore_scores_hit":j in score_matches,"restore_boxes_hit":j in box_matches,
                                "anchor":a,"native_score":old_score,"score":score,"score_delta":score-old_score,
                                "native_iou":old_iou,"iou":iou,"iou_delta":iou-old_iou,"threshold":cut[LABELS[c]]}
                            group_rows.append(row)
                        allframes.append(dict(model=group,stage=stage,rgb=path,condition=condition,phase=phase_id,
                            native_fire_hits=sum(int(p["cls"][j])==0 for j in original),fire_hits=sum(int(p["cls"][j])==0 for j in matched),
                            native_person_hits=sum(int(p["cls"][j])==1 for j in original),person_hits=sum(int(p["cls"][j])==1 for j in matched),
                            native_fire_fp=old_fp["fire"],fire_fp=fp["fire"],native_person_fp=old_fp["person"],person_fp=fp["person"]))
                if reconstruction_flips:raise RuntimeError("Reconstruction alone flips detections")
                checks.append(dict(model=group,stage=stage,rgb=path,head_replay_error=replay_error,
                    reconstruction_error=reconstruction_error,reconstruction_hit_flips=reconstruction_flips,direct_intervention_error=direct_error))
                print(f"{group}/{stage} FRAME {fi+1}/{len(chosen)}",flush=True)
        allrows.extend(group_rows);csvout(folder/"target_effects.csv",group_rows)
        csvout(output/"checks.csv",checks);csvout(output/"control_checks.csv",diagnostics)
        csvout(output/"frame_effects.csv",allframes)
        del model;torch.cuda.empty_cache()
        print("COMPLETE_JOB",group,stage,flush=True)
    csvout(output/"target_effects.csv",allrows)
    aggregates=defaultdict(list)
    for r in allrows:
        for bucket in ("all",r["cohort"],"resolution_recovered" if r["r1_hit"] and not r["a_hit"] and r["native_hit"] else None):
            if bucket is not None:aggregates[r["model"],r["stage"],r["label"],bucket,r["condition"],r["phase"]].append(r)
    summaries=[]
    for key,rs in sorted(aggregates.items()):
        lost=[r for r in rs if r["native_hit"] and not r["hit"]]
        summaries.append(dict(zip(("model","stage","label","cohort","condition","phase"),key))|{
            "targets":len(rs),"native_hits":sum(r["native_hit"] for r in rs),"hits":sum(r["hit"] for r in rs),
            "lost":len(lost),"newly_hit":sum(not r["native_hit"] and r["hit"] for r in rs),
            "median_score_delta":float(np.median([r["score_delta"] for r in rs])),
            "median_iou_delta":float(np.median([r["iou_delta"] for r in rs])),
            "score_only":sum(r["restore_scores_hit"] and not r["restore_boxes_hit"] for r in lost),
            "box_only":sum(r["restore_boxes_hit"] and not r["restore_scores_hit"] for r in lost),
            "either":sum(r["restore_scores_hit"] and r["restore_boxes_hit"] for r in lost),
            "joint_or_other":sum(not r["restore_scores_hit"] and not r["restore_boxes_hit"] for r in lost)})
    csvout(output/"cohort_summary.csv",summaries)
    dump(output/"summary.json",dict(jobs=JOBS,frames=len(chosen),targets=sum(len(by_frame[f]) for f in chosen),math_checks=math,
        versions=dict(torch=torch.__version__,pywavelets=pywt.__version__,pytorch_wavelets=pytorch_wavelets.__version__),
        weights=manifests,gpu_uuid=uuid,pid=os.getpid(),check=args.check,elapsed_seconds=time.time()-started,
        script_sha256=sha256(Path(__file__)),git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        max_head_error=max(r["head_replay_error"] for r in checks),max_reconstruction_error=max(r["reconstruction_error"] for r in checks),
        max_direct_error=max(r["direct_intervention_error"] for r in checks),
        max_control_relative_error=max(r["control_relative_error"] for r in diagnostics),
        retained_unmatchable_channels=max(r["retained_unmatchable_channels"] for r in diagnostics),
        scope="Shared-frame outcome-stratified TEST subset, all GT, two classes, P2-P5 across useful and regressed layouts. Fixed-model dependencies, not full TEST AP or causal architecture gains.",
        padding="Replicate-pad native features to multiples of four, wavelet/phase operations on padded tensor, crop to original size before fusion. Energy and equal-L2 controls are verified on cropped tensors.",
        limitations=["Selection balances detection outcomes, not unbiased population sampling.","Grid phases are not independent targets.",
                     "Spatial bands do not equal texture or semantics.","Odd-grid padding may matter near boundaries.",
                     "Two random seeds do not establish a full perturbation distribution.","Layers correspond to different physical scales.",
                     "Independently trained layouts confound weights and routing; dependency magnitude is not AP contribution."]))
    print("COMPLETE",output,flush=True)
if __name__=="__main__":main()
