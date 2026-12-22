"""Check joint removal of two TRAIN category directions against norm-matched controls."""
import argparse,csv,json,os,subprocess
from collections import Counter,defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility

BASE=Path(__file__).resolve().parent
SOURCE=BASE/"cross_modal_bmobg0xv"
SPATIAL=BASE/"modal_spatial_use_msh0hjp4"
GROUPS={"P2P4_cross":"P4","P2P5_cross":"P5"}
TASKS={"bg":("fire_background",0,2),"pair":("fire_person",0,1)}


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def csvout(path,rows):
    if rows:
        with path.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--gpu",type=int,choices=range(4),default=0)
    parser.add_argument("--allow-shared-gpu",action="store_true")
    args=parser.parse_args()
    uuid=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    configure_cuda_visibility(uuid,args.allow_shared_gpu,cpu=False)
    import numpy as np,torch
    import torch.nn.functional as F
    from scipy.linalg import solve
    import evaluate_cross_layouts as archive_io
    import probe_cross_layout_semantics as probes
    from check_modal_complementarity import fingerprint
    from check_cross_branch_recovery import get_cases,select
    from compare_cross_layouts import group_by_image,to_xyxy
    from evaluate_multi_cross_layouts import MISSING,loader_for
    from trace_ab import IMAGE_SIZE,associate
    from ultralytics.utils.metrics import box_iou
    from ultralytics.utils.ops import scale_boxes,xywh2xyxy
    from tools.run_ratio2_extensions import sha256
    torch.set_num_threads(2)
    check_cuda_visibility(uuid,torch.cuda.device_count())
    device=torch.device("cuda:0")
    output=Path(mkdtemp(prefix="fusion_category_controls_check_" if args.check else "fusion_category_controls_",dir=BASE))
    archive_io.LAYOUTS.update(MISSING)
    archives=archive_io.detector_archives()
    old_manifest=archive_io.read_json(SOURCE/"manifest.json")
    for name in GROUPS:
        if archives[name].manifest()!=old_manifest["weights"][name]:
            raise RuntimeError("Checkpoint/data contract changed")
    targets,hits,points=get_cases(tuple(GROUPS))
    by_identity={(r["rgb"],r["target_index"]):key for key,r in targets.items()}
    truth=archive_io.read_json(archive_io.REFERENCE/"official_test/ground_truth.json")
    annotations=group_by_image(truth["annotations"])
    image_ids={r["file_name"]:r["id"] for r in truth["images"]}
    regions={s:read(SOURCE/f"{s}_regions.csv") for s in ("train","test")}
    fingerprint_index={fingerprint(r):i for i,r in enumerate(regions["test"])}
    target_roi={(r["rgb"],int(r["target_index"])):i for i,r in enumerate(regions["test"]) if int(r["label"])<2}
    low,fire=probes.test_focus()
    general={r["rgb"] for r in regions["test"] if r["sample"]=="True"}
    counter=np.load(SPATIAL/"counterfactual_predictions.npz")
    identities=defaultdict(list)
    for key,row in targets.items():
        if row["fire_69"] or row["low_33"]:
            identities[row["rgb"]].append(key)
    conditions=("native","category_joint_half","category_joint_full",
        "random_joint_1","random_joint_2","random_joint_3","category_scaled_half","category_scaled_full",
        "random_scaled_1","random_scaled_2","random_scaled_3")
    checks,all_cases,all_background,frame_counts=[],[],[],[]
    print(f"Output: {output}\nPID: {os.getpid()}\nGPU UUID: {uuid}",flush=True)

    def head(model,fused):
        y=[None]*(max(model.FUSION_LAYER_INDICES.values())+1)
        for stage,index in model.FUSION_LAYER_INDICES.items():
            y[index]=fused[stage]
        x=fused["p5"]
        for module in model.head:
            if module.f!=-1:
                x=y[module.f] if isinstance(module.f,int) else [x if j==-1 else y[j] for j in module.f]
            x=module(x)
            y.append(x if module.i in model.save else None)
        return x[0] if isinstance(x,(tuple,list)) else x

    def axis_for(name,stage,tag,cache,report):
        task,left,right=TASKS[tag]
        labels=np.array([int(r["label"]) for r in regions["train"]])
        keep=np.array([r["sample"]=="True" for r in regions["train"]])&np.isin(labels,[left,right])
        x=cache["train__FUSED_"+stage][keep]
        y=(labels[keep]==right).astype(int)
        weight=1/np.bincount(y,minlength=2)[y]
        weight/=weight.sum()
        mean=weight@x
        scale=np.sqrt(weight@((x-mean)**2)).clip(1e-5)
        matrix=np.column_stack(((x-mean)/scale,np.ones(len(x))))
        penalty=np.eye(matrix.shape[1])*report["raw"]["FUSED_"+stage][task]["alpha"]
        penalty[-1,-1]=0
        coef=solve(matrix.T@(matrix*weight[:,None])+penalty,matrix.T@((y*2-1)*weight),assume_a="pos")
        raw=coef[:-1]/scale
        unit=raw/np.linalg.norm(raw)
        old=np.load(SOURCE/f"{name}_raw_predictions.npz")["FUSED_"+stage+"__"+task]
        got=((cache["test__FUSED_"+stage]-mean)@raw+coef[-1]>=0).astype(int)
        if (got!=old).any():
            raise RuntimeError("Original TRAIN/VAL category probe reconstruction failed")
        seed=20261214+int(stage[-1])*100+(0 if tag=="bg" else 10)
        rng=np.random.default_rng(seed)
        random=[]
        for _ in range(3):
            v=rng.normal(size=len(unit))
            v-=unit*(unit@v)
            v/=np.linalg.norm(v)
            if abs(v@unit)>1e-10:
                raise RuntimeError("Random direction not orthogonal to category direction")
            random.append(v)
        return {"mean":torch.tensor(mean,dtype=torch.float32,device=device)[None,:,None,None],
                "unit":torch.tensor(unit,dtype=torch.float32,device=device)[None,:,None,None],
                "random":[torch.tensor(v,dtype=torch.float32,device=device)[None,:,None,None] for v in random],
                "raw":raw,"center":mean,"bias":float(coef[-1]),"seed":seed}

    def post_info(pred,prepared,cutoffs):
        pred=validator._prepare_pred(pred,prepared).cpu()
        gt,labels=prepared["bbox"].cpu(),prepared["cls"].cpu()
        events=list(associate(pred,gt,labels,range(len(labels))))
        order=[]
        for c in (0,1):
            ids=torch.where(pred[:,5]==c)[0]
            order.extend(ids[pred[ids,4].argsort(descending=True)].tolist())
        if len(order)!=len(events):
            raise RuntimeError("NMS association order mismatch")
        matched,fp={},[]
        for p,(label,score,target,iou) in zip(order,events):
            if score<cutoffs[label]:
                continue
            if target is None:
                fp.append((label,pred[p,:4].tolist(),score))
            else:
                matched[int(target)]=(score,iou,pred[p,:4].clone())
        return matched,fp

    for name,stage in GROUPS.items():
        cache=np.load(SOURCE/f"{name}_roi_features.npz")
        report=archive_io.read_json(SOURCE/f"{name}_modal_probes.json")
        axes={tag:axis_for(name,stage,tag,cache,report) for tag in TASKS}
        basis=np.column_stack([axes[t]["unit"].flatten().cpu().numpy().astype(np.float64) for t in ("bg","pair")])
        if np.linalg.matrix_rank(basis)!=2:
            raise RuntimeError("Category directions are not linearly independent")
        q=np.linalg.qr(basis)[0]
        rng=np.random.default_rng(20261514+int(stage[-1]))
        random_joint=[]
        for _ in range(3):
            z=rng.normal(size=q.shape)
            z-=q@(q.T@z)
            r=np.linalg.qr(z)[0]
            if np.max(np.abs(q.T@r))>1e-10:
                raise RuntimeError("Joint random subspace is not orthogonal")
            random_joint.append(torch.tensor(r,dtype=torch.float32,device=device))
        joint_q=torch.tensor(q,dtype=torch.float32,device=device)
        joint_center=(axes["bg"]["mean"]+axes["pair"]["mean"])/2
        keep=np.array([r["sample"]=="True" for r in regions["train"]])
        scale=cache["train__FUSED_"+stage][keep].astype(np.float64).std(0).clip(1e-5)
        d=scale[:,None]**2*basis
        qd,rd=np.linalg.qr(d)
        m=rd@np.linalg.inv(basis.T@d)
        if np.max(np.abs(basis.T@qd@m-np.eye(2)))>1e-7:
            raise RuntimeError("Variance-weighted category erasure is ill-conditioned")
        scaled_q=torch.tensor(qd,dtype=torch.float32,device=device)
        scaled_m=torch.tensor(m,dtype=torch.float32,device=device)
        raw_category_axes=torch.tensor(basis,dtype=torch.float32,device=device)
        original={m:np.load(SOURCE/f"{name}_{m}_predictions.npz") for m in ("raw","matched_dim")}
        parent={m:np.load(SOURCE/f"A_P2cross_{m}_predictions.npz") for m in ("raw","matched_dim")}
        stable=set()
        for label in ("fire","person"):
            options=[r for r in select(targets,hits,name,False) if r["cohort"]=="stable" and r["label"]==label][:8]
            stable.update(by_identity[r["rgb"],r["target_index"]] for r in options)
        proto={}
        labels=np.array([int(r["label"]) for r in regions["test"]])
        use=np.array([r["sample"]=="True" for r in regions["test"]])&np.isin(labels,[0,2])
        truth_bg=(labels==2).astype(int)
        for i,r in enumerate(regions["test"]):
            flags={}
            for mode in ("raw","matched_dim"):
                key="__".join((name,stage,mode,"fire_background","native"))
                ok=(original[mode]["RGB_"+stage+"__fire_background"][i]==truth_bg[i] and
                    original[mode]["IR_"+stage+"__fire_background"][i]!=truth_bg[i] and
                    counter[key][i]==truth_bg[i] and use[i])
                flags[mode]=bool(ok)
                flags[mode+"_dependent"]=bool(ok and
                    counter["__".join((name,stage,mode,"fire_background","rgb_half"))][i]!=truth_bg[i] and
                    counter["__".join((name,stage,mode,"fire_background","rgb_quarter"))][i]!=truth_bg[i])
            if flags["raw"] or flags["matched_dim"]:
                proto[i]=flags
        frames=set(identities)|{targets[k]["rgb"] for k in stable}|{regions["test"][i]["rgb"] for i in proto}
        if args.check:
            frames=set(sorted(frames)[:3])
        data=archives[name].data
        root=(Path(data["path"])/data["rgb_dir"]).resolve()
        wanted={Path(f).relative_to(root).with_suffix("").as_posix() for f in frames}
        official=Path(archive_io.read_json(archive_io.REFERENCE/"manifest.json")["splits"]["official_test"]["path"])
        keys=[k for k in official.read_text().splitlines() if k in wanted]
        if len(keys)!=len(frames):
            raise RuntimeError("Some selected frames are outside TEST")
        folder=output/name
        folder.mkdir()
        path=folder/"frames.txt"
        path.write_text("\n".join(keys)+"\n")
        validator,loader=loader_for(path,data,folder,4,device)
        model=archives[name].model(device).eval()
        archive_io.verify_routing(name,model)
        validator.init_metrics(model)
        apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid","--format=csv,noheader"],text=True)
        if not any(line.split(",")[0].strip()==str(os.getpid()) and uuid in line for line in apps.splitlines()):
            raise RuntimeError("GPU PID/UUID mismatch")
        group_cases,group_bg=[],[]
        maximum_head_error=0.
        native_mismatches=0
        projection_error=0.
        count_frames=0
        with torch.inference_mode():
            for batch in loader:
                batch=validator.preprocess(batch)
                roi_rows,grid,lengths=probes.rows_and_grid(validator,batch,general,low,fire)
                captured={}
                with ExitStack() as stack:
                    for tag,module in model.fusion_convs.items():
                        def save(_module,_args,value,tag=tag):
                            captured[tag]=value.detach()
                        stack.enter_context(module.register_forward_hook(save))
                    def inputs(_module,args):
                        captured["modal_inputs"]=tuple(v.detach() for v in args)
                    stack.enter_context(model.fusion_convs[stage.lower()].register_forward_pre_hook(inputs))
                    result=model(batch["img"])
                    native=result[0] if isinstance(result,(tuple,list)) else result
                fused={s:captured[s] for s in ("p2","p3","p4","p5")}
                replay=head(model,fused)
                err=float((replay-native).abs().max())
                maximum_head_error=max(maximum_head_error,err)
                if err>2e-5:
                    raise RuntimeError("Exact head replay failed")
                native_post=validator.postprocess(native.clone())
                prepared_info=[]
                offset=0
                for bi,image in enumerate(batch["im_file"]):
                    image=str(Path(image).resolve())
                    p=validator._prepare_batch(bi,batch)
                    if tuple(p["imgsz"])!=IMAGE_SIZE or tuple(p["ori_shape"])!=IMAGE_SIZE:
                        raise RuntimeError("Input geometry changed")
                    known=annotations[image_ids[image]]
                    expected=[(a["category_id"]-1,to_xyxy(a["bbox"])) for a in known]
                    if len(known)!=len(p["cls"]):
                        raise RuntimeError("Annotation count changed")
                    for j,(c,box) in enumerate(expected):
                        if int(p["cls"][j])!=c or max(abs(float(p["bbox"][j,k])-box[k]) for k in range(4))>.002:
                            raise RuntimeError("Annotation identity changed")
                    matched,fp=post_info(native_post[bi],p,points[name])
                    boxes=scale_boxes(p["imgsz"],xywh2xyxy(native[bi,:4].T),p["ori_shape"],ratio_pad=p["ratio_pad"])
                    chosen=[]
                    for j in range(len(p["cls"])):
                        key=by_identity[image,j]
                        target=targets[key]
                        gt=p["bbox"][j].cpu()
                        c=int(p["cls"][j])
                        overlap=box_iou(boxes,p["bbox"][j,None]).flatten()
                        scores=native[bi,4+c]
                        eligible=overlap>=.5
                        anchor=int(scores.masked_fill(~eligible,-1).argmax() if eligible.any() else overlap.argmax())
                        if j in matched:
                            sc,_,box=matched[j]
                            dist=(boxes-box.to(boxes.device)[None]).abs().amax(1)+100*(scores-sc).abs()
                            anchor=int(dist.argmin())
                            if float((boxes[anchor]-box.to(boxes.device)).abs().max())>.005 or abs(float(scores[anchor])-sc)>1e-6:
                                raise RuntimeError("Kept prediction could not be aligned to a raw anchor")
                        was=j in matched
                        if was!=(key in hits[name]):
                            native_mismatches+=1
                            raise RuntimeError(f"Native archive detection changed: {name}/{image}/{j}")
                        region_index=target_roi.get((image,j))
                        flags=proto.get(region_index,{})
                        probe_changes={}
                        for task,_,_ in TASKS.values():
                            if region_index is None:
                                probe_changes[task]=False
                            else:
                                old=parent["raw"]["FUSED_"+stage+"__"+task][region_index]
                                new=original["raw"]["FUSED_"+stage+"__"+task][region_index]
                                probe_changes[task]=bool(c==0 and old!=0 and new==0)
                        n=int(anchor)
                        point_stage=None
                        for s in ("p2","p3","p4","p5"):
                            h,w=fused[s].shape[-2:]
                            if n<h*w:
                                point_stage=s.upper();gy,gx=divmod(n,w);break
                            n-=h*w
                        chosen.append({"key":key,"row":target,"gt":gt,"class_id":c,"anchor":anchor,
                            "point_stage":point_stage,"grid_x":gx,"grid_y":gy,"native_hit":was,
                            "native_score":float(scores[anchor]),"native_iou":float(overlap[anchor]),
                            "roi_offset":offset+j,"region_index":region_index,"flags":flags,"changes":probe_changes,
                            "r1_hit":key in hits["R1"],"a_hit":key in hits["A"],"parent_hit":key in hits["A_P2cross"],
                            "stable":key in stable})
                    bg=[]
                    for j,r in enumerate(roi_rows[offset:offset+lengths[bi]]):
                        if r["label"]!=2:
                            continue
                        ri=fingerprint_index.get(fingerprint(r))
                        if ri in proto:
                            bg.append({"roi":r,"roi_index":ri,"offset":offset+j,"flags":proto[ri]})
                    prepared_info.append((p,image,chosen,bg,matched,fp))
                    offset+=lengths[bi]
                feature=fused[stage.lower()]
                rgb,ir=captured["modal_inputs"]
                def shift(x,d):
                    return torch.roll(x,(x.shape[-2]//d,x.shape[-1]//d),dims=(-2,-1))
                for condition in conditions:
                    if condition=="native":
                        changed=feature
                        raw=native
                    elif condition.startswith(("rgb_","ir_")):
                        d=2 if condition.endswith("half") else 4
                        changed=model.fusion_convs[stage.lower()](shift(rgb,d),ir) if condition.startswith("rgb") else model.fusion_convs[stage.lower()](rgb,shift(ir,d))
                        raw=head(model,{**fused,stage.lower():changed})
                    elif "scaled" in condition:
                        projected=torch.einsum("ck,bchw->bkhw",raw_category_axes,feature-joint_center)
                        amplitude=torch.einsum("jk,bkhw->bjhw",scaled_m,projected)
                        if condition.startswith("random"):
                            direction=random_joint[int(condition[-1])-1]
                            changed=feature-torch.einsum("ck,bkhw->bchw",direction,amplitude)
                            wanted=projected
                        else:
                            factor=.5 if condition.endswith("half") else 1.
                            changed=feature-factor*torch.einsum("ck,bkhw->bchw",scaled_q,amplitude)
                            wanted=(1-factor)*projected
                        remaining=torch.einsum("ck,bchw->bkhw",raw_category_axes,changed-joint_center)
                        pe=float((remaining-wanted).abs().max())
                        projection_error=max(projection_error,pe)
                        if pe>2e-4:
                            raise RuntimeError("Variance-weighted category/random invariant failed")
                        raw=head(model,{**fused,stage.lower():changed})
                    elif "joint" in condition:
                        amplitude=torch.einsum("ck,bchw->bkhw",joint_q,feature-joint_center)
                        if condition.startswith("random"):
                            direction=random_joint[int(condition[-1])-1]
                            changed=feature-torch.einsum("ck,bkhw->bchw",direction,amplitude)
                            wanted=amplitude
                        else:
                            factor=.5 if condition.endswith("half") else 1.
                            changed=feature-factor*torch.einsum("ck,bkhw->bchw",joint_q,amplitude)
                            wanted=(1-factor)*amplitude
                        remaining=torch.einsum("ck,bchw->bkhw",joint_q,changed-joint_center)
                        pe=float((remaining-wanted).abs().max())
                        projection_error=max(projection_error,pe)
                        if pe>2e-4:
                            raise RuntimeError("Joint category/random subspace invariant failed")
                        raw=head(model,{**fused,stage.lower():changed})
                    else:
                        tag="pair" if "pair" in condition else "bg"
                        axis=axes[tag]
                        amplitude=((feature-axis["mean"])*axis["unit"]).sum(1,keepdim=True)
                        if condition.startswith("random"):
                            direction=axis["random"][int(condition[-1])-1]
                            changed=feature-amplitude*direction
                            pe=float(((feature-changed)*axis["unit"]).sum(1).abs().max())
                        else:
                            factor=.5 if condition.endswith("half") else 1.
                            changed=feature-factor*amplitude*axis["unit"]
                            remaining=((changed-axis["mean"])*axis["unit"]).sum(1,keepdim=True)
                            pe=float((remaining-(1-factor)*amplitude).abs().max())
                        projection_error=max(projection_error,pe)
                        if pe>2e-4:
                            raise RuntimeError("Category/random direction control invariant failed")
                        raw=head(model,{**fused,stage.lower():changed})
                    post=validator.postprocess(raw.clone())
                    score_post=validator.postprocess(torch.cat((raw[:,:4],native[:,4:]),1))
                    box_post=validator.postprocess(torch.cat((native[:,:4],raw[:,4:]),1))
                    sampled=F.grid_sample(changed.float(),grid,padding_mode="border",align_corners=False).mean(-1)
                    embeddings=np.concatenate([sampled[i,:,:n].T.cpu().numpy() for i,n in enumerate(lengths)])
                    margins={tag:(embeddings-axis["center"])@axis["raw"]+axis["bias"] for tag,axis in axes.items()}
                    for bi,(p,image,chosen,bg,native_hits,native_fp) in enumerate(prepared_info):
                        current,current_fp=post_info(post[bi],p,points[name])
                        score_hits,_=post_info(score_post[bi],p,points[name])
                        box_hits,_=post_info(box_post[bi],p,points[name])
                        boxes=scale_boxes(p["imgsz"],xywh2xyxy(raw[bi,:4].T),p["ori_shape"],ratio_pad=p["ratio_pad"])
                        for t in chosen:
                            row=t["row"];j=row["target_index"];c=t["class_id"];a=t["anchor"]
                            iou=float(box_iou(boxes[a,None],p["bbox"][j,None])[0,0])
                            score=float(raw[bi,4+c,a])
                            is_fire=row["label"]=="fire"
                            if condition=="native" and t["region_index"] is not None:
                                x=embeddings[t["roi_offset"]]
                                stored=cache["test__FUSED_"+stage][t["region_index"]]
                                if float(np.max(np.abs(x-stored)))>2e-3:
                                    raise RuntimeError("Native GT ROI feature changed")
                            group_cases.append({"layout":name,"stage":stage,"condition":condition,"rgb":image,
                                "target_index":j,"label":row["label"],"video":row["video"],"short_edge":row["short_edge"],
                                "fire_69":row["fire_69"],"low_33":row["low_33"],"stable_control":t["stable"],
                                "r1_hit":t["r1_hit"],"a_hit":t["a_hit"],"parent_hit":t["parent_hit"],
                                "probe_bg_improved":t["changes"]["fire_background"],"probe_pair_improved":t["changes"]["fire_person"],
                                "rgb_local_raw":t["flags"].get("raw",False),"rgb_local_dim":t["flags"].get("matched_dim",False),
                                "rgb_prior_dependent_raw":t["flags"].get("raw_dependent",False),
                                "native_hit":t["native_hit"],"perturbed_hit":j in current,
                                "restore_scores_hit":j in score_hits,"restore_boxes_hit":j in box_hits,
                                "native_anchor":a,"prediction_stage":t["point_stage"],"grid_x":t["grid_x"],"grid_y":t["grid_y"],
                                "native_score":t["native_score"],"perturbed_score":score,"score_delta":score-t["native_score"],
                                "native_iou":t["native_iou"],"perturbed_iou":iou,"iou_delta":iou-t["native_iou"],
                                "category_bg_margin":float(margins["bg"][t["roi_offset"]]),
                                "category_pair_margin":float(margins["pair"][t["roi_offset"]])})
                        for b in bg:
                            r=b["roi"]
                            def local_fp(items):
                                values=[]
                                for label,box,sc in items:
                                    cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
                                    if label=="fire" and r["x1"]<=cx<=r["x2"] and r["y1"]<=cy<=r["y2"]:
                                        values.append(sc)
                                return values
                            old_local,new_local=local_fp(native_fp),local_fp(current_fp)
                            group_bg.append({"layout":name,"stage":stage,"condition":condition,"rgb":image,
                                "roi_index":b["roi_index"],"x1":r["x1"],"y1":r["y1"],"x2":r["x2"],"y2":r["y2"],
                                "rgb_local_raw":b["flags"]["raw"],"rgb_local_dim":b["flags"]["matched_dim"],
                                "rgb_prior_dependent_raw":b["flags"]["raw_dependent"],
                                "native_false_fire":len(old_local),"perturbed_false_fire":len(new_local),
                                "native_max_false_score":max(old_local,default=0.),"perturbed_max_false_score":max(new_local,default=0.),
                                "category_bg_margin":float(margins["bg"][b["offset"]])})
                        frame_counts.append({"layout":name,"condition":condition,"rgb":image,
                            "native_fire_hits":sum(targets[by_identity[image,j]]["label"]=="fire" for j in native_hits),
                            "fire_hits":sum(targets[by_identity[image,j]]["label"]=="fire" for j in current),
                            "native_person_hits":sum(targets[by_identity[image,j]]["label"]=="person" for j in native_hits),
                            "person_hits":sum(targets[by_identity[image,j]]["label"]=="person" for j in current),
                            "native_fire_fp":sum(x[0]=="fire" for x in native_fp),"fire_fp":sum(x[0]=="fire" for x in current_fp),
                            "native_person_fp":sum(x[0]=="person" for x in native_fp),"person_fp":sum(x[0]=="person" for x in current_fp)})
                count_frames+=len(prepared_info)
                print(f"{name}: {count_frames}/{len(frames)} frames",flush=True)
        checks.append({"layout":name,"frames":count_frames,"head_max_abs_error":maximum_head_error,
                       "native_detection_mismatches":native_mismatches,"projection_invariant_max_error":projection_error,
                       "probe_axis_reconstruction":"exact original predictions"})
        csvout(folder/"target_effects.csv",group_cases)
        csvout(folder/"background_effects.csv",group_bg)
        all_cases.extend(group_cases);all_background.extend(group_bg)
        del model
        torch.cuda.empty_cache()
        print("COMPLETE",name,flush=True)
    csvout(output/"target_effects.csv",all_cases)
    csvout(output/"background_effects.csv",all_background)
    csvout(output/"frame_counts.csv",frame_counts)
    summaries=[]
    selectors={
        "recovered_fire69":lambda r:r["fire_69"] and r["native_hit"],
        "newly_recovered_fire69":lambda r:r["fire_69"] and r["native_hit"] and not r["parent_hit"],
        "probe_improved_recovered_fire69":lambda r:r["fire_69"] and r["native_hit"] and (r["probe_bg_improved"] or r["probe_pair_improved"]),
        "stable_fire":lambda r:r["label"]=="fire" and r["stable_control"],
        "recovered_person33":lambda r:r["low_33"] and r["native_hit"],
        "rgb_local_fire_raw":lambda r:r["label"]=="fire" and r["rgb_local_raw"],
        "rgb_local_fire_dim":lambda r:r["label"]=="fire" and r["rgb_local_dim"],
        "rgb_prior_dependent_fire_raw":lambda r:r["label"]=="fire" and r["rgb_prior_dependent_raw"],
    }
    for name in GROUPS:
        for condition in conditions:
            for cohort,select_case in selectors.items():
                data=[r for r in all_cases if r["layout"]==name and r["condition"]==condition and select_case(r)]
                if not data:
                    continue
                lost=[r for r in data if r["native_hit"] and not r["perturbed_hit"]]
                cause=Counter("either" if r["restore_scores_hit"] and r["restore_boxes_hit"] else
                              "scores" if r["restore_scores_hit"] else "boxes" if r["restore_boxes_hit"] else "joint" for r in lost)
                summaries.append({"layout":name,"condition":condition,"cohort":cohort,"targets":len(data),
                    "native_hits":sum(r["native_hit"] for r in data),"perturbed_hits":sum(r["perturbed_hit"] for r in data),
                    "lost":len(lost),"new_hits":sum(not r["native_hit"] and r["perturbed_hit"] for r in data),
                    "score_delta_median":median(r["score_delta"] for r in data),"iou_delta_median":median(r["iou_delta"] for r in data),
                    "score_only_rescues":cause["scores"],"box_only_rescues":cause["boxes"],
                    "either_rescues":cause["either"],"joint_needed":cause["joint"]})
    csvout(output/"cohort_summary.csv",summaries)
    manifest={"source":str(SOURCE),"spatial_source":str(SPATIAL),"smoke_test":args.check,"gpu_uuid":uuid,"pid":os.getpid(),
        "script_sha256":sha256(Path(__file__)),"weights":{n:archives[n].manifest() for n in GROUPS},"checks":checks,
        "conditions":conditions,"fixed_thresholds":{n:points[n] for n in GROUPS},
        "category_intervention":"Remove half/all TRAIN fire/background and fire/person directions jointly, using Euclidean and TRAIN-variance-weighted projections. In both metrics three orthogonal rank-two controls preserve probe projections and exactly match raw perturbation norm per location.",
        "comparison":"Class erasure changes a probe-associated direction, not a complete isolated semantic variable. RGB/IR shifts test spatial-content and correspondence dependence.",
        "scope":"Selected TEST frames and enriched cohorts; all original annotations included. Fixed native working points; not full-TEST COCO/AP or refitted false-positive budgets.",
        "limits":["Independent model training and architecture remain confounded.",
                  "Probe directions trained on GT ROI averages differ from native detection-head readout.",
                  "Background ROI false fires use unmatched fire boxes whose centers fall inside the sampled ROI.",
                  "Random controls preserve perturbation norm and probe projection, not all feature distribution properties.",
                  "Counts of selected conditional cohorts are not population rates."]}
    (output/"summary.json").write_text(json.dumps({"manifest":manifest,"cohort_summary":summaries},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("OUTPUT",output,flush=True)


if __name__=="__main__":
    main()
