"""Separate input preprocessing, IR execution grid and archived parameter-state effects."""
import argparse,csv,copy,hashlib,json,os,subprocess
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from zoneinfo import ZoneInfo
from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility

BASE=Path(__file__).resolve().parent
LABELS=("fire","person")
CELLS=("R1_Hh","R1_Hl","R1_Ll","A_Hh","A_Hl","A_Ll")
CUTOFF={"fire":.26244789361953735,"person":.2510126531124115}


def log(text):
    print(datetime.now(ZoneInfo("Asia/Shanghai")).strftime("[%Y-%m-%d %H:%M:%S 北京时间] ")+text,flush=True)


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def csvout(path,rows):
    if rows:
        with path.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def state_hash(model):
    h=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        a=value.detach().cpu().contiguous().numpy()
        h.update(name.encode())
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--gpu",type=int,choices=range(4),default=0)
    parser.add_argument("--allow-shared-gpu",action="store_true")
    parser.add_argument("--batch",type=int,default=8)
    args=parser.parse_args()
    uuid=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    configure_cuda_visibility(uuid,args.allow_shared_gpu,cpu=False)
    import cv2,numpy as np,torch
    import torch.nn.functional as F
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils.metrics import box_iou
    from ultralytics.utils.ops import scale_boxes,xywh2xyxy
    from trace_ab import IMAGE_SIZE,associate,load_archives
    from trace_resolution_chain_test import R1,REFERENCE
    from evaluate_multi_cross_layouts import loader_for
    from compare_cross_layouts import group_by_image,to_xyxy
    from probe_cross_layout_semantics import test_focus
    from tools.run_ratio2_extensions import sha256
    torch.set_num_threads(2)
    check_cuda_visibility(uuid,torch.cuda.device_count())
    device=torch.device("cuda:0")
    output=Path(mkdtemp(prefix="detail_grid_state_check_" if args.check else "detail_grid_state_",dir=BASE))
    log(f"OUTPUT {output}; PID {os.getpid()}; 物理GPU0 UUID {uuid}")
    archive=load_archives()["A"]
    source= json.loads((BASE/"cross_layout_all16_C3dLU5/layout_summary.json").read_text())
    reference=json.loads((REFERENCE/"manifest.json").read_text())
    chain=json.loads((BASE/"resolution_chain_test_6xgr2gkz/manifest.json").read_text())
    if sha256(R1)!=chain["R1_weights_sha256"]:
        raise RuntimeError("R1 checkpoint hash changed")
    if archive.manifest()["weights_sha256"]!=reference["weights"]["A"]["weights_sha256"]:
        raise RuntimeError("A checkpoint hash changed")
    test=Path(reference["splits"]["official_test"]["path"])
    if sha256(test)!=chain["test_sha256"]:
        raise RuntimeError("Official TEST list changed")
    gt=json.loads((REFERENCE/"official_test/ground_truth.json").read_text())
    annotations=group_by_image(gt["annotations"])
    image_by_path={r["file_name"]:r for r in gt["images"]}
    old_predictions={g:group_by_image(json.loads(Path(source["source_predictions"][g]).read_text())) for g in ("R1","A")}
    a=archive.model(device).eval()
    original_r1,_=attempt_load_one_weight(str(R1),device=device,fuse=True)
    original_r1.eval()
    if original_r1.names!={0:"fire",1:"person"} or a.names!=original_r1.names:
        raise RuntimeError("Category mapping changed")
    sr,sa=original_r1.state_dict(),a.state_dict()
    if set(sr)!=set(sa) or any(sr[k].shape!=sa[k].shape for k in sr):
        raise RuntimeError("Cannot compare parameters on a common architecture")
    signature=lambda m:[(n,type(v).__name__) for n,v in m.named_modules()]
    if signature(a)!=signature(original_r1):
        raise RuntimeError("Native module topology differs")
    r=copy.deepcopy(a).eval()
    r.load_state_dict(sr,strict=True)
    r.resolution_ratio=1
    models={"R1":r,"A":a}
    initial_hash={g:state_hash(m) for g,m in models.items()}
    if initial_hash["R1"]!=state_hash(original_r1):
        raise RuntimeError("Common architecture failed strict R1 state copy")
    low33,fire69=test_focus()
    prior=read(BASE/"cross_layout_coco_l6puv3dr/per_target_layouts.csv")
    lost53={(x["rgb"],int(x["target_index"])) for x in prior if x["layout"]=="A_P2cross" and x["class"]=="person" and x["R1_hit"]=="True" and x["A_hit"]=="False"}
    if len(lost53)!=53:
        raise RuntimeError("Cannot reproduce 53 lost personnel")
    keys=test.read_text().splitlines()
    if args.check:
        keys=keys[::max(1,len(keys)//8)][:8]
        test=output/"check_frames.txt"
        test.write_text("\n".join(keys)+"\n")
    data={**archive.data,"resolution_ratio":1,"ir_size":[480,640]}
    validator,loader=loader_for(test,data,output,args.batch,device)
    validator.init_metrics(a)
    rgb_root=(Path(data["path"])/data["rgb_dir"]).resolve()
    ir_root=(Path(data["path"])/data["thermal_dir"]).resolve()
    raw_rows,events,frame_rows=[],defaultdict(list),[]
    all_predictions={c:[] for c in CELLS}
    captured={}
    ir_errors,rgb_errors=[],[]
    original_r1_error=None
    route_shapes={}
    discrepancies=[]
    log("设计：两套训练后参数×三条路径；Hh=原读图细节/细网格，Hl=A真实低细节/细网格，Ll=同份低细节/粗网格。")
    log("参数包括已融合BN状态。网格路径同时涉及有效感受野和融合对齐；本实验不把它解释成纯格点数量。")
    def matched(pred,prepared):
        pred=validator._prepare_pred(pred,prepared).cpu()
        truth,cls=prepared["bbox"].cpu(),prepared["cls"].cpu()
        results=list(associate(pred,truth,cls,range(len(cls))))
        order=[]
        for c in (0,1):
            ids=torch.where(pred[:,5]==c)[0]
            order.extend(ids[pred[ids,4].argsort(descending=True)].tolist())
        hits={}
        for p,(label,score,index,iou) in zip(order,results):
            if index is not None and score>=CUTOFF[label]:
                hits[int(index)]=(score,iou,pred[p,:4].clone())
        return hits,results,pred

    with ExitStack() as hooks,torch.inference_mode():
        for group,model in models.items():
            def ir_input(_module,inputs,group=group):
                captured[group,"ir_input"]=inputs[0].detach()
            hooks.enter_context(model.backbone_ir[0].register_forward_pre_hook(ir_input))
            def rgb_output(_module,_inputs,value,group=group):
                captured[group,"rgb_p2"]=value.detach()
            index=model.FUSION_LAYER_INDICES["p2"]
            layer=next(m for m in model.backbone_rgb if m.i==index)
            hooks.enter_context(layer.register_forward_hook(rgb_output))
            for stage,index in model.FUSION_LAYER_INDICES.items():
                layer=next(m for m in model.backbone_ir if m.i==index)
                def ir_output(_module,_inputs,value,group=group,stage=stage):
                    captured[group,"ir_"+stage]=tuple(value.shape[-2:])
                hooks.enter_context(layer.register_forward_hook(ir_output))
        for step,batch in enumerate(loader,1):
            batch=validator.preprocess(batch)
            high=batch["img"]
            if tuple(high.shape[-2:])!=IMAGE_SIZE:
                raise RuntimeError("Unexpected padded input size")
            low_inputs=[]
            for image in batch["im_file"]:
                path=Path(image).resolve()
                ir_path=ir_root/path.relative_to(rgb_root)
                raw=cv2.imread(str(ir_path))
                if raw is None:
                    raise RuntimeError(f"Cannot read {ir_path}")
                low=cv2.resize(raw,(320,240),interpolation=cv2.INTER_AREA)
                up=cv2.resize(low,(640,480),interpolation=cv2.INTER_NEAREST)
                low_inputs.append(up[:,:,::-1].transpose(2,0,1).copy())
            low_up=torch.from_numpy(np.stack(low_inputs)).to(device).float()/255
            low=low_up[:,:,::2,::2].contiguous()
            low_canvas=high.clone()
            low_canvas[:,:3]=low_up
            raw_by_cell={}
            rgb_reference={}
            for cell in CELLS:
                group,path=cell.split("_")
                model=models[group]
                model.resolution_ratio=2 if path=="Ll" else 1
                inputs=high if path=="Hh" else low_canvas
                value=model(inputs)
                raw_by_cell[cell]=value[0] if isinstance(value,(tuple,list)) else value
                actual=captured[group,"ir_input"]
                expected=high[:,:3] if path=="Hh" else low if path=="Ll" else low_up
                error=float((actual-expected).abs().max())
                ir_errors.append(error)
                if error>1e-7:
                    raise RuntimeError("IR information equality control failed")
                rgb_value=captured[group,"rgb_p2"]
                if path=="Hh":
                    rgb_reference[group]=rgb_value.clone()
                else:
                    error=float((rgb_value-rgb_reference[group]).abs().max())
                    rgb_errors.append(error)
                    if error>1e-6:
                        raise RuntimeError("RGB branch changed within a fixed parameter state")
                route_shapes[cell]={s:captured[group,"ir_"+s] for s in ("p2","p3","p4","p5")}
            if step==1:
                original_r1.resolution_ratio=1
                native_ref=original_r1(high)
                native_ref=native_ref[0] if isinstance(native_ref,(tuple,list)) else native_ref
                original_r1_error=float((native_ref-raw_by_cell["R1_Hh"]).abs().max())
                if original_r1_error>2e-5:
                    raise RuntimeError("Common architecture failed native R1 identity")
                del original_r1
                apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid","--format=csv,noheader"],text=True)
                if not any(line.split(",")[0].strip()==str(os.getpid()) and uuid in line for line in apps.splitlines()):
                    raise RuntimeError("GPU PID/UUID mismatch")
                log(f"共同结构原R1重放最大差 {original_r1_error}; 参数键 {len(sa)}; 网格 {route_shapes}")
            post={cell:validator.postprocess(raw.clone()) for cell,raw in raw_by_cell.items()}
            for bi,image in enumerate(batch["im_file"]):
                image=str(Path(image).resolve())
                prepared=validator._prepare_batch(bi,batch)
                if tuple(prepared["ori_shape"])!=IMAGE_SIZE or tuple(prepared["imgsz"])!=IMAGE_SIZE:
                    raise RuntimeError("RGB annotation geometry changed")
                image_id=image_by_path[image]["id"]
                expected=annotations[image_id]
                if len(expected)!=len(prepared["cls"]):
                    raise RuntimeError("Annotation count changed")
                for j,item in enumerate(expected):
                    if int(prepared["cls"][j])!=item["category_id"]-1 or max(abs(float(prepared["bbox"][j,k])-to_xyxy(item["bbox"])[k]) for k in range(4))>.002:
                        raise RuntimeError("Annotation identity changed")
                truth=prepared["bbox"]
                classes=prepared["cls"].long()
                observation={}
                for cell,raw in raw_by_cell.items():
                    hit,ev,after=matched(post[cell][bi],prepared)
                    boxes=scale_boxes(prepared["imgsz"],xywh2xyxy(raw[bi,:4].T),prepared["ori_shape"],ratio_pad=prepared["ratio_pad"])
                    overlap=box_iou(boxes,truth)
                    observation[cell]=(hit,boxes,overlap,raw[bi,4:],after)
                    for label,score,index,iou in ev:
                        events[cell,label].append((score,(image_id,int(index)) if index is not None else None,iou))
                    frame_rows.append({"cell":cell,"rgb":image,"image_id":image_id,
                        **{label+"_hits":sum(int(classes[j])==c for j in hit) for c,label in enumerate(LABELS)},
                        **{label+"_fp":sum(l==label and target is None and score>=CUTOFF[label] for l,score,target,_ in ev) for label in LABELS}})
                    for pred in after.tolist():
                        x1,y1,x2,y2,score,c=pred
                        all_predictions[cell].append({"image_id":image_id,"category_id":int(c)+1,"bbox":[x1,y1,x2-x1,y2-y1],"score":score})
                for group,cell in (("R1","R1_Hh"),("A","A_Ll")):
                    old=torch.tensor([(*to_xyxy(p["bbox"]),p["score"],p["category_id"]-1) for p in old_predictions[group][image_id]],dtype=torch.float32).reshape(-1,6)
                    old_hits={int(index) for label,score,index,_ in associate(old,truth.cpu(),classes.cpu(),range(len(classes))) if index is not None and score>=CUTOFF[label]}
                    new_hits=set(observation[cell][0])
                    for j in old_hits^new_hits:
                        discrepancies.append({"cell":cell,"rgb":image,"target_index":j,"old_hit":j in old_hits,"new_hit":j in new_hits})
                for j,label_id in enumerate(classes.tolist()):
                    identity=(image,j)
                    refs={}
                    for ref,cell in (("R1","R1_Hh"),("A","A_Ll")):
                        hit,boxes,overlap,scores,_=observation[cell]
                        eligible=overlap[:,j]>=.5
                        anchor=int(scores[label_id].masked_fill(~eligible,-1).argmax() if eligible.any() else overlap[:,j].argmax())
                        selection="best_qualified_raw" if eligible.any() else "best_iou_raw"
                        if j in hit:
                            sc,_,box=hit[j]
                            distance=(boxes-box.to(device)[None]).abs().amax(1)+100*(scores[label_id]-sc).abs()
                            anchor=int(distance.argmin())
                            if float((boxes[anchor]-box.to(device)).abs().max())>.005:
                                raise RuntimeError("Could not align a kept detection to an anchor")
                            selection="actual_kept_prediction"
                        refs[ref]=(anchor,selection)
                    for ref,(anchor,selection) in refs.items():
                        for cell in CELLS:
                            hit,boxes,overlap,scores,_=observation[cell]
                            qualified=overlap[:,j]>=.5
                            best=float(scores[label_id][qualified].max()) if qualified.any() else None
                            gt_box=truth[j].tolist()
                            raw_rows.append({"cell":cell,"weight_state":cell.split("_")[0],"path":cell.split("_")[1],
                                "reference":ref,"selection":selection,"anchor":anchor,"rgb":image,"image_id":image_id,
                                "target_index":j,"class":LABELS[label_id],"video":Path(image).stem.split("_frame_")[0],
                                "short_edge":min(gt_box[2]-gt_box[0],gt_box[3]-gt_box[1]),
                                "low33":identity in low33,"lost53":identity in lost53,"fire69":identity in fire69,
                                "score":float(scores[label_id,anchor]),"iou":float(overlap[anchor,j]),
                                "best_qualified_score":best,"qualified_raw_boxes":int(qualified.sum()),
                                "detected":j in hit,"matched_score":hit[j][0] if j in hit else None,
                                "matched_iou":hit[j][1] if j in hit else None})
            if step==1 or step%20==0 or step==len(loader):
                log(f"进度 batch {step}/{len(loader)}; frames {min(step*args.batch,len(keys))}/{len(keys)}; 六格均已执行")
    final_hash={g:state_hash(m) for g,m in models.items()}
    if final_hash!=initial_hash:
        raise RuntimeError("Trained parameters or persistent buffers changed during the factorial")
    if not args.check:
        expected33={g:sum(r["low33"] and r["cell"]==cell and r["reference"]=="R1" and r["detected"] for r in raw_rows) for g,cell in (("R1","R1_Hh"),("A","A_Ll"))}
        if expected33!={"R1":33,"A":0}:
            raise RuntimeError(f"33-person native baseline reproduction changed: {expected33}")
        if len(discrepancies)>4:
            raise RuntimeError(f"Too many archived native detection differences: {len(discrepancies)}")
    csvout(output/"paired_target_positions.csv",raw_rows)
    csvout(output/"frame_counts.csv",frame_rows)
    csvout(output/"native_reproduction_differences.csv",discrepancies)
    from run import at_budget
    summaries=[]
    primary=[r for r in raw_rows if r["reference"]=="R1"]
    for cell in CELLS:
        for label in LABELS:
            scores=events[cell,label]
            for cohort in ("all","low33","lost53","fire69","video2_people"):
                rows=[r for r in primary if r["cell"]==cell and r["class"]==label and
                    (cohort=="all" or r.get(cohort,False) or cohort=="video2_people" and r["class"]=="person" and r["video"]=="video2")]
                if rows:
                    summaries.append({"cell":cell,"class":label,"cohort":cohort,"targets":len(rows),
                        "detected":sum(r["detected"] for r in rows),"median_same_anchor_score":float(np.median([r["score"] for r in rows])),
                        "median_same_anchor_iou":float(np.median([r["iou"] for r in rows]))})
        with (output/f"{cell}_predictions.json").open("w") as f:
            json.dump(all_predictions[cell],f)
    csvout(output/"cell_summary.csv",summaries)
    equal_fp={}
    for label,budget in (("person",270),("fire",413)):
        equal_fp[label]={}
        for cell in CELLS:
            point,hit=at_budget(events[cell,label],budget)
            equal_fp[label][cell]={**point,"target_keys":[list(k) for k in hit]}
    manifest={"smoke_test":args.check,"gpu_uuid":uuid,"pid":os.getpid(),"batch":args.batch,"frames":len(keys),
        "script_sha256":sha256(Path(__file__)),"test_sha256":chain["test_sha256"],
        "weights":{"R1":{"path":str(R1),"sha256":sha256(R1)},"A":archive.manifest()},
        "common_parameter_schema_keys":len(sa),"initial_state_sha256":initial_hash,"final_state_sha256":final_hash,
        "common_architecture_R1_raw_max_error":original_r1_error,
        "max_IR_input_control_error":max(ir_errors),"max_within_state_RGB_P2_error":max(rgb_errors),
        "route_IR_native_shapes":route_shapes,"native_reproduction_differences":discrepancies,"fixed_thresholds":CUTOFF,
        "design":{"Hh":"R1 original full-canvas IR preprocessing, ratio1 execution",
                  "Hl":"actual A CV2 INTER_AREA uint8 low IR then nearest repeat, ratio1 execution",
                  "Ll":"exact same low information, ratio2 execution yielding low IR before first convolution"},
        "limits":["Grid execution includes receptive-field-in-RGB-coordinates and interpolation/alignment effects, not just cell count.",
                  "The Hh-Hl contrast includes the actual native image-resampling/quantization preprocessing.",
                  "Trained parameter-state contrast includes learned weights and folded BN state; does not isolate training recipe or initialization causes.",
                  "Factor effects are conditional and may interact; no unique additive causal percentages.",
                  "Off-native parameter/grid combinations are frozen counterfactual execution, not separately trained models.",
                  "Fixed-threshold analyses are primary; equal-FP points selected on TEST are diagnostic only."]}
    with (output/"summary.json").open("w") as f:
        json.dump({"manifest":manifest,"cells":summaries,"equal_fp":equal_fp},f,ensure_ascii=False)
    log(f"全部完成 OUTPUT {output}; 预测、逐目标、参数/输入不变性验证和结果已保存")


if __name__=="__main__":
    main()
