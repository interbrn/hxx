"""Test frozen fusion readout dependence on RGB/IR spatial content."""
import argparse,csv,json,os,subprocess
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp
from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility

BASE=Path(__file__).resolve().parent
SOURCE=BASE/"cross_modal_bmobg0xv"
STAGES={"A_P2cross":("P4","P5"),"P2P4_cross":("P4",),"P2P5_cross":("P5",)}
CONDITIONS=("native","rgb_half","rgb_quarter","ir_half","ir_quarter","both_half")


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def csvout(path,rows):
    if rows:
        with path.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",type=int,choices=range(4),default=0)
    parser.add_argument("--allow-shared-gpu",action="store_true")
    args=parser.parse_args()
    uuid=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    configure_cuda_visibility(uuid,args.allow_shared_gpu,cpu=False)
    import numpy as np,torch
    import torch.nn.functional as F
    from scipy.linalg import svd
    import probe_cross_layout_semantics as probes
    import evaluate_cross_layouts as archive_io
    from evaluate_multi_cross_layouts import MISSING,loader_for
    from check_modal_complementarity import fingerprint
    from tools.run_ratio2_extensions import sha256
    torch.set_num_threads(2)
    check_cuda_visibility(uuid,torch.cuda.device_count())
    device=torch.device("cuda:0")
    output=Path(mkdtemp(prefix="modal_spatial_use_",dir=BASE))
    metadata={s:read(SOURCE/f"{s}_regions.csv") for s in ("train","val","test")}
    general={r["rgb"] for r in metadata["test"] if r["sample"]=="True"}
    low,fire=probes.test_focus()
    archive_io.LAYOUTS.update(MISSING)
    archives=archive_io.detector_archives()
    source_manifest=archive_io.read_json(SOURCE/"manifest.json")
    for name in STAGES:
        if archives[name].manifest()!=source_manifest["weights"][name]:
            raise RuntimeError("Checkpoint contract changed")
    outcomes=read(SOURCE/"per_target_category_detection_link.csv")
    labels={s:np.array([int(r["label"]) for r in rows]) for s,rows in metadata.items()}
    samples={s:np.array([r["sample"]=="True" for r in rows]) for s,rows in metadata.items()}
    label=labels["test"]
    videos=np.array([r["video"] for r in metadata["test"]])
    summaries,cohorts,checks=[],[],[]
    saved_predictions={}
    print(f"Output: {output}\nPID: {os.getpid()}\nGPU UUID: {uuid}",flush=True)
    def reduced(features,key):
        train=features["train"][key][samples["train"]].astype(np.float64)
        mean,scale=train.mean(0),train.std(0).clip(1e-5)
        _,_,basis=svd((train-mean)/scale,full_matrices=False,check_finite=True)
        basis=basis[:32].T
        return lambda x:((x-mean)/scale)@basis
    def summarize(mask,truth,native,current):
        block,ix=np.unique(videos[mask],return_inverse=True)
        y=truth[mask]
        counts=np.stack([np.bincount(ix,weights=(y==c),minlength=len(block)) for c in (0,1)],1)
        difference=(current[mask]==y).astype(int)-(native[mask]==y).astype(int)
        nums=np.stack([np.bincount(ix,weights=difference*(y==c),minlength=len(block)) for c in (0,1)],1)
        weights=np.random.default_rng(314).multinomial(len(block),np.full(len(block),1/len(block)),size=5000)
        den=weights@counts
        valid=(den>0).all(1)
        boot=100*((weights[valid]@nums)/den[valid]).mean(1)
        return float(100*(nums.sum(0)/counts.sum(0)).mean()),[float(z) for z in np.percentile(boot,[2.5,97.5])]
    for name,stages in STAGES.items():
        print("GROUP",name,flush=True)
        model=archives[name].model(device).eval()
        archive_io.verify_routing(name,model)
        apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid","--format=csv,noheader"],text=True)
        if not any(line.split(",")[0].strip()==str(os.getpid()) and uuid in line for line in apps.splitlines()):
            raise RuntimeError("GPU PID/UUID mismatch")
        validator,loader=loader_for(SOURCE/"test_frames.txt",archives[name].data,output,8,device)
        captured={}
        by_key=defaultdict(list)
        rows=[]
        identity_max=0.
        with torch.inference_mode():
            for batch in loader:
                batch=validator.preprocess(batch)
                records,grid,lengths=probes.rows_and_grid(validator,batch,general,low,fire)
                rows.extend(records)
                captured.clear()
                with ExitStack() as hooks:
                    for stage in stages:
                        module=model.fusion_convs[stage.lower()]
                        def pre(_module,args,stage=stage):
                            captured[stage,"inputs"]=tuple(x.detach() for x in args)
                        def post(_module,_args,value,stage=stage):
                            captured[stage,"native"]=value.detach()
                        hooks.enter_context(module.register_forward_pre_hook(pre))
                        hooks.enter_context(module.register_forward_hook(post))
                    model(batch["img"])
                for stage in stages:
                    rgb,ir=captured[stage,"inputs"]
                    module=model.fusion_convs[stage.lower()]
                    native=captured[stage,"native"]
                    identity=module(rgb,ir)
                    identity_max=max(identity_max,float((identity-native).abs().max()))
                    def shift(x,divisor):
                        return torch.roll(x,(x.shape[-2]//divisor,x.shape[-1]//divisor),dims=(-2,-1))
                    maps={"native":native,"rgb_half":module(shift(rgb,2),ir),
                          "rgb_quarter":module(shift(rgb,4),ir),"ir_half":module(rgb,shift(ir,2)),
                          "ir_quarter":module(rgb,shift(ir,4)),"both_half":module(shift(rgb,2),shift(ir,2))}
                    for condition,feature in maps.items():
                        sampled=F.grid_sample(feature.float(),grid,padding_mode="border",align_corners=False).mean(-1)
                        by_key[stage,condition].append(np.concatenate([sampled[i,:,:n].T.cpu().numpy() for i,n in enumerate(lengths)]))
                if len(rows)%400<40:
                    print(f"{name}: {len(rows)} ROI records",flush=True)
        if list(map(fingerprint,rows))!=list(map(fingerprint,metadata["test"])):
            raise RuntimeError("TEST ROI or annotation order changed")
        if identity_max>1e-5:
            raise RuntimeError("Fusion-module identity replay failed")
        features=np.load(SOURCE/f"{name}_roi_features.npz")
        report=archive_io.read_json(SOURCE/f"{name}_modal_probes.json")
        native_predictions={m:np.load(SOURCE/f"{name}_{m}_predictions.npz") for m in ("raw","matched_dim")}
        counter={key:np.concatenate(value) for key,value in by_key.items()}
        np.savez_compressed(output/f"{name}_counterfactual_features.npz",**{s+"__"+c:x for (s,c),x in counter.items()})
        for stage in stages:
            layer="FUSED_"+stage
            original={s:{layer:features[s+"__"+layer]} for s in ("train","val","test")}
            max_error=float(np.max(np.abs(counter[stage,"native"]-original["test"][layer])))
            if max_error>1e-4:
                raise RuntimeError(f"Native frozen features changed: {name}/{stage}/{max_error}")
            transform=reduced(original,layer)
            for mode in ("raw","matched_dim"):
                mapper=(lambda x:x) if mode=="raw" else transform
                for task,(left,right) in probes.TASKS.items():
                    train_mask=samples["train"]&np.isin(labels["train"],[left,right])
                    probe=probes.fit(mapper(original["train"][layer])[train_mask],
                        (labels["train"][train_mask]==right).astype(int),report[mode][layer][task]["alpha"])
                    preds={c:(probe(mapper(counter[stage,c]))>=0).astype(int) for c in CONDITIONS}
                    old=native_predictions[mode][layer+"__"+task]
                    flips=int((preds["native"]!=old).sum())
                    checks.append({"model":name,"stage":stage,"mode":mode,"task":task,
                                   "feature_max_abs_error":max_error,"identity_max_abs_error":identity_max,"native_prediction_flips":flips})
                    if flips:
                        raise RuntimeError("Frozen readout failed exact native prediction replay")
                    truth=(label==right).astype(int)
                    mask=samples["test"]&np.isin(label,[left,right])
                    native_ok=preds["native"]==truth
                    rgb_ok=native_predictions[mode]["RGB_"+stage+"__"+task]==truth
                    ir_ok=native_predictions[mode]["IR_"+stage+"__"+task]==truth
                    for condition in CONDITIONS:
                        delta,ci=summarize(mask,truth,preds["native"],preds[condition])
                        summaries.append({"model":name,"stage":stage,"mode":mode,"task":task,"condition":condition,
                            "regions":int(mask.sum()),"delta_ba_pp":delta,"video_ci_low":ci[0],"video_ci_high":ci[1],
                            "new_errors":int((mask&native_ok&(preds[condition]!=truth)).sum()),
                            "corrected_errors":int((mask&~native_ok&(preds[condition]==truth)).sum())})
                        saved_predictions[name,stage,mode,task,condition]=preds[condition]
                    definitions={"rgb_correct_ir_wrong_fused_correct":mask&rgb_ok&~ir_ok&native_ok,
                                 "ir_correct_rgb_wrong_fused_correct":mask&ir_ok&~rgb_ok&native_ok,
                                 "both_single_correct_fused_correct":mask&rgb_ok&ir_ok&native_ok,
                                 "both_single_wrong_fused_correct":mask&~rgb_ok&~ir_ok&native_ok}
                    for cohort,use in definitions.items():
                        for c,clabel in ((None,"all"),(left,"left"),(right,"right")):
                            chosen=use if c is None else use&(label==c)
                            row={"model":name,"stage":stage,"mode":mode,"task":task,"cohort":cohort,"class_side":clabel,
                                 "regions":int(chosen.sum())}
                            for condition in CONDITIONS[1:]:
                                row["lost_after_"+condition]=int((chosen&(preds[condition]!=truth)).sum())
                            row["lost_after_both_rgb_shifts"]=int((chosen&(preds["rgb_half"]!=truth)&(preds["rgb_quarter"]!=truth)).sum())
                            row["lost_after_both_ir_shifts"]=int((chosen&(preds["ir_half"]!=truth)&(preds["ir_quarter"]!=truth)).sum())
                            cohorts.append(row)
        del model
        torch.cuda.empty_cache()
        print("COMPLETE",name,flush=True)
    contrasts=[]
    for name,stage in (("P2P4_cross","P4"),("P2P5_cross","P5")):
        for mode in ("raw","matched_dim"):
            for task,(left,right) in probes.TASKS.items():
                mask=samples["test"]&np.isin(label,[left,right])
                truth=(label==right).astype(int)
                for condition in CONDITIONS[1:]:
                    # Positive here means the cross layout loses more BA under the same perturbation.
                    current_native=saved_predictions[name,stage,mode,task,"native"]
                    current=saved_predictions[name,stage,mode,task,condition]
                    parent_native=saved_predictions["A_P2cross",stage,mode,task,"native"]
                    parent=saved_predictions["A_P2cross",stage,mode,task,condition]
                    signed=((current_native==truth).astype(int)-(current==truth).astype(int)-
                            (parent_native==truth).astype(int)+(parent==truth).astype(int))
                    block,ix=np.unique(videos[mask],return_inverse=True)
                    y=truth[mask]
                    counts=np.stack([np.bincount(ix,weights=(y==c),minlength=len(block)) for c in (0,1)],1)
                    num=np.stack([np.bincount(ix,weights=signed[mask]*(y==c),minlength=len(block)) for c in (0,1)],1)
                    weights=np.random.default_rng(314).multinomial(len(block),np.full(len(block),1/len(block)),size=5000)
                    den=weights@counts
                    valid=(den>0).all(1)
                    boot=100*((weights[valid]@num)/den[valid]).mean(1)
                    ci=np.percentile(boot,[2.5,97.5])
                    contrasts.append({"model":name,"parent":"A_P2cross","stage":stage,"mode":mode,"task":task,
                        "condition":condition,"extra_dependence_pp":float(100*(num.sum(0)/counts.sum(0)).mean()),
                        "video_ci_low":float(ci[0]),"video_ci_high":float(ci[1])})
    csvout(output/"spatial_readout_effects.csv",summaries)
    csvout(output/"conditional_spatial_use.csv",cohorts)
    csvout(output/"dependence_change_vs_parent.csv",contrasts)
    csvout(output/"reproduction_checks.csv",checks)
    np.savez_compressed(output/"counterfactual_predictions.npz",**{"__".join(k):v for k,v in saved_predictions.items()})
    manifest={"source":str(SOURCE),"gpu_uuid":uuid,"pid":os.getpid(),"script_sha256":sha256(Path(__file__)),
        "weights":{n:archives[n].manifest() for n in STAGES},"conditions":CONDITIONS,
        "readout":"Original TRAIN-fitted, VAL-selected linear fused-feature probes; original PCA fitted on TRAIN only, no refitting to perturbed examples.",
        "primary":"P2+P4/P4 and P2+P5/P5 fire/background, original channels plus equal-dimension control.",
        "scope":"Frozen fusion-module RGB/IR spatial-content dependence at given GT ROIs. Not single-modality detector AP, not a causal AP decomposition.",
        "limits":["Spatial shifts preserve per-channel values but disrupt content/location pairing; perturbation dependence is not by itself increased information synergy.",
                  "Background sampled outside annotations; TEST is already used for these analyses.",
                  "Current checkpoints and videos only, not detector training-seed stability."]}
    (output/"summary.json").write_text(json.dumps({"manifest":manifest,"effects":summaries,"cohorts":cohorts,
        "contrasts":contrasts,"checks":checks},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("OUTPUT",output,flush=True)


if __name__=="__main__":
    main()
