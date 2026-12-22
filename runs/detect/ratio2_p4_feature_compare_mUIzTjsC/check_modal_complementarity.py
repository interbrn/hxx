"""Check modality complementarity and link probe changes to archived detections."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import subprocess
from tempfile import mkdtemp

import probe_cross_layout_semantics as old
import evaluate_cross_layouts as archives_io
from evaluate_multi_cross_layouts import MISSING, loader_for
from probe_fixed_r1_person_features import write_csv
from evaluate_ab_cocoeval import write_json
from check_cross_branch_recovery import get_cases
from compare_semantic_probes import COMPARISONS
from tools.ratio2_complement_runtime import configure_cuda_visibility, check_cuda_visibility

SOURCE = old.BASE / "cross_semantic_arnzbpd2"
STAGES = ("P2", "P3", "P4", "P5")
VARIANTS = ("RGB", "IR", "JOINT", "FUSED")
DIMS = {"P2":16, "P3":32, "P4":32, "P5":32}


def fingerprint(row):
    return (row["rgb"], int(row["target_index"]), int(row["label"]),
            *(float(row[key]) for key in ("x1","y1","x2","y2")))


def extract(archive, model, device, output, selections, low, fire, check):
    import numpy as np
    import torch
    import torch.nn.functional as F
    captured, rows, features = {}, {}, {}
    with ExitStack() as stack, torch.inference_mode():
        for stage in STAGES:
            module = model.fusion_convs[stage.lower()]
            def inputs(_module, values, stage=stage):
                captured["RGB_"+stage] = values[0].detach()
                captured["IR_"+stage] = values[1].detach()
            def result(_module, _inputs, value, stage=stage):
                captured["FUSED_"+stage] = value.detach()
            stack.enter_context(module.register_forward_pre_hook(inputs))
            stack.enter_context(module.register_forward_hook(result))
        for split, (path, general, total) in selections.items():
            validator, loader = loader_for(path, archive.data, output, 8, device)
            by_layer = defaultdict(list)
            rows[split] = []
            seen = 0
            for batch in loader:
                batch = validator.preprocess(batch)
                regions, grid, lengths = old.rows_and_grid(validator, batch, general, low, fire)
                rows[split].extend(regions)
                captured.clear()
                model(batch["img"])
                if len(captured) != 12:
                    raise RuntimeError("Missing modality features")
                for key, tensor in captured.items():
                    values = F.grid_sample(tensor.float(), grid, padding_mode="border",
                                           align_corners=False).mean(-1)
                    by_layer[key].append(np.concatenate(
                        [values[i, :, :n].T.cpu().numpy() for i, n in enumerate(lengths)]))
                seen += len(lengths)
            if seen != total:
                raise RuntimeError("Unexpected frame count")
            if not check:
                original = old.read_csv(SOURCE/f"{split}_regions.csv")
                if list(map(fingerprint, rows[split])) != list(map(fingerprint, original)):
                    raise RuntimeError("Shared ROI/annotation order changed")
                if [r["sample"] for r in rows[split]] != [r["sample"]=="True" for r in original]:
                    raise RuntimeError("General sample mask changed")
            features[split] = {key:np.concatenate(value) for key,value in by_layer.items()}
            for stage in STAGES:
                features[split]["JOINT_"+stage] = np.concatenate(
                    [features[split]["RGB_"+stage],features[split]["IR_"+stage]], axis=1)
            print(f"{split}: {seen} frames, {len(rows[split])} shared regions", flush=True)
    return rows, features


def dimension_control(rows, features):
    import numpy as np
    from scipy.linalg import svd
    keep = np.array([r["sample"] for r in rows["train"]])
    reduced = {split:{} for split in features}
    for key in features["train"]:
        train = features["train"][key][keep].astype(np.float64)
        mean, scale = train.mean(0), train.std(0).clip(1e-5)
        d = DIMS[key.rsplit("_",1)[1]]
        if train.shape[1] < d:
            raise RuntimeError(f"{key}: fewer than {d} channels")
        _, _, basis = svd((train-mean)/scale, full_matrices=False, check_finite=True)
        basis = basis[:d].T
        for split in features:
            reduced[split][key] = ((features[split][key]-mean)/scale) @ basis
    return reduced


def paired_delta(a, b, rows, task):
    import numpy as np
    left, right = old.TASKS[task]
    label = np.array([int(r["label"]) for r in rows])
    sample = np.array([bool(r["sample"]) for r in rows])
    videos, ix = np.unique([r["video"] for r in rows], return_inverse=True)
    weights = np.random.default_rng(14).multinomial(
        len(videos), np.full(len(videos),1/len(videos)), size=2000)
    truth = (label==right).astype(int)
    delta = ((a==truth).astype(int)-(b==truth).astype(int))
    num, den = [], []
    point = []
    for c in (left,right):
        mask = sample & (label==c)
        num.append(np.bincount(ix, weights=delta*mask, minlength=len(videos)))
        den.append(np.bincount(ix, weights=mask, minlength=len(videos)))
        point.append(float(delta[mask].mean()))
    sums = weights @ np.array(num).T
    counts = weights @ np.array(den).T
    valid = (counts>0).all(1)
    lo, hi = np.percentile((100*sums[valid]/counts[valid]).mean(1),[2.5,97.5])
    return 100*sum(point)/2, float(lo), float(hi)


def complement_rows(name, mode, metrics, predictions, rows):
    results = []
    for stage in STAGES:
        for task in old.TASKS:
            for treatment, reference in (("JOINT","RGB"),("JOINT","IR"),
                                         ("FUSED","RGB"),("FUSED","IR"),("FUSED","JOINT")):
                a,b = treatment+"_"+stage, reference+"_"+stage
                delta,lo,hi = paired_delta(predictions[a][task],predictions[b][task],rows,task)
                results.append({"model":name,"mode":mode,"stage":stage,"task":task,
                    "treatment":treatment,"reference":reference,
                    "treatment_ba":100*metrics[a][task]["balanced_accuracy"],
                    "reference_ba":100*metrics[b][task]["balanced_accuracy"],
                    "delta_pp":delta,"video_ci_low":lo,"video_ci_high":hi,
                    "treatment_auc":metrics[a][task]["auc"],"reference_auc":metrics[b][task]["auc"]})
    return results


def detection_link(output, reports, predictions, rows):
    import numpy as np
    groups = tuple(reports)
    targets, hits, thresholds = get_cases(groups)
    keys = {(r["rgb"],r["target_index"]): key for key,r in targets.items()}
    interventions = {}
    branch_sources = (
        ("cross_branch_what_3if9i_ng", {"P2P4_cross","K_P2cross"}),
        ("cross_branch_what_389aep3x", {"P2P5_cross"}),
        ("cross_branch_what_mltf9urm", {"P2P5_cross"}),
    )
    for folder, layouts in branch_sources:
        for r in old.read_csv(old.BASE/folder/"branch_cases.csv"):
            if r["layout"] in layouts:
                interventions[r["layout"],r["rgb"],int(r["target_index"]),r["coarsened"]] = r
    details = []
    for name,(parent,stage) in COMPARISONS.items():
        if name not in groups or parent not in groups:
            continue
        for i,row in enumerate(rows):
            if row["label"] not in (0,1):
                continue
            key = keys[row["rgb"],row["target_index"]]
            task = "fire_background" if row["label"]==0 else "person_background"
            was, now = key in hits[parent], key in hits[name]
            state = "gained" if now and not was else "lost" if was and not now else "stable_hit" if now else "stable_miss"
            r = {"model":name,"parent":parent,"stage":stage,"rgb":row["rgb"],
                 "target_index":row["target_index"],"label":"fire" if row["label"]==0 else "person",
                 "video":row["video"],"short_edge":row["short_edge"],
                 "general_sample":row["sample"],"low_33":row["low_33"],"lost_fire_69":row["lost_fire_69"],
                 "outcome_vs_parent":state,"R1_hit":key in hits["R1"],"A_hit":key in hits["A"],
                 "parent_hit":was,"layout_hit":now}
            for mode in ("raw","matched_dim"):
                r[mode+"_parent_fused_recognized"] = bool(predictions[parent][mode]["FUSED_"+stage][task][i]==0)
                for variant in VARIANTS:
                    r[mode+"_"+variant.lower()+"_recognized"] = bool(predictions[name][mode][variant+"_"+stage][task][i]==0)
            intervention = interventions.get((name,row["rgb"],row["target_index"],stage))
            r["coarsening_tested"] = intervention is not None
            r["lost_after_added_stage_coarsening"] = intervention is not None and intervention["native_match"]=="True" and intervention["coarse_match"]=="False"
            r["restoring_scores_rescues"] = intervention is not None and intervention["restore_scores_matches"]=="True"
            r["restoring_boxes_rescues"] = intervention is not None and intervention["restore_boxes_matches"]=="True"
            details.append(r)
    write_csv(output/"per_target_semantic_detection_link.csv", details)
    stats = []
    for name,(parent,stage) in COMPARISONS.items():
        if name not in groups:
            continue
        for label in ("fire","person"):
            for scope in ("all_selected","resolution_loss","low_33","lost_fire_69"):
                subset = [r for r in details if r["model"]==name and r["label"]==label]
                if scope=="resolution_loss":
                    subset = [r for r in subset if r["R1_hit"] and not r["A_hit"]]
                elif scope in ("low_33","lost_fire_69"):
                    subset = [r for r in subset if r[scope]]
                for outcome in ("gained","lost","stable_hit","stable_miss","all"):
                    data = subset if outcome=="all" else [r for r in subset if r["outcome_vs_parent"]==outcome]
                    if not data:
                        continue
                    for mode in ("raw","matched_dim"):
                        old_key,new_key = mode+"_parent_fused_recognized",mode+"_fused_recognized"
                        stats.append({"model":name,"parent":parent,"stage":stage,"label":label,
                            "scope":scope,"outcome_vs_parent":outcome,"mode":mode,"targets":len(data),
                            "parent_fused_recognized":sum(r[old_key] for r in data),
                            "fused_recognized":sum(r[new_key] for r in data),
                            "probe_corrected":sum(not r[old_key] and r[new_key] for r in data),
                            "probe_regressed":sum(r[old_key] and not r[new_key] for r in data),
                            "rgb_recognized":sum(r[mode+"_rgb_recognized"] for r in data),
                            "ir_recognized":sum(r[mode+"_ir_recognized"] for r in data),
                            "joint_recognized":sum(r[mode+"_joint_recognized"] for r in data),
                            "joint_correct_rgb_wrong":sum(r[mode+"_joint_recognized"] and not r[mode+"_rgb_recognized"] for r in data),
                            "joint_correct_ir_wrong":sum(r[mode+"_joint_recognized"] and not r[mode+"_ir_recognized"] for r in data),
                            "tested_added_stage_coarsening":sum(r["coarsening_tested"] for r in data),
                            "lost_after_added_stage_coarsening":sum(r["lost_after_added_stage_coarsening"] for r in data),
                            "probe_corrected_and_coarsening_lost":sum(not r[old_key] and r[new_key] and r["lost_after_added_stage_coarsening"] for r in data)})
    write_csv(output/"probe_detection_cohorts.csv", stats)
    return stats


def run(output, uuid, check, groups):
    import numpy as np
    import torch
    from tools.run_ratio2_extensions import sha256
    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid,torch.cuda.device_count())
    device = torch.device("cuda:0" if uuid else "cpu")
    archives_io.LAYOUTS.update(MISSING)
    archives = archives_io.detector_archives()
    selections,low,fire,hashes = old.split_samples(archives["A"].data,output,check)
    source_manifest = archives_io.read_json(SOURCE/"manifest.json")
    if not check:
        for split,(path,_,_) in selections.items():
            if sha256(path)!=source_manifest["sample_lists_sha256"][split]:
                raise RuntimeError("Changed split sample selection")
        for name in groups:
            if archives[name].manifest()!=source_manifest["weights"][name]:
                raise RuntimeError("Changed checkpoint/data contract")
    manifest = {"source":str(SOURCE),"gpu_uuid":uuid,"groups":groups,"smoke_test":check,
        "splits":hashes,"source_script_sha256":sha256(Path(__file__)),
        "sample_lists_sha256":{s:sha256(v[0]) for s,v in selections.items()},
        "weights":{name:archives[name].manifest() for name in groups},
        "modes":["raw","matched_dim"],"matched_dimensions":DIMS,
        "dimension_control":"For each modality/stage use TRAIN-general-only z-score and PCA, equal dimensions across variants and layouts. Probes fit TRAIN, regularization selected on VAL only.",
        "tasks":old.TASKS,"interpretation":"Within-checkpoint labeled ROI linear readability; joint gains vs each single modality measure accessible complementarity under this probe. Perturbation dependence and detector recovery are reported separately."}
    write_json(output/"manifest.json",manifest)
    all_reports, all_predictions, contrasts, canonical, reproduction = {}, {}, [], None, {}
    for name in groups:
        print(f"GROUP {name}",flush=True)
        model = archives[name].model(device).eval()
        if name in archives_io.LAYOUTS:
            archives_io.verify_routing(name,model)
        rows,features = extract(archives[name],model,device,output,selections,low,fire,check)
        del model
        if uuid:
            torch.cuda.empty_cache()
        if canonical is None:
            canonical = rows
            for split,data in rows.items():
                write_csv(output/f"{split}_regions.csv",data)
        if rows!=canonical:
            raise RuntimeError("Layouts changed shared ROI")
        np.savez_compressed(output/f"{name}_roi_features.npz",**{s+"__"+k:v for s,d in features.items() for k,v in d.items()})
        modes = {"raw":features,"matched_dim":dimension_control(rows,features)}
        all_reports[name], all_predictions[name] = {}, {}
        for mode,values in modes.items():
            report,pred = old.evaluate(rows,values)
            all_reports[name][mode],all_predictions[name][mode] = report,pred
            contrasts.extend(complement_rows(name,mode,report,pred,rows["test"]))
            np.savez_compressed(output/f"{name}_{mode}_predictions.npz",
                **{k+"__"+task:v for k,d in pred.items() for task,v in d.items()})
        if not check:
            original = archives_io.read_json(SOURCE/f"{name}_semantic.json")
            diffs = [abs(all_reports[name]["raw"][layer][task]["balanced_accuracy"]-m["balanced_accuracy"])
                     for layer,d in original.items() for task,m in d.items()]
            reproduction[name] = {"max_abs_ba_difference":max(diffs)}
            if max(diffs) > .005:
                raise RuntimeError(f"Original probes failed reproduction for {name}: {max(diffs)}")
        write_json(output/f"{name}_modal_probes.json",all_reports[name])
        write_csv(output/"modality_paired_contrasts.csv",contrasts)
        write_json(output/"reproduction.json",reproduction)
        print(f"COMPLETE {name}",flush=True)
    stats = detection_link(output,all_reports,all_predictions,canonical["test"]) if not check else []
    write_json(output/"summary.json",{"manifest":manifest,"reports":all_reports,
        "paired_modality_contrasts":contrasts,"detection_link_cohorts":stats,"reproduction":reproduction,
        "limits":["GT ROI pooling tests given-location readability, not full-image detection.",
                  "Independent checkpoint comparisons do not isolate training from architecture.",
                  "Matched PCA controls readout dimension but can discard task signal.",
                  "Intervals resample the current TEST videos, not training seeds.",
                  "No causal share of total AP is assigned to a probe change."]})
    print(f"Completed: {output/'summary.json'}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--gpu",type=int,choices=range(4))
    parser.add_argument("--allow-shared-gpu",action="store_true")
    parser.add_argument("--groups",nargs="+",choices=old.GROUPS,default=list(old.GROUPS))
    args=parser.parse_args()
    uuid=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip() if args.gpu is not None else None
    configure_cuda_visibility(uuid,args.allow_shared_gpu,cpu=uuid is None)
    folder=Path(mkdtemp(prefix="cross_modal_check_" if args.check else "cross_modal_",dir=old.BASE))
    print(f"Output: {folder}",flush=True)
    run(folder,uuid,args.check,args.groups)
