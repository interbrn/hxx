"""Summarize per-target category readability, modality use, and detection outcomes."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/"cross_modal_bmobg0xv"
def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def flag(row,key):
    return row[key]=="True"
rows=read(OUTPUT/"per_target_semantic_detection_link.csv")
regions=read(OUTPUT/"test_regions.csv")
indices={(r["rgb"],int(r["target_index"])):i for i,r in enumerate(regions) if int(r["label"])<2}
groups=json.loads((OUTPUT/"manifest.json").read_text())["groups"]
preds={(name,mode):np.load(OUTPUT/f"{name}_{mode}_predictions.npz") for name in groups for mode in ("raw","matched_dim")}
for r in rows:
    i=indices[r["rgb"],int(r["target_index"])]
    correct=int(r["label"]=="person")
    for mode in ("raw","matched_dim"):
        r[mode+"_pair_parent_fused_recognized"]=bool(preds[r["parent"],mode]["FUSED_"+r["stage"]+"__fire_person"][i]==correct)
        for v in ("RGB","IR","JOINT","FUSED"):
            r[mode+"_pair_"+v.lower()+"_recognized"]=bool(preds[r["model"],mode][v+"_"+r["stage"]+"__fire_person"][i]==correct)
    for key in list(r):
        if r[key] in ("True","False"):
            r[key]=r[key]=="True"
with (OUTPUT/"per_target_category_detection_link.csv").open("w",encoding="utf-8-sig",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
summaries=[]
for name in groups:
    data=[r for r in rows if r["model"]==name]
    if not data:
        continue
    selectors={
       "recovered_fire69":lambda r:r["lost_fire_69"] and r["layout_hit"],
       "still_missed_fire69":lambda r:r["lost_fire_69"] and not r["layout_hit"],
       "recovered_person33":lambda r:r["low_33"] and r["layout_hit"],
       "still_missed_person33":lambda r:r["low_33"] and not r["layout_hit"],
       "selected_gained_vs_parent":lambda r:r["outcome_vs_parent"]=="gained",
       "selected_lost_vs_parent":lambda r:r["outcome_vs_parent"]=="lost",
    }
    for cohort,select in selectors.items():
        subset=[r for r in data if select(r)]
        for mode in ("raw","matched_dim"):
            bg_old,bg_new=mode+"_parent_fused_recognized",mode+"_fused_recognized"
            pair_old,pair_new=mode+"_pair_parent_fused_recognized",mode+"_pair_fused_recognized"
            corrected=lambda r:(not r[bg_old] and r[bg_new]) or (not r[pair_old] and r[pair_new])
            summaries.append({"model":name,"parent":data[0]["parent"],"stage":data[0]["stage"],"cohort":cohort,"mode":mode,
               "targets":len(subset),"background_probe_corrected":sum(not r[bg_old] and r[bg_new] for r in subset),
               "class_pair_probe_corrected":sum(not r[pair_old] and r[pair_new] for r in subset),
               "either_probe_corrected":sum(corrected(r) for r in subset),
               "both_probes_already_correct_in_parent":sum(r[bg_old] and r[pair_old] for r in subset),
               "tested_added_stage_coarsening":sum(r["coarsening_tested"] for r in subset),
               "lost_after_added_stage_coarsening":sum(r["lost_after_added_stage_coarsening"] for r in subset),
               "probe_corrected_and_coarsening_lost":sum(corrected(r) and r["lost_after_added_stage_coarsening"] for r in subset),
               "joint_pair_correct_rgb_wrong":sum(r[mode+"_pair_joint_recognized"] and not r[mode+"_pair_rgb_recognized"] for r in subset),
               "joint_pair_correct_ir_wrong":sum(r[mode+"_pair_joint_recognized"] and not r[mode+"_pair_ir_recognized"] for r in subset)})
with (OUTPUT/"category_detection_cohorts.csv").open("w",encoding="utf-8-sig",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(summaries[0]))
    writer.writeheader()
    writer.writerows(summaries)
contrasts=read(OUTPUT/"modality_paired_contrasts.csv")
stage_for={"A_P2cross":"P2","B":"P3","P2P4_cross":"P4","P2P5_cross":"P5","K_P2cross":"P3","J_P2cross":"P5"}
focus=[{k:(float(v) if k in ("treatment_ba","reference_ba","delta_pp","video_ci_low","video_ci_high") else v) for k,v in r.items()}
    for r in contrasts if r["model"] in stage_for and r["stage"]==stage_for[r["model"]]]
result={"scope":"Given-location TEST ROI readouts and archived same-FP detector outcomes. No causal fraction of AP is estimated.",
        "focus_modality_contrasts":focus,"category_detection_cohorts":summaries,
        "reproduction":json.loads((OUTPUT/"reproduction.json").read_text())}
(OUTPUT/"mechanism_followup.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps([r for r in summaries if r["mode"]=="raw" and r["cohort"] in ("recovered_fire69","recovered_person33")],ensure_ascii=False))
print("Completed:",OUTPUT/"mechanism_followup.json")
