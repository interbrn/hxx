"""Compare probes on paired TEST regions with video-block uncertainty."""
import argparse
from pathlib import Path

from compare_a_person_p2 import read_csv
from evaluate_ab_cocoeval import write_json
from evaluate_cross_layouts import read_json
from probe_cross_layout_semantics import TASKS
from probe_fixed_r1_person_features import write_csv

COMPARISONS={
    "A_P2cross":("A","P2"),"B":("A","P3"),"P2P4_cross":("A_P2cross","P4"),
    "P2P5_cross":("A_P2cross","P5"),"K_P2cross":("P2P4_cross","P3"),"J_P2cross":("K_P2cross","P5"),
}


def run(output):
    import numpy as np

    summary=read_json(output/"semantic_summary.json")
    rows=read_csv(output/"test_regions.csv")
    labels=np.array([int(x["label"]) for x in rows])
    test_sample=np.array([r["sample"]=="True" for r in rows])
    video=np.array([r["video"] for r in rows])
    _,vindex=np.unique(video,return_inverse=True)
    sample_weights=np.random.default_rng(14).multinomial(
        int(vindex.max()+1),np.bincount(vindex)*0.+1/(vindex.max()+1),size=2000)
    predictions={name:np.load(output/f"{name}_probe_predictions.npz") for name in summary}
    contrasts=[]
    for name,(parent,stage) in COMPARISONS.items():
        for layer in ("IR_"+stage,"FUSED_"+stage,"FUSED_P2","FUSED_P3","FUSED_P4","FUSED_P5"):
            for task,(left,right) in TASKS.items():
                correctly_left=(predictions[name][f"{layer}__{task}"]==0).astype(int)
                compare_left=(predictions[parent][f"{layer}__{task}"]==0).astype(int)
                per_video_delta=[]
                per_video_count=[]
                for label,direction in ((left,1),(right,-1)):
                    use=test_sample&(labels==label)
                    delta=(correctly_left-compare_left)*direction
                    per_video_delta.append(np.bincount(vindex,weights=delta*use))
                    per_video_count.append(np.bincount(vindex,weights=use))
                num=sample_weights@np.array(per_video_delta).T
                den=sample_weights@np.array(per_video_count).T
                paired=np.all(den>0,axis=1)
                ci=np.percentile((100*num[paired]/den[paired]).mean(axis=1),[2.5,97.5])
                r,base=summary[name][layer][task],summary[parent][layer][task]
                contrasts.append({"model":name,"parent":parent,"main_added_stage":stage,"layer":layer,"task":task,
                                  "test_n":sum(r["counts"]),"parent_bal_accuracy":100*base["balanced_accuracy"],
                                  "model_bal_accuracy":100*r["balanced_accuracy"],
                                  "delta_bal_acc_pp":100*(r["balanced_accuracy"]-base["balanced_accuracy"]),
                                  "delta_video_resample_ci_low":float(ci[0]),"delta_video_resample_ci_high":float(ci[1]),
                                  "parent_auc":base["auc"],"model_auc":r["auc"],"delta_auc":r["auc"]-base["auc"]})
    # Keep the first appearance if an entry was both the added stage and part of P2-P5.
    contrasts=list({(r["model"],r["layer"],r["task"]):r for r in contrasts}.values())
    cohort_result=[]
    for cohort,task,column,correct in (("low_score_person_33","person_background","low_33",0),
                                       ("lost_fire_69","fire_background","lost_fire_69",0)):
        use=np.array([r[column]=="True" for r in rows])
        if int(use.sum())!=int(cohort.split("_")[-1]):
            raise RuntimeError(f"Unexpected case count for {cohort}")
        for name in summary:
            for layer in summary[name]:
                hit=predictions[name][f"{layer}__{task}"]==correct
                cohort_result.append({"model":name,"cohort":cohort,"layer":layer,
                                      "positive_regions":int(use.sum()),"recognized":int((use&hit).sum())})
    write_csv(output/"semantic_paired_contrasts.csv",contrasts)
    write_csv(output/"semantic_focus_cohorts.csv",cohort_result)
    write_json(output/"paired_semantic_summary.json",{"contrasts":contrasts,"focus":cohort_result,
        "interpretation":"Paired descriptive video-resampling intervals for the same held-out ROI samples and checkpoints, 2000 resamples; no training-seed replication."})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.output)
