"""Audit incremental complementarity and error exchange in cached modality probes."""
import csv,json
from collections import defaultdict
from pathlib import Path
from tempfile import mkdtemp

BASE=Path(__file__).resolve().parent
SOURCE=BASE/"cross_modal_bmobg0xv"
GROUPS=("A","A_P2cross","B","P2P4_cross","P2P5_cross","K_P2cross","J_P2cross")
TASKS={"fire_background":(0,2),"person_background":(1,2),"fire_person":(0,1)}
COMPARISONS={"A_P2cross":("A","P2"),"B":("A","P3"),"P2P4_cross":("A_P2cross","P4"),
             "P2P5_cross":("A_P2cross","P5"),"K_P2cross":("P2P4_cross","P3"),"J_P2cross":("K_P2cross","P5")}


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path,rows):
    if not rows:
        return
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    import hashlib,numpy as np
    output=Path(mkdtemp(prefix="complement_audit_",dir=BASE))
    regions=read(SOURCE/"test_regions.csv")
    label=np.array([int(r["label"]) for r in regions])
    sample=np.array([r["sample"]=="True" for r in regions])
    videos=np.array([r["video"] for r in regions])
    predictions={(g,m):np.load(SOURCE/f"{g}_{m}_predictions.npz") for g in GROUPS for m in ("raw","matched_dim")}
    reports={g:json.loads((SOURCE/f"{g}_modal_probes.json").read_text()) for g in GROUPS}
    inventory,exchanges,pervideo,comparisons,leaveouts=[],[],[],[],[]
    arrays={}
    for task,(left,right) in TASKS.items():
        mask=sample&np.isin(label,[left,right])
        y=(label[mask]==right).astype(int)
        blocks,ix=np.unique(videos[mask],return_inverse=True)
        counts=np.stack([np.bincount(ix,weights=(y==c),minlength=len(blocks)) for c in (0,1)],axis=1)
        draws=np.random.default_rng(314).multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),size=5000)
        den=draws@counts
        valid=(den>0).all(1)
        draws,den=draws[valid],den[valid]
        def scores(correct,weights=None):
            values=np.stack([np.bincount(ix,weights=correct*(y==c),minlength=len(blocks)) for c in (0,1)],axis=1)
            point=float((values.sum(0)/counts.sum(0)).mean())*100
            boot=100*((draws@values)/den).mean(1)
            lovo=[]
            for j,v in enumerate(blocks):
                n=counts.sum(0)-counts[j]
                a=values.sum(0)-values[j]
                lovo.append(float(100*(a/n).mean()) if (n>0).all() else None)
            return point,boot,lovo,values
        for mode in ("raw","matched_dim"):
            for stage in ("P2","P3","P4","P5"):
                for group in GROUPS:
                    correct={v:predictions[group,mode][v+"_"+stage+"__"+task][mask]==y for v in ("RGB","IR","JOINT","FUSED")}
                    result={v:scores(c) for v,c in correct.items()}
                    arrays[group,mode,stage,task]=result
                    metrics={v:z[0] for v,z in result.items()}
                    for v in metrics:
                        expected=100*reports[group][mode][v+"_"+stage][task]["balanced_accuracy"]
                        if abs(metrics[v]-expected)>1e-9:
                            raise RuntimeError(f"Cached probe changed: {group}/{mode}/{stage}/{task}/{v}")
                    base={"model":group,"mode":mode,"stage":stage,"task":task,"regions":len(y),
                          "videos":len(blocks),"left_regions":int((y==0).sum()),"right_regions":int((y==1).sum()),
                          **{v.lower()+"_ba":a for v,a in metrics.items()}}
                    rgb,ir=correct["RGB"],correct["IR"]
                    base.update({"both_correct":int((rgb&ir).sum()),"rgb_only_correct":int((rgb&~ir).sum()),
                        "ir_only_correct":int((~rgb&ir).sum()),"both_wrong":int((~rgb&~ir).sum()),
                        "joint_vs_best_single_pp":metrics["JOINT"]-max(metrics["RGB"],metrics["IR"]),
                        "fused_vs_best_single_pp":metrics["FUSED"]-max(metrics["RGB"],metrics["IR"])})
                    inventory.append(base)
                    for variant in ("JOINT","FUSED"):
                        for reference in ("RGB","IR"):
                            ok,ref=correct[variant],correct[reference]
                            delta=result[variant][0]-result[reference][0]
                            boot=result[variant][1]-result[reference][1]
                            lo,hi=np.percentile(boot,[2.5,97.5])
                            entry={"model":group,"mode":mode,"stage":stage,"task":task,"variant":variant,"reference":reference,
                                   "rescued_errors":int((ok&~ref).sum()),"new_errors":int((~ok&ref).sum()),
                                   "delta_ba_pp":float(delta),"video_ci_low":float(lo),"video_ci_high":float(hi),
                                   "correct_other_single_reference_wrong":int((correct["IR" if reference=="RGB" else "RGB"]&~ref).sum()),
                                   "rescued_and_other_single_correct":int((ok&~ref&correct["IR" if reference=="RGB" else "RGB"]).sum())}
                            for c,name in ((0,"left"),(1,"right")):
                                use=y==c
                                entry[name+"_rescued"]=int((ok&~ref&use).sum())
                                entry[name+"_new_errors"]=int((~ok&ref&use).sum())
                            exchanges.append(entry)
                    for j,video in enumerate(blocks):
                        rec={"model":group,"mode":mode,"stage":stage,"task":task,"video":str(video),
                             "left_n":int(counts[j,0]),"right_n":int(counts[j,1])}
                        for v,z in result.items():
                            rec[v.lower()+"_ba"]=float(100*(z[3][j]/counts[j]).mean()) if (counts[j]>0).all() else ""
                        pervideo.append(rec)
                for group,(parent,added) in COMPARISONS.items():
                    if added!=stage:
                        continue
                    a=arrays[group,mode,stage,task]
                    b=arrays[parent,mode,stage,task]
                    def append(name,point,boot,lv):
                        lo,hi=np.percentile(boot,[2.5,97.5])
                        comparisons.append({"model":group,"parent":parent,"mode":mode,"stage":stage,"task":task,
                            "quantity":name,"estimate_pp":float(point),"video_ci_low":float(lo),"video_ci_high":float(hi),
                            "lovo_min":min(x for x in lv if x is not None),"lovo_max":max(x for x in lv if x is not None)})
                        for video,value in zip(blocks,lv):
                            leaveouts.append({"model":group,"parent":parent,"mode":mode,"stage":stage,"task":task,
                                              "quantity":name,"left_out_video":str(video),"estimate_pp":value})
                    for variant in ("RGB","IR","JOINT","FUSED"):
                        lv=[x-y if x is not None and y is not None else None for x,y in zip(a[variant][2],b[variant][2])]
                        append(variant+"_improvement",a[variant][0]-b[variant][0],a[variant][1]-b[variant][1],lv)
                    for variant in ("JOINT","FUSED"):
                        for reference in ("RGB","IR"):
                            point=(a[variant][0]-a[reference][0])-(b[variant][0]-b[reference][0])
                            boot=(a[variant][1]-a[reference][1])-(b[variant][1]-b[reference][1])
                            lv=[av-ar-bv+br if all(x is not None for x in (av,ar,bv,br)) else None
                                for av,ar,bv,br in zip(a[variant][2],a[reference][2],b[variant][2],b[reference][2])]
                            append(variant+"_increment_vs_"+reference,point,boot,lv)
                        point=(a[variant][0]-max(a["RGB"][0],a["IR"][0]))-(b[variant][0]-max(b["RGB"][0],b["IR"][0]))
                        boot=(a[variant][1]-np.maximum(a["RGB"][1],a["IR"][1]))-(b[variant][1]-np.maximum(b["RGB"][1],b["IR"][1]))
                        lv=[av-max(ar,ai)-bv+max(br,bi) if all(x is not None for x in (av,ar,ai,bv,br,bi)) else None
                            for av,ar,ai,bv,br,bi in zip(a[variant][2],a["RGB"][2],a["IR"][2],b[variant][2],b["RGB"][2],b["IR"][2])]
                        append(variant+"_increment_vs_best_single",point,boot,lv)
                    if abs((a["JOINT"][0]-b["JOINT"][0])-
                          ((a["IR"][0]-b["IR"][0])+(a["JOINT"][0]-a["IR"][0])-(b["JOINT"][0]-b["IR"][0])))>1e-10:
                        raise RuntimeError("Arithmetic decomposition failed")
    positive_index={(r["rgb"],int(r["target_index"])):i for i,r in enumerate(regions) if int(r["label"])<2}
    targets=read(SOURCE/"per_target_category_detection_link.csv")
    cohorts=[]
    for group in ("P2P4_cross","P2P5_cross"):
        stage=COMPARISONS[group][1]
        data=[r for r in targets if r["model"]==group and r["label"]=="fire"]
        definitions={"all_selected_fire":lambda r:True,
                     "newly_recovered_fire69":lambda r:r["lost_fire_69"]=="True" and r["layout_hit"]=="True" and r["parent_hit"]=="False",
                     "recovered_fire69":lambda r:r["lost_fire_69"]=="True" and r["layout_hit"]=="True",
                     "still_missed_fire69":lambda r:r["lost_fire_69"]=="True" and r["layout_hit"]=="False",
                     "selected_gained_vs_parent":lambda r:r["outcome_vs_parent"]=="gained",
                     "selected_lost_vs_parent":lambda r:r["outcome_vs_parent"]=="lost"}
        for cohort,select in definitions.items():
            subset=[r for r in data if select(r)]
            ix=np.array([positive_index[r["rgb"],int(r["target_index"])] for r in subset],dtype=int)
            for mode in ("raw","matched_dim"):
                ok={v:predictions[group,mode][v+"_"+stage+"__fire_background"][ix]==0 for v in ("RGB","IR","JOINT","FUSED")}
                cohorts.append({"model":group,"mode":mode,"stage":stage,"cohort":cohort,"targets":len(ix),
                    "rgb_only_correct":int((ok["RGB"]&~ok["IR"]).sum()),"ir_only_correct":int((~ok["RGB"]&ok["IR"]).sum()),
                    "both_wrong":int((~ok["RGB"]&~ok["IR"]).sum()),
                    "joint_repairs_ir":int((ok["JOINT"]&~ok["IR"]).sum()),"joint_breaks_ir":int((~ok["JOINT"]&ok["IR"]).sum()),
                    "fused_repairs_ir":int((ok["FUSED"]&~ok["IR"]).sum()),"fused_breaks_ir":int((~ok["FUSED"]&ok["IR"]).sum()),
                    "fused_repairs_ir_rgb_correct":int((ok["FUSED"]&~ok["IR"]&ok["RGB"]).sum())})
    for filename,data in (("modality_error_inventory.csv",inventory),("error_exchange.csv",exchanges),
                          ("incremental_complementarity.csv",comparisons),("per_video.csv",pervideo),
                          ("leave_one_video_out.csv",leaveouts),("detector_recovery_cohorts.csv",cohorts)):
        write_csv(output/filename,data)
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    manifest={"source":str(SOURCE),"code_sha256":digest(Path(__file__)),"training":"No new training, no GPU inference.",
        "prediction_sha256":{f"{g}_{m}":digest(SOURCE/f"{g}_{m}_predictions.npz") for g in GROUPS for m in ("raw","matched_dim")},
        "test_regions_sha256":digest(SOURCE/"test_regions.csv"),"primary":[["P2P4_cross","P4","fire_background"],["P2P5_cross","P5","fire_background"]],
        "bootstrap":"5000 paired task-video block resamples, seed314; same resamples across checkpoints, modalities and error exchanges.",
        "definitions":{"potential":"RGB correct where IR wrong and vice versa; does not prove learned fusion uses that branch.",
                       "increment":"Change versus direct parent of joint/fused BA minus single-route BA; also best-single descriptive reference.",
                       "stability":"Current TEST-video uncertainty and leave-one-video-out; not detector training-seed replication."},
        "limits":["Given-GT-position pooled-ROI linear classification, not full-image detection AP.",
                  "Background disjoint from annotated GT, not separately human-labeled.",
                  "Independent checkpoint training and architecture changes remain confounded.",
                  "Both-sign error exchanges are reported; selected recovery positives are not balanced TEST samples.",
                  "Best-single maximum is a descriptive comparator recomputed per bootstrap, not TEST hyperparameter selection.",
                  "Intervals are descriptive current-model/current-TEST evidence; primary questions declared before this audit."]}
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    summary={"manifest":manifest,"inventory":inventory,"exchanges":exchanges,"comparisons":comparisons,"cohorts":cohorts}
    (output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps([r for r in comparisons if r["model"] in ("P2P4_cross","P2P5_cross") and r["task"]=="fire_background" and r["mode"]=="raw"],ensure_ascii=False),flush=True)
    print("OUTPUT",output,flush=True)


if __name__=="__main__":
    main()
