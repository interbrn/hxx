"""Audit paired layer-coverage outputs and render a compact Chinese comparison."""
import argparse,csv,json,hashlib,zipfile
from collections import defaultdict,Counter
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
FONT="/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
NAMES={"A_P2cross":"仅P2 / P2","K_P2cross":"P2＋P3＋P4 / P3","P2P4_cross":"P2＋P4 / P4",
"P2P5_cross":"P2＋P5 / P5","B":"仅P3 / P3","A_P4cross":"仅P4 / P4","J_P2cross":"四层全跨 / P5"}
ORDER=tuple(NAMES)
def read(p):
    with p.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def csvout(p,rows):
    if not rows:return
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def main():
    parser=argparse.ArgumentParser();parser.add_argument("output",type=Path);args=parser.parse_args();out=args.output
    meta=json.loads((out/"summary.json").read_text());selection=json.loads((out/"selection.json").read_text())
    rows=read(out/"target_effects.csv")
    flags=("r1_hit","a_hit","parent_hit","native_hit","hit","restore_scores_hit","restore_boxes_hit","low_33","fire_69")
    for r in rows:
        for k in flags:r[k]=r[k]=="True"
        r["phase"]=int(r["phase"])
    checks=read(out/"checks.csv");controls=read(out/"control_checks.csv");coverage=read(out/"selection_coverage.csv")
    if len(rows)!=meta["targets"]*len(meta["jobs"])*12:raise RuntimeError("Incomplete target matrix")
    if any(float(r["head_replay_error"])>2e-5 or float(r["direct_intervention_error"])>2e-5 or int(r["reconstruction_hit_flips"]) for r in checks):
        raise RuntimeError("Invalid detector replay")
    if any(float(r["control_relative_error"])>2e-5 for r in controls):raise RuntimeError("Invalid perturbation controls")
    expected=Counter()
    for r in rows:
        if r["condition"]=="reconstruct" and r["phase"]==0:expected[r["model"]]+=1
    if any(n!=meta["targets"] for n in expected.values()):raise RuntimeError("Models did not use identical target counts")
    by_target=defaultdict(dict)
    for r in rows:by_target[r["model"],r["rgb"],r["target_index"]][r["condition"],r["phase"]]=r
    output=[];cases=[]
    for group in ORDER:
        for label in ("fire","person"):
            groups=[d for (g,_,_),d in by_target.items() if g==group and d["reconstruct",0]["label"]==label]
            originals=[d for d in groups if d["reconstruct",0]["native_hit"]]
            def lost(condition,phase):return sum(not d[condition,phase]["hit"] for d in originals)
            def both(condition):return [d for d in originals if not d[condition,0]["hit"] and not d[condition,1]["hit"]]
            fine_both=both("fine_off");energy_both=both("fine_off_energy")
            random_counts=[lost(c,p) for c in ("random_1","random_2") for p in (0,1)]
            specific=[]
            for d in groups:
                original=d["reconstruct",0]
                random_clean=all(d[c,p]["hit"]==original["native_hit"] for c in ("random_1","random_2") for p in (0,1))
                f0,f1=d["fine_off",0],d["fine_off",1]
                e0,e1=d["fine_off_energy",0],d["fine_off_energy",1]
                robust_loss=original["native_hit"] and not f0["hit"] and not f1["hit"] and not e0["hit"] and not e1["hit"] and random_clean
                robust_gain=not original["native_hit"] and f0["hit"] and f1["hit"] and e0["hit"] and e1["hit"] and random_clean
                if robust_loss:specific.append(d)
                if robust_loss or robust_gain:
                    cases.append({k:original[k] for k in ("model","stage","parent","rgb","target_index","label","video","short_edge","cohort","r1_hit","a_hit","parent_hit","native_score","native_iou")}|{
                        "kind":"controlled_loss" if robust_loss else "controlled_gain",
                        "fine_score_phase0":f0["score"],"fine_score_phase1":f1["score"],
                        "energy_score_phase0":e0["score"],"energy_score_phase1":e1["score"],
                        "energy_iou_phase0":e0["iou"],"energy_iou_phase1":e1["iou"],
                        "energy_score_rescue_phase0":e0["restore_scores_hit"],"energy_box_rescue_phase0":e0["restore_boxes_hit"],
                        "energy_score_rescue_phase1":e1["restore_scores_hit"],"energy_box_rescue_phase1":e1["restore_boxes_hit"]})
            output.append(dict(model=group,stage=groups[0]["reconstruct",0]["stage"] if groups else "",
                label=label,targets=len(groups),native_hits=len(originals),fine_lost_phase0=lost("fine_off",0),
                fine_lost_phase1=lost("fine_off",1),coarse_lost_phase0=lost("coarse_off",0),coarse_lost_phase1=lost("coarse_off",1),
                energy_lost_phase0=lost("fine_off_energy",0),energy_lost_phase1=lost("fine_off_energy",1),
                fine_lost_both=len(fine_both),energy_lost_both=len(energy_both),random_lost_min=min(random_counts),random_lost_max=max(random_counts),
                controlled_loss=len(specific),controlled_gain=sum(r["model"]==group and r["label"]==label and r["kind"]=="controlled_gain" for r in cases),fine_new_both=sum(not d["reconstruct",0]["native_hit"] and d["fine_off",0]["hit"] and d["fine_off",1]["hit"] for d in groups),
                energy_new_both=sum(not d["reconstruct",0]["native_hit"] and d["fine_off_energy",0]["hit"] and d["fine_off_energy",1]["hit"] for d in groups)))
    csvout(out/"layer_comparison.csv",output);csvout(out/"controlled_cases.csv",cases)
    import statistics
    strata=defaultdict(list)
    for r in rows:
        if r["condition"]=="reconstruct":continue
        short=float(r["short_edge"]);area=float(r["area"])
        short_bin="<8" if short<8 else "8-<16" if short<16 else "16-<32" if short<32 else ">=32"
        area_bin="COCO-small" if area<1024 else "COCO-medium" if area<9216 else "COCO-large"
        for definition,bucket in (("video",r["video"]),("RGB-short-edge-px",short_bin),("RGB-COCO-area",area_bin)):
            strata[r["model"],r["stage"],r["label"],definition,bucket,r["condition"],r["phase"]].append(r)
    stratified=[]
    for key,rs in sorted(strata.items()):
        stratified.append(dict(zip(("model","stage","label","stratification","bucket","condition","phase"),key))|{
            "targets":len(rs),"native_hits":sum(r["native_hit"] for r in rs),
            "lost":sum(r["native_hit"] and not r["hit"] for r in rs),
            "newly_hit":sum(not r["native_hit"] and r["hit"] for r in rs),
            "median_score_delta":statistics.median(float(r["score_delta"]) for r in rs),
            "median_iou_delta":statistics.median(float(r["iou_delta"]) for r in rs)})
    csvout(out/"stratified_effects.csv",stratified)
    audit=dict(target_records=len(rows),shared_targets=meta["targets"],shared_frames=meta["frames"],
        videos=selection["video_counts"],selection_deficit_cells=len(selection["remaining_deficits"]),
        total_selection_cells=len(coverage),minimum_selected_per_cell=min(int(r["targets"]) for r in coverage),
        max_reconstruction_error=meta["max_reconstruction_error"],max_head_error=meta["max_head_error"],max_direct_error=meta["max_direct_error"],
        reconstruction_hit_flips=sum(int(r["reconstruction_hit_flips"]) for r in checks),
        max_control_relative_error=meta["max_control_relative_error"],retained_unmatchable_channels=meta["retained_unmatchable_channels"],
        max_cropped_energy_ratio_error=max(abs(float(r["energy_ratio"])-1) for r in controls if r["condition"]=="fine_off_energy"),
        controlled_loss_cases=sum(r["kind"]=="controlled_loss" for r in cases),controlled_gain_cases=sum(r["kind"]=="controlled_gain" for r in cases))
    dump(out/"audit.json",audit)
    canvas=Image.new("RGB",(2000,235+70*len(output)),(16,23,34));draw=ImageDraw.Draw(canvas)
    white=(235,239,245);muted=(175,193,210);green=(50,229,134);orange=(255,164,87)
    def font(n):return ImageFont.truetype(FONT,n)
    draw.text((24,16),"小波验证已扩到 P2—P5：同一批目标，有效与退化布局共同检查",font=font(29),fill=white)
    draw.text((24,60),f"{meta['frames']}帧 / {meta['targets']}目标 / {len(selection['video_counts'])}个视频 / 7模型；冻结权重，原工作点，完整后处理。",font=font(20),fill=muted)
    headers=[(24,"布局 / 干预入口"),(385,"类别"),(490,"原样检出"),(690,"删细级重漏"),(925,"恢复能量后重漏"),(1220,"随机对照重漏"),(1510,"受控重漏"),(1740,"受控恢复")]
    for x,t in headers:draw.text((x,111),t,font=font(20),fill=white)
    for i,r in enumerate(output):
        y=156+i*70
        color=white if ORDER.index(r["model"])<4 else orange
        vals=[(24,NAMES[r["model"]],color),(385,"火焰" if r["label"]=="fire" else "人员",white),
            (490,f"{r['native_hits']} / {r['targets']}",white),
            (690,f"{r['fine_lost_phase0']}、{r['fine_lost_phase1']}",orange),
            (925,f"{r['energy_lost_phase0']}、{r['energy_lost_phase1']}",orange),
            (1220,f"{r['random_lost_min']}—{r['random_lost_max']}",muted),
            (1510,str(r["controlled_loss"]),green),(1740,str(r["controlled_gain"]),green)]
        for x,t,c in vals:draw.text((x,y),t,font=font(21),fill=c)
        draw.line((24,y+53,1975,y+53),fill=(43,56,73),width=1)
    draw.text((24,canvas.height-64),"两个数对应两个起点。受控例要求删细级及恢复能量后两起点同向改变检出，且两种子×两起点的随机控制均不改变检出。",font=font(17),fill=muted)
    draw.text((24,canvas.height-35),"不同层的空间尺度不同，计数不是AP贡献。没有重漏也可能存在掉分及候选接替。橙色为已有总体AP回退布局。",font=font(17),fill=muted)
    canvas.save(out/"00_P2到P5小波验证总览.png")
    print("AUDIT",json.dumps(audit,ensure_ascii=False))
    print("LAYERS",json.dumps(output,ensure_ascii=False))
    print("CASES",json.dumps(cases[:20],ensure_ascii=False))
    print("ANALYZED",out)
if __name__=="__main__":main()
