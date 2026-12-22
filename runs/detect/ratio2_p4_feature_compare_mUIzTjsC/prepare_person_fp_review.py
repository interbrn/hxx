"""Prepare actual low-overlap person candidates and paired RGB/IR image review."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np
import torch

from compare_ab_coco_predictions import group_by_image, to_xyxy
from trace_ab import BASE, load_archives
from ultralytics.utils.metrics import box_iou

REFERENCE = BASE / "ab_cocoeval_val_test_h4twpktl/official_test"
CHAIN = BASE / "resolution_chain_test_6xgr2gkz"
CUTOFF = .2510126531124115
HIGH_CUTOFF = .329995334148407
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
ORANGE = (255,166,39)
GREEN = (65,225,135)


def add_box(draw, box, region, panel, color):
    left,top,right,bottom = region
    x,y,w,h = panel
    coords=(x+(box[0]-left)*w/(right-left),y+(box[1]-top)*h/(bottom-top),
            x+(box[2]-left)*w/(right-left),y+(box[3]-top)*h/(bottom-top))
    if coords[2]>=x and coords[0]<=x+w and coords[3]>=y and coords[1]<=y+h:
        clipped=(max(x,coords[0]),max(y,coords[1]),min(x+w,coords[2]),min(y+h,coords[3]))
        draw.rectangle(clipped,outline=color,width=2)


def main():
    torch.set_num_threads(2)
    gt=json.loads((REFERENCE/"ground_truth.json").read_text())
    annotated=group_by_image(gt["annotations"])
    predictions={name:group_by_image(json.loads(path.read_text())) for name,path in (
        ("R1",CHAIN/"R1_predictions.json"),("A",REFERENCE/"A_predictions.json"))}
    categories={}
    candidates=[]
    for name in ("R1","A"):
        counts=Counter()
        for image in gt["images"]:
            image_id=image["id"]
            truth=annotated[image_id]
            boxes=torch.tensor([to_xyxy(row["bbox"]) for row in truth],dtype=torch.float32).reshape(-1,4)
            person_indices=[i for i,row in enumerate(truth) if row["category_id"]==2]
            people=boxes[person_indices]
            pred=sorted((row for row in predictions[name][image_id] if row["category_id"]==2 and row["score"]>=CUTOFF),
                        key=lambda row:row["score"],reverse=True)
            if not pred:
                continue
            xyxy=torch.tensor([to_xyxy(row["bbox"]) for row in pred],dtype=torch.float32)
            overlaps=box_iou(xyxy,people)
            all_overlaps=box_iou(xyxy,boxes)
            matching=overlaps.clone()
            for index,row in enumerate(pred):
                overlap,j=matching[index].max(dim=0) if len(people) else (torch.tensor(0.),None)
                if float(overlap)>=.5:
                    matching[:,j]=-1
                    continue
                person_iou=float(overlaps[index].max()) if len(people) else 0.
                all_iou=float(all_overlaps[index].max()) if len(boxes) else 0.
                if person_iou>=.5:
                    reason="duplicate"
                elif person_iou>=.1:
                    reason="near_person"
                elif all_iou>=.1:
                    reason="overlaps_other_label"
                else:
                    reason="low_overlap_with_all_labels"
                counts[reason]+=1
                if name=="A" and reason=="low_overlap_with_all_labels":
                    saved={"id":len(candidates),"rgb":image["file_name"],"image_id":image_id,
                           "video":Path(image["file_name"]).stem.split("_frame_")[0],
                           "box":list(to_xyxy(row["bbox"])),"score":row["score"],
                           "max_gt_iou":all_iou,"survives_raised_A_threshold":row["score"]>=HIGH_CUTOFF,
                           "annotation_review":"unreviewed"}
                    r1=[item for item in predictions["R1"][image_id] if item["category_id"]==2]
                    r1boxes=torch.tensor([to_xyxy(item["bbox"]) for item in r1],dtype=torch.float32).reshape(-1,4)
                    pair=box_iou(xyxy[index:index+1],r1boxes).flatten()
                    eligible=pair>=.5
                    saved["R1_overlapping_post_score"]=max(
                        (r1[i]["score"] for i in eligible.nonzero(as_tuple=True)[0].tolist()),default=None)
                    candidates.append(saved)
        categories[name]=dict(counts)
    if sum(categories["R1"].values())!=270 or sum(categories["A"].values())!=311 or len(candidates)!=245:
        raise RuntimeError("Failed to reproduce archived person error counts")
    output=Path(mkdtemp(prefix="person_fp_review_",dir=BASE))
    data=load_archives()["A"].data
    examples=[]
    for video in ("video1","video3","video8"):
        for high in (False,True):
            group=[row for row in candidates if row["video"]==video and row["survives_raised_A_threshold"]==high]
            if group:
                middle=median(row["score"] for row in group)
                examples.append(min(group,key=lambda row:(abs(row["score"]-middle),row["rgb"])))
    width=1420
    canvas=Image.new("RGB",(width,80+280*((len(examples)+1)//2)),(16,24,36))
    draw=ImageDraw.Draw(canvas)
    f=lambda size:ImageFont.truetype(FONT,size)
    draw.text((18,10),"人员未匹配候选核查：橙色为候选，绿色为已有标注",font=f(24),fill=(235,240,247))
    draw.text((18,46),"低重叠按最大IoU<0.10筛选；原图用于核查背景、漏标、框过大等可能。",font=f(17),fill=(183,194,211))
    rgb_root=(Path(data["path"])/data["rgb_dir"]).resolve()
    ir_root=Path(data["path"])/data["thermal_dir"]
    for index,row in enumerate(examples):
        x=18+(index%2)*702
        y=82+(index//2)*280
        rgb=Image.open(row["rgb"]).convert("RGB")
        ir_path=ir_root/Path(row["rgb"]).resolve().relative_to(rgb_root)
        ir=cv2.imread(str(ir_path))
        if ir is None: raise RuntimeError(f"Missing IR {ir_path}")
        ir=cv2.resize(cv2.resize(ir,(320,240),interpolation=cv2.INTER_AREA),(640,480),interpolation=cv2.INTER_NEAREST)
        ir=Image.fromarray(cv2.cvtColor(ir,cv2.COLOR_BGR2RGB))
        box=row["box"]
        w=max(128,box[2]-box[0]+60)
        h=max(96,box[3]-box[1]+48)
        w,h=min(640,w),min(480,h)
        left=min(max(0,((box[0]+box[2])-w)/2),640-w)
        top=min(max(0,((box[1]+box[3])-h)/2),480-h)
        crop=(int(left),int(top),int(left+w),int(top+h))
        draw.text((x,y),f'{Path(row["rgb"]).stem}  A分数 {row["score"]:.3f}',font=f(18),fill=(235,240,247))
        for column,(title,picture,region) in enumerate((
            ("RGB全图",rgb,(0,0,640,480)),
            ("RGB候选区域",rgb.crop(crop),crop),
            ("IR低分辨率输入",ir.crop(crop),crop))):
            px,py=x+column*228,y+52
            draw.text((px,y+27),title,font=f(16),fill=(200,211,227))
            canvas.paste(picture.resize((216,170)),(px,py))
            panel=(px,py,216,170)
            for annotation in annotated[row["image_id"]]:
                add_box(draw,to_xyxy(annotation["bbox"]),region,panel,GREEN)
            add_box(draw,box,region,panel,ORANGE)
        partner=row["R1_overlapping_post_score"]
        comparison="R1同区候选 "+(f"{partner:.3f}" if partner is not None else "未见IoU≥0.50候选")
        status="抬高阈值后仍输出" if row["survives_raised_A_threshold"] else "抬高阈值后被筛掉"
        draw.text((x,y+233),comparison+"；"+status,font=f(16),fill=(200,211,227))
    canvas.save(output/"candidate_review.png")
    manifest={"split":"official_test","threshold":CUTOFF,"raised_A_threshold":HIGH_CUTOFF,
              "low_overlap_cutoff":.1,"counts":categories,"candidates":candidates,
              "examples":[row["id"] for row in examples],
              "example_selection":"For video1/3/8, nearest median A score in each raised-threshold survival group"}
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print("COUNTS",categories,flush=True)
    print("CANDIDATES",len(candidates),"frames",len({row["rgb"] for row in candidates}),flush=True)
    print("OUTPUT",output,flush=True)


if __name__=="__main__":
    main()
