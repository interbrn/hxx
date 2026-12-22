"""Render audited P3 feature maps for typical TEST recoveries and losses on CPU."""
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
import csv
import json
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from tools.ratio2_complement_runtime import configure_cuda_visibility
configure_cuda_visibility(None, False, cpu=True)

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F
from ultralytics.utils.metrics import box_iou

from probe_p3_ir_detail import validation_subset
from trace_ab import IMAGE_SIZE, associate, load_archives, trace_boxes

BASE = Path(__file__).resolve().parent
EVAL = BASE / "ab_cocoeval_val_test_h4twpktl"
AUDIT = EVAL / "official_test/short_edge_raw_g5j0qqia"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
GREEN = (46,211,128)
BLUE = (71,146,255)
ORANGE = (255,170,49)
WHITE = (230,236,244)


def font(size):
    return ImageFont.truetype(FONT, size)


def choose(rows, label, outcome, video):
    missed = "A" if outcome == "recovered" else "B"
    candidates = [r for r in rows if r["class"] == label and r["outcome"] == outcome
                  and r["video"] == video and r[f"{missed}_raw_reason"] == f"raw_box_but_low_{label}_score"
                  and r["A_raw_best_qualified_score"] and r["B_raw_best_qualified_score"]]
    differences = [float(r["B_raw_best_qualified_score"])-float(r["A_raw_best_qualified_score"]) for r in candidates]
    middle = median(differences)
    return min(candidates, key=lambda r: (
        abs(float(r["B_raw_best_qualified_score"])-float(r["A_raw_best_qualified_score"])-middle),
        r["rgb"],int(r["target_index"]),
    ))


def rms(feature):
    return feature[0].float().square().mean(dim=0).sqrt().cpu().numpy()


def heat(feature, limits=None):
    response = rms(feature)
    low, high = np.percentile(response, (5,95)) if limits is None else limits
    gray = np.rint(255*np.clip((response-low)/max(float(high-low),1e-8),0,1)).astype(np.uint8)
    colored = cv2.cvtColor(cv2.applyColorMap(gray,cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB)
    return Image.fromarray(colored).resize((640,480),Image.Resampling.NEAREST)


def outline(draw, box, crop, xy, size, color, width=2):
    left,top,right,bottom = crop
    px,py = xy
    w,h = size
    coords = [(px+(box[0]-left)*w/(right-left),py+(box[1]-top)*h/(bottom-top)),
              (px+(box[2]-left)*w/(right-left),py+(box[3]-top)*h/(bottom-top))]
    draw.rectangle(coords,outline=color,width=width)


def raw_candidate(raw, truth, class_id):
    boxes,scores,_ = raw
    overlap=box_iou(boxes,truth[None]).flatten()
    eligible=overlap>=.5
    index=int(scores[class_id].masked_fill(~eligible,-1).argmax() if eligible.any() else overlap.argmax())
    return boxes[index].tolist(),float(scores[class_id,index]),float(overlap[index])


def render(output, row, features, candidates, data):
    name = "火焰" if row["class"]=="fire" else "人员"
    outcome = "跨层后找回" if row["outcome"]=="recovered" else "跨层后丢掉"
    gt = [float(row[k]) for k in ("x1","y1","x2","y2")]
    cx,cy=(gt[0]+gt[2])/2,(gt[1]+gt[3])/2
    crop_w,crop_h=144,112
    left=min(max(0,int(cx-crop_w/2)),640-crop_w)
    top=min(max(0,int(cy-crop_h/2)),480-crop_h)
    crop=(left,top,left+crop_w,top+crop_h)
    rgb_path=Path(row["rgb"])
    relative=rgb_path.resolve().relative_to((Path(data["path"])/data["rgb_dir"]).resolve())
    ir_path=Path(data["path"])/data["thermal_dir"]/relative
    rgb=Image.open(rgb_path).convert("RGB")
    ir=Image.open(ir_path).convert("RGB").resize((640,480))
    canvas=Image.new("RGB",(1260,1180),(15,23,35))
    draw=ImageDraw.Draw(canvas)
    title=f'{name} · {outcome}  |  {rgb_path.stem}  |  短边 {float(row["short_edge_px"]):.1f} 像素'
    draw.text((24,14),title,font=font(25),fill=WHITE)
    draw.text((24,54),"绿色是真实标注；蓝色是同层原始候选；橙色是跨层原始候选。候选可能未通过阈值或后处理。",font=font(17),fill=(174,190,208))

    tile_w,tile_h=388,205
    def panel(column, line, title, picture, context=False, boxes=()):
        x,y=24+column*410,92+line*252
        draw.text((x,y),title,font=font(20),fill=WHITE)
        picture=picture if context else picture.crop(crop)
        image=picture.resize((tile_w,tile_h),Image.Resampling.NEAREST if line else Image.Resampling.BICUBIC)
        canvas.paste(image,(x,y+32))
        if context:
            scaled=(x+crop[0]*tile_w/640,y+32+crop[1]*tile_h/480,
                    x+crop[2]*tile_w/640,y+32+crop[3]*tile_h/480)
            draw.rectangle(scaled,outline=GREEN,width=2)
        else:
            outline(draw,gt,crop,(x,y+32),(tile_w,tile_h),GREEN,2)
            for box,color in boxes:
                outline(draw,box,crop,(x,y+32),(tile_w,tile_h),color,2)

    panel(0,0,"RGB 全图（绿框为放大区域）",rgb,context=True)
    panel(1,0,"同一区域 RGB（原始候选叠框）",rgb,
          boxes=((candidates["A"][0],BLUE),(candidates["B"][0],ORANGE)))
    panel(2,0,"同一区域红外（显示坐标已放大）",ir)

    for group,line,prefix,infrared in (
        ("A",1,"同层","红外 P3 放大后（80×60）"),
        ("B",2,"跨层","原生红外 P2（80×60）"),
    ):
        f=features[group]
        panel(0,line,f"{prefix} · RGB P3（80×60）",heat(f["rgb"]))
        panel(1,line,f"{prefix} · {infrared}",heat(f["ir"]))
        panel(2,line,f"{prefix} · P3 拼接输出",heat(f["fused"]))

    fine=features["B"]["ir"]
    degraded=features["coarse"]["ir"]
    limits=np.percentile(np.concatenate((rms(fine).ravel(),rms(degraded).ravel())),(5,95))
    panel(0,3,"固定 B · 原生红外 P2（共用色尺）",heat(fine,limits))
    panel(1,3,"固定 B · 压低细节后（共用色尺）",heat(degraded,limits))
    panel(2,3,"固定 B · 压低细节后的拼接输出",heat(features["coarse"]["fused"]))

    a,b,c = candidates["A"],candidates["B"],candidates["coarse"]
    info=f"原始候选   同层 score {a[1]:.3f} / IoU {a[2]:.3f}     跨层 {b[1]:.3f} / {b[2]:.3f}     B 压低细节后 {c[1]:.3f} / {c[2]:.3f}"
    draw.text((24,1110),info,font=font(17),fill=WHITE)
    draw.text((24,1140),"热图表示通道 RMS 响应；各图按全图 5–95 百分位显示。底行前两图共用色尺。格子是特征采样位置。",font=font(16),fill=(174,190,208))
    filename=f'{row["class"]}_{row["outcome"]}_{rgb_path.stem}.png'
    canvas.save(output/filename)
    return filename


def main():
    torch.set_num_threads(2)
    with (AUDIT/"per_target_raw.csv").open(encoding="utf-8-sig",newline="") as file:
        rows=list(csv.DictReader(file))
    selected=[choose(rows,"fire","recovered","video3"),
              choose(rows,"fire","lost","video4"),
              choose(rows,"person","lost","video2")]
    frames=defaultdict(list)
    for row in selected:
        frames[row["rgb"]].append(row)
    output=Path(mkdtemp(prefix="p3_test_feature_figures_",dir=BASE))
    archives=load_archives()
    manifest=json.loads((EVAL/"manifest.json").read_text())
    for group in ("A","B"):
        if archives[group].manifest()["weights_sha256"]!=manifest["weights"][group]["weights_sha256"]:
            raise RuntimeError("Checkpoint hash differs from the scored TEST archive")
    data={**archives["A"].data,"val":manifest["splits"]["official_test"]["path"]}
    validator,loader=validation_subset(replace(archives["A"],data=data),frames,torch.device("cpu"),output)
    models={group:archive.model(torch.device("cpu")).eval() for group,archive in archives.items()}
    record=[]
    thresholds=json.loads((AUDIT/"summary.json").read_text())["frozen_thresholds"]
    with torch.inference_mode():
        for batch in loader:
            batch=validator.preprocess(batch)
            prepared=validator._prepare_batch(0,batch)
            rgb_path=batch["im_file"][0]
            features={}
            raw={}
            for group,model in models.items():
                captured={}
                def inputs(_module, args):
                    captured["rgb"],captured["ir"]=(item.detach().clone() for item in args)
                def fused(_module,_args,output):
                    captured["fused"]=output.detach().clone()
                with ExitStack() as hooks:
                    layer=model.fusion_convs["p3"]
                    hooks.enter_context(layer.register_forward_pre_hook(inputs))
                    hooks.enter_context(layer.register_forward_hook(fused))
                    raw[group]=trace_boxes(model(batch["img"]),prepared,validator,class_id=None)
                features[group]=dict(captured)

                if group=="B":
                    coarse={}
                    def suppress(_module,args):
                        rgb,ir=args
                        ir=F.interpolate(F.avg_pool2d(ir,2,2),size=ir.shape[-2:],mode="bilinear",align_corners=False)
                        coarse["ir"]=ir.detach().clone()
                        return rgb,ir
                    def capture_output(_module,_args,value):
                        coarse["fused"]=value.detach().clone()
                    with layer.register_forward_pre_hook(suppress),layer.register_forward_hook(capture_output):
                        raw["coarse"]=trace_boxes(model(batch["img"]),prepared,validator,class_id=None)
                    features["coarse"]=coarse
            for row in frames[rgb_path]:
                class_id=("fire","person").index(row["class"])
                truth=prepared["bbox"][int(row["target_index"])].cpu()
                expected=torch.tensor([float(row[key]) for key in ("x1","y1","x2","y2")])
                if (truth-expected).abs().max()>.002:
                    raise RuntimeError("Archived TEST target does not match")
                candidates={group:raw_candidate(value,truth,class_id) for group,value in raw.items()}
                for group in ("A","B"):
                    known=row[f"{group}_raw_best_qualified_score"]
                    if known and abs(candidates[group][1]-float(known))>0.002:
                        raise RuntimeError(f"{Path(rgb_path).name} {group}: candidate {candidates[group][1]}, archived {known}")
                for group in ("A","B"):
                    matched={
                        index for label,score,index,iou
                        in associate(raw[group][2],prepared["bbox"].cpu(),prepared["cls"].cpu(),range(len(prepared["cls"])))
                        if label==row["class"] and index is not None and score>=thresholds[label][group]
                    }
                    expected_match=row[f"{group}_replay_matched"]=="True"
                    if (int(row["target_index"]) in matched)!=expected_match:
                        raise RuntimeError("CPU replay changed audited detection outcome")
                image=render(output,row,features,candidates,data)
                record.append({"image":image,"selected_target":row,"candidates":candidates})
                print(image,flush=True)
    (output/"manifest.json").write_text(json.dumps({"selection":"Within each specified class/video/outcome, nearest to median A/B qualified raw score difference among low-score misses","source":str(AUDIT),"examples":record},ensure_ascii=False,indent=2),encoding="utf-8")
    print("OUTPUT",output,flush=True)


if __name__=="__main__":
    main()
