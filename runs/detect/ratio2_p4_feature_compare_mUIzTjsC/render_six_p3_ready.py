"""Render six audited P3 recoveries as ready-to-open comparison figures."""
import argparse,csv,json,os,subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp
from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility

BASE=Path(__file__).resolve().parent
SOURCE=BASE/"cross_modal_bmobg0xv"
GROUPS=("P2P4_cross","K_P2cross")
FONT="/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",type=int,choices=range(4),default=0)
    parser.add_argument("--allow-shared-gpu",action="store_true")
    args=parser.parse_args()
    uuid=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    configure_cuda_visibility(uuid,args.allow_shared_gpu,cpu=False)

    import cv2,numpy as np,torch
    import torch.nn.functional as F
    from PIL import Image,ImageDraw,ImageFont
    import evaluate_cross_layouts as archive_io
    from evaluate_multi_cross_layouts import MISSING,loader_for
    from trace_ab import IMAGE_SIZE,associate,trace_boxes
    from ultralytics.utils.metrics import box_iou
    from tools.run_ratio2_extensions import sha256

    torch.set_num_threads(2)
    check_cuda_visibility(uuid,torch.cuda.device_count())
    device=torch.device("cuda:0")
    selected=[r for r in read(SOURCE/"per_target_category_detection_link.csv")
        if r["model"]=="K_P2cross" and r["lost_fire_69"]=="True"
        and r["layout_hit"]=="True" and r["parent_hit"]=="False"
        and r["lost_after_added_stage_coarsening"]=="True"]
    if len(selected)!=6 or len({r["rgb"] for r in selected})!=6:
        raise RuntimeError("Unable to reproduce six-frame cohort")
    canonical={(r["rgb"],int(r["target_index"])):r for r in read(SOURCE/"test_regions.csv") if int(r["label"])<2}
    selected={r["rgb"]:r for r in selected}
    archive_io.LAYOUTS.update(MISSING)
    archives=archive_io.detector_archives()
    old_manifest=archive_io.read_json(SOURCE/"manifest.json")
    for g in GROUPS:
        if archives[g].manifest()!=old_manifest["weights"][g]:
            raise RuntimeError("Checkpoint contract changed")
    output=Path(mkdtemp(prefix="p3_six_ready_",dir=BASE))
    data=archives["P2P4_cross"].data
    root=(Path(data["path"])/data["rgb_dir"]).resolve()
    keys={Path(s).relative_to(root).with_suffix("").as_posix() for s in selected}
    subset=output/"frames.txt"
    subset.write_text("\n".join(sorted(keys))+"\n")
    models={g:archives[g].model(device).eval() for g in GROUPS}
    for g,m in models.items():
        archive_io.verify_routing(g,m)
    active_apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid,used_gpu_memory","--format=csv,noheader"],text=True)
    if not any(line.split(",")[0].strip()==str(os.getpid()) and uuid in line for line in active_apps.splitlines()):
        raise RuntimeError("PID does not use requested GPU UUID")
    print(f"Output: {output}\nPID: {os.getpid()}\nGPU UUID: {uuid}",flush=True)
    points={r["group"]:r["fire_threshold"] for r in archive_io.read_json(BASE/"cross_layout_all16_C3dLU5/layout_summary.json")["layouts"]}
    validator,loader=loader_for(subset,data,output,1,device)
    validator.init_metrics(models["P2P4_cross"])
    captured,state={},{"coarse":False}
    records=[]
    def font(size):
        return ImageFont.truetype(FONT,size)
    def response(t):
        return t[0].float().square().mean(0).sqrt().cpu().numpy()
    def heat(z,limits):
        lo,hi=limits
        intensity=np.rint(255*np.clip((z-lo)/max(float(hi-lo),1e-8),0,1)).astype(np.uint8)
        color=cv2.cvtColor(cv2.applyColorMap(intensity,cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB)
        return Image.fromarray(color).resize((640,480),Image.Resampling.NEAREST)

    with ExitStack() as stack,torch.inference_mode():
        for name,model in models.items():
            module=model.fusion_convs["p3"]
            def pre(_module,inputs,name=name):
                rgb,ir=inputs
                if name=="K_P2cross" and state["coarse"]:
                    h,w=ir.shape[-2:]
                    padded=F.pad(ir,(0,w%2,0,h%2),mode="replicate")
                    ir=F.interpolate(F.avg_pool2d(padded,2,2),size=padded.shape[-2:],mode="bilinear",align_corners=False)[:,:,:h,:w]
                captured["ir"]=response(ir)
                return rgb,ir
            def post(_module,_inputs,value):
                captured["fused"]=response(value)
            stack.enter_context(module.register_forward_pre_hook(pre))
            stack.enter_context(module.register_forward_hook(post))
        for number,batch in enumerate(loader,1):
            batch=validator.preprocess(batch)
            path=str(Path(batch["im_file"][0]).resolve())
            row=selected[path]
            i=int(row["target_index"])
            prepared=validator._prepare_batch(0,batch)
            if tuple(prepared["imgsz"])!=IMAGE_SIZE or tuple(prepared["ori_shape"])!=IMAGE_SIZE:
                raise RuntimeError("Geometry changed")
            if int(prepared["cls"][i])!=0:
                raise RuntimeError("Selected target is not fire")
            gt=prepared["bbox"][i].cpu()
            expected=canonical[path,i]
            if max(abs(float(gt[j])-float(expected[k])) for j,k in enumerate(("x1","y1","x2","y2")))>.002:
                raise RuntimeError("Target coordinates changed")
            features,raws,hits={}, {},{}
            for condition,group,coarse in (("parent","P2P4_cross",False),("native","K_P2cross",False),("coarse","K_P2cross",True)):
                state["coarse"]=coarse
                captured.clear()
                raw=models[group](batch["img"])
                features[condition]=dict(captured)
                raws[condition]=trace_boxes(raw,prepared,validator,class_id=None)
                match=associate(raws[condition][2],prepared["bbox"].cpu(),prepared["cls"].cpu(),range(len(prepared["cls"])))
                hits[condition]=any(label=="fire" and index==i and score>=points[group] for label,score,index,_ in match)
            if hits!={"parent":False,"native":True,"coarse":False}:
                raise RuntimeError(f"Archived recovery/coarsening changed for {path}: {hits}")
            overlap=box_iou(raws["native"][0],gt[None]).flatten()
            eligible=overlap>=.5
            anchor=int(raws["native"][1][0].masked_fill(~eligible,-1).argmax() if eligible.any() else overlap.argmax())
            values={}
            for condition in ("native","coarse"):
                values[condition]={"score":float(raws[condition][1][0,anchor]),
                                   "iou":float(box_iou(raws[condition][0][anchor,None],gt[None])[0,0])}
            limits={}
            for kind in ("ir","fused"):
                limits["parent",kind]=np.percentile(features["parent"][kind],(5,95))
                shared=np.percentile(np.concatenate([features[c][kind].ravel() for c in ("native","coarse")]),(5,95))
                for c in ("native","coarse"):
                    limits[c,kind]=shared
            w,h=float(gt[2]-gt[0]),float(gt[3]-gt[1])
            cropw=min(640,int(np.ceil(max(160.,3*w,4*h)/16))*16)
            croph=cropw*3//4
            left=min(max(0,int(float((gt[0]+gt[2])/2)-cropw//2)),640-cropw)
            top=min(max(0,int(float((gt[1]+gt[3])/2)-croph//2)),480-croph)
            crop=(left,top,left+cropw,top+croph)
            rgb=Image.open(path).convert("RGB")
            irpath=Path(data["path"])/data["thermal_dir"]/Path(path).relative_to(root)
            infrared=Image.open(irpath).convert("RGB").resize((640,480),Image.Resampling.NEAREST)
            canvas=Image.new("RGB",(1320,1230),(16,23,34))
            draw=ImageDraw.Draw(canvas)
            white=(235,239,245)
            green=(54,228,130)
            draw.text((18,12),f"{number:02d}  {Path(path).stem}  |  火焰目标 {i}",font=font(25),fill=white)
            draw.text((18,48),"绿色框为真实火焰。下两排从左到右：双层组合、三层组合、固定三层仅粗化P3红外输入。",font=font(18),fill=white)
            def panel(col,line,title,image,full=False):
                x,y=18+col*434,85+line*356
                draw.text((x,y),title,font=font(19),fill=white)
                view=image if full else image.crop(crop)
                canvas.paste(view.resize((414,310),Image.Resampling.NEAREST),(x,y+29))
                bound=crop if full else gt.tolist()
                extent=(0,0,640,480) if full else crop
                rect=(x+(bound[0]-extent[0])*414/(extent[2]-extent[0]),
                      y+29+(bound[1]-extent[1])*310/(extent[3]-extent[1]),
                      x+(bound[2]-extent[0])*414/(extent[2]-extent[0]),
                      y+29+(bound[3]-extent[1])*310/(extent[3]-extent[1]))
                draw.rectangle(rect,outline=(255,204,79) if full else green,width=2)
                if full:
                    b=gt.tolist()
                    draw.rectangle((x+b[0]*414/640,y+29+b[1]*310/480,x+b[2]*414/640,y+29+b[3]*310/480),outline=green,width=2)
            panel(0,0,"原图全景（黄框为放大区域）",rgb,True)
            panel(1,0,"同一区域RGB（绿框是真实火焰）",rgb)
            panel(2,0,"同一区域红外（显示到RGB坐标）",infrared)
            for col,c in enumerate(("parent","native","coarse")):
                prefix=("双层 P2＋P4","三层 P2＋P3＋P4","固定三层，P3红外粗化")[col]
                irlabel=("放大IR P3","原生IR P2","原生IR P2压低细节")[col]
                panel(col,1,prefix+" · "+irlabel,heat(features[c]["ir"],limits[c,"ir"]))
                panel(col,2,prefix+" · 融合P3输出",heat(features[c]["fused"],limits[c,"fused"]))
            a,b=values["native"],values["coarse"]
            draw.text((18,1158),f"已复现：双层漏检 → 三层检出 → 粗化后重漏。三层同格点 score {a['score']:.3f}→{b['score']:.3f}，IoU {a['iou']:.3f}→{b['iou']:.3f}",font=font(17),fill=white)
            draw.text((18,1190),"热图为通道RMS。全图5–95百分位显示；中、右列逐行共用色尺。跨模型比较空间分布，亮度本身不代表语义。",font=font(16),fill=(180,192,207))
            filename=f"{number:02d}_{Path(path).stem}_target{i}.png"
            canvas.save(output/filename)
            np.savez_compressed(output/f"{Path(path).stem}_maps.npz",**{c+"_"+k:v for c,d in features.items() for k,v in d.items()})
            records.append({"image":filename,"rgb":path,"target_index":i,"gt_xyxy":gt.tolist(),
                "crop_xyxy":crop,"hits":hits,"native_anchor":anchor,"native_and_coarse":values,
                "display_limits":{c+"_"+k:[float(t) for t in z] for (c,k),z in limits.items()}})
            print(f"Completed {number}/6: {filename}",flush=True)
    manifest={"source":str(SOURCE),"weights":{g:archives[g].manifest() for g in GROUPS},
        "script_sha256":sha256(Path(__file__)),"gpu_uuid":uuid,"pid":os.getpid(),"examples":records,
        "display":"Channel RMS. Per full feature map 5-95 percentiles; native/coarse in one model share scale. Nearest-neighbor grid display. Green GT box and common crop.",
        "scope":"Six R1-hit/A-miss fires newly recovered by adding P3 to P2+P4, then missed after fixed-model P3 IR coarsening. Visual inspection alone is not a causal decomposition."}
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("OUTPUT",output,flush=True)


if __name__=="__main__":
    main()
