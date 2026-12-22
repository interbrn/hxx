"""Render audited wavelet pilot outputs without changing the model or experiment."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import cv2
FONT="/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
def font(n): return ImageFont.truetype(FONT,n)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    output=args.output
    examples=json.loads((output/"examples.json").read_text())
    summary=json.loads((output/"summary.json").read_text())
    examples.sort(key=lambda r:(Path(r["rgb"]).stem,r["target_index"]))
    white=(235,239,245); muted=(179,194,210); green=(50,229,134); orange=(255,164,87)
    condition_titles={"fine_off":"去掉第1级细节","coarse_off":"去掉第2级细节","all_details_off":"去掉两级细节",
        "fine_off_energy":"去细频＋恢复通道能量","fine_shuffle":"打乱细频，保持能量"}
    files=[]
    for n,e in enumerate(examples,1):
        maps=np.load(output/"maps"/(Path(e["rgb"]).stem+".npz"))
        crop=e["crop"];gt=e["gt"]
        rgb=Image.open(e["rgb"]).convert("RGB")
        ir=Image.open(e["ir"]).convert("RGB").resize((640,480),Image.Resampling.NEAREST)
        native_limit=float(np.percentile(np.concatenate([maps["IR_native"].ravel(),maps["IR_base"].ravel()]),99))
        detail_names=("IR_detail1","IR_detail2","IR_band1","IR_band2","IR_band3")
        detail_limit=float(np.percentile(np.concatenate([maps[k].ravel() for k in detail_names]),99))
        def heat(key):
            z=maps[key];lim=native_limit if key in ("IR_native","IR_base") else detail_limit
            z=(255*np.clip(z/max(lim,1e-8),0,1)).astype(np.uint8)
            z=cv2.cvtColor(cv2.applyColorMap(z,cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB)
            return Image.fromarray(z).resize((640,480),Image.Resampling.NEAREST)
        canvas=Image.new("RGB",(1320,1510),(16,23,34));draw=ImageDraw.Draw(canvas)
        draw.text((18,12),f"{n:02d}  {Path(e['rgb']).stem}  | 火焰 {e['target_index']}",font=font(25),fill=white)
        draw.text((18,48),"固定 P2＋P3＋P4 模型：分解进入 RGB P3 的原生红外 P2 特征。绿色是真实框。",font=font(17),fill=muted)
        def panel(col,row,title,picture,pred=None):
            x,y=18+col*434,82+row*344
            draw.text((x,y),title,font=font(18),fill=white)
            canvas.paste(picture.crop(crop).resize((414,310),Image.Resampling.NEAREST),(x,y+27))
            def box(b,color):
                draw.rectangle((x+(b[0]-crop[0])*414/(crop[2]-crop[0]),y+27+(b[1]-crop[1])*310/(crop[3]-crop[1]),
                    x+(b[2]-crop[0])*414/(crop[2]-crop[0]),y+27+(b[3]-crop[1])*310/(crop[3]-crop[1])),outline=color,width=2)
            box(gt,green)
            if pred is not None: box(pred,(255,199,88))
        panel(0,0,"RGB 原图同一区域",rgb)
        panel(1,0,"红外原图同一区域",ir)
        panel(2,0,"原始红外特征 · 通道 RMS",heat("IR_native"))
        panel(0,1,"低频结构 · 两级细节均去除",heat("IR_base"))
        panel(1,1,"第1级细节 · 2×2格尺度",heat("IR_detail1"))
        panel(2,1,"第2级细节 · 4×4格尺度",heat("IR_detail2"))
        for b,label in enumerate(("LH","HL","HH")):
            panel(b,2,f"第1级方向分量 {b+1} · {label}",heat("IR_band"+str(b+1)))
        labels=[("原样",dict(score=e["native_score"],iou=e["native_iou"],hit=True,box=e["native_box"])),
            ("去第1级细节",e["variants"]["0:fine_off"]),("去第2级细节",e["variants"]["0:coarse_off"])]
        for col,(label,value) in enumerate(labels):
            hit="检出" if value["hit"] else "漏检"
            panel(col,3,f"{label} · {hit} · 分数{value['score']:.3f} / IoU{value['iou']:.3f}",rgb,value["box"])
        draw.text((18,1464),"原始与低频共色尺，所有细节分量共另一色尺。高频包含边缘、纹理和噪声，低频不等同于语义。",font=font(15),fill=muted)
        draw.text((18,1486),"黄框：原样预测锚点在各条件下的框；检出由完整NMS后匹配判定。这里展示分解起点0，另一个起点见结果表。",font=font(14),fill=muted)
        name=f"{n:02d}_{Path(e['rgb']).stem}_target{e['target_index']}.png"
        canvas.save(output/name);files.append(name)
    columns=[("原样",None),("去第1级细节","fine_off"),("去第2级细节","coarse_off"),
        ("去两级细节","all_details_off"),("去细频＋恢复能量","fine_off_energy"),("打乱细频，保持能量","fine_shuffle")]
    canvas=Image.new("RGB",(1800,220+110*len(examples)),(16,23,34));draw=ImageDraw.Draw(canvas)
    draw.text((22,18),"小波工具首次试用：六个既有 P3 依赖火焰",font=font(30),fill=white)
    draw.text((22,64),f"冻结模型，30个预选TEST帧及匹配对照；这里列六个既有案例。第1/2级对应2×2 / 4×4特征格尺度。",font=font(18),fill=muted)
    for j,(label,_) in enumerate(columns):
        draw.text((250+j*254,110),label,font=font(18),fill=white)
    for i,e in enumerate(examples):
        y=151+i*110
        draw.text((22,y),f"{i+1:02d} {Path(e['rgb']).stem.split('_frame_')[0]}",font=font(20),fill=white)
        draw.text((22,y+30),Path(e["rgb"]).stem.split("_frame_")[-1]+f" / 目标{e['target_index']}",font=font(16),fill=muted)
        for j,(_,key) in enumerate(columns):
            x=250+j*254
            if key is None:
                val=dict(score=e["native_score"],iou=e["native_iou"],hit=True)
                status="原样检出"
            else:
                val=e["variants"]["0:"+key]
                other=e["variants"]["1:"+key]
                status=f"两起点检出 {int(val['hit'])+int(other['hit'])}/2"
            draw.text((x,y),status,font=font(20),fill=green if key is None or status.endswith("2/2") else orange)
            draw.text((x,y+33),f"分数 {val['score']:.3f}",font=font(17),fill=white)
            draw.text((x,y+60),f"IoU {val['iou']:.3f}",font=font(17),fill=muted)
    draw.text((22,canvas.height-44),"分数与IoU为同一原始锚点、起点0；检出按完整后处理判断。两个分解起点用于检查格点划分敏感性。",font=font(17),fill=muted)
    canvas.save(output/"00_六例结果总览.png");files.insert(0,"00_六例结果总览.png")
    (output/"figure_manifest.json").write_text(json.dumps({"images":files,"scope":summary["scope"]},ensure_ascii=False,indent=2)+"\n")
    print("RENDERED",len(files),"images",output)
if __name__=="__main__": main()
