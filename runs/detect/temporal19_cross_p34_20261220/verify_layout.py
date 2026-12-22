"""Verify requested layout against real module types, source tensors and model configuration."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path('/home/huangxinxin/undergraduate-github').resolve()
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from ultralytics import YOLO

STAGES=['p2','p3','p4','p5']


def verify_model(model,expected,forward=False):
    expected=list(expected)
    assert model.yaml['cross_layer_stages']==expected,model.yaml['cross_layer_stages']
    assert model.resolution_ratio==2 and model.fusion_type=='cross_layer_concat'
    desired={p:f'p{int(p[1:])-1}' if p in expected else p for p in STAGES}
    actual={p:getattr(model.fusion_convs[p],'ir_stage',p) for p in STAGES}
    types={p:type(model.fusion_convs[p]).__name__ for p in STAGES}
    assert actual==desired,(actual,desired)
    assert all(types[p]==('CrossLayerConcatFusion' if p in expected else 'DirectConcatFusion') for p in STAGES),types
    result={'expected_cross_layers':expected,'actual_sources':actual,'module_types':types,'forward_verified':False}
    if forward:
        model.eval()
        ir_native={};rgb_native={};fusion_inputs={};hooks=[]
        for p,i in zip(['p1',*STAGES],[0,2,4,6,8]):
            hooks.append(model.backbone_ir[i].register_forward_hook(lambda m,x,y,k=p:ir_native.__setitem__(k,y)))
            if p in STAGES:hooks.append(model.backbone_rgb[i].register_forward_hook(lambda m,x,y,k=p:rgb_native.__setitem__(k,y)))
        for p in STAGES:hooks.append(model.fusion_convs[p].register_forward_pre_hook(lambda m,x,k=p:fusion_inputs.__setitem__(k,x)))
        try:
            rng=torch.Generator().manual_seed(123)
            with torch.inference_mode():model.forward_pair(torch.rand(1,3,480,640,generator=rng),torch.rand(1,3,240,320,generator=rng))
            shapes={}
            for p in STAGES:
                rgb,ir=fusion_inputs[p];source=ir_native[desired[p]]
                assert torch.equal(rgb,rgb_native[p]),f'Wrong RGB input {p}'
                target=source if p in expected else F.interpolate(source,size=rgb.shape[-2:],mode='bilinear',align_corners=False)
                assert ir.shape==target.shape and torch.allclose(ir,target,rtol=1e-5,atol=1e-6),f'Wrong IR tensor {p}'
                shapes[p]={'rgb':list(rgb.shape),'ir_source':list(source.shape),'ir_fusion_input':list(ir.shape)}
            result.update(forward_verified=True,shapes=shapes)
        finally:
            for hook in hooks:hook.remove()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);parser.add_argument('--expected',nargs='+',required=True);parser.add_argument('--out',required=True);parser.add_argument('--forward',action='store_true');args=parser.parse_args()
    torch.set_num_threads(2)
    model=YOLO(args.model).model.float().cpu()
    result=verify_model(model,args.expected,args.forward)
    Path(args.out).write_text(json.dumps(result,indent=2)+'\n')
    print('LAYOUT VERIFIED',json.dumps(result['actual_sources']), 'forward:',result['forward_verified'],flush=True)
