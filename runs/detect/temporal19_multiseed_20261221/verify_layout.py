"""Check actual modules and exact IR feature routing at full image size."""
import argparse
import json
import sys
from pathlib import Path

from spec import ROOT, MODELS, STAGES, desired_sources
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from ultralytics import YOLO


def verify_model(model,family,forward=False,legacy=False):
    spec=MODELS[family]; expected=spec['cross']; input_up=spec['input_up']
    if not legacy:
        assert list(model.yaml.get('cross_layer_stages') or [])==expected,model.yaml
    assert model.resolution_ratio==2 and bool(model.yaml.get('upsample_ir_input'))==input_up
    assert model.fusion_type==('cross_layer_concat' if expected else 'concat')
    desired=desired_sources(family)
    actual={p:getattr(model.fusion_convs[p],'ir_stage',p) for p in STAGES}
    types={p:type(model.fusion_convs[p]).__name__ for p in STAGES}
    assert actual==desired,(actual,desired)
    assert all(types[p]==('CrossLayerConcatFusion' if p in expected else 'DirectConcatFusion') for p in STAGES),types
    result={'family':family,'expected_cross_layers':expected,'actual_sources':actual,'module_types':types,
            'upsample_ir_input':input_up,'forward_verified':False,'declared_cross_layers':list(model.yaml.get('cross_layer_stages') or [])}
    if forward:
        model.eval(); ir_native={}; rgb_native={}; fusion_inputs={}; initial={}; hooks=[]
        for p,i in zip(['p1',*STAGES],[0,2,4,6,8]):
            hooks.append(model.backbone_ir[i].register_forward_hook(lambda m,x,y,k=p:ir_native.__setitem__(k,y)))
            if p in STAGES:hooks.append(model.backbone_rgb[i].register_forward_hook(lambda m,x,y,k=p:rgb_native.__setitem__(k,y)))
        for p in STAGES:hooks.append(model.fusion_convs[p].register_forward_pre_hook(lambda m,x,k=p:fusion_inputs.__setitem__(k,x)))
        hooks.append(model.backbone_ir[0].register_forward_pre_hook(lambda m,x:initial.__setitem__('ir',x[0])))
        try:
            rng=torch.Generator().manual_seed(123)
            rgb=torch.rand(1,3,480,640,generator=rng); ir=torch.rand(1,3,240,320,generator=rng)
            with torch.inference_mode():model.forward_pair(rgb,ir)
            initial_expected=F.interpolate(ir,size=rgb.shape[-2:],mode='bilinear',align_corners=False) if input_up else ir
            assert torch.equal(initial['ir'],initial_expected)
            shapes={}
            for p in STAGES:
                actual_rgb,actual_ir=fusion_inputs[p]; source=ir_native[desired[p]]
                target=source if p in expected or source.shape[-2:]==actual_rgb.shape[-2:] else F.interpolate(source,size=actual_rgb.shape[-2:],mode='bilinear',align_corners=False)
                assert torch.equal(actual_rgb,rgb_native[p])
                assert actual_ir.shape==target.shape and torch.allclose(actual_ir,target,rtol=1e-5,atol=1e-6),p
                shapes[p]={'rgb':list(actual_rgb.shape),'ir_source':list(source.shape),'ir_fusion_input':list(actual_ir.shape)}
            result.update(forward_verified=True,ir_backbone_input=list(initial['ir'].shape),shapes=shapes)
        finally:
            for hook in hooks:hook.remove()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);parser.add_argument('--family',choices=MODELS,required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args(); torch.set_num_threads(2)
    model=YOLO(args.model).model.float().cpu()
    result=verify_model(model,args.family,forward=True)
    Path(args.out).write_text(json.dumps(result,indent=2)+'\n')
    print('LAYOUT VERIFIED',args.family,json.dumps(result['actual_sources']),'forward:',result['forward_verified'],flush=True)
