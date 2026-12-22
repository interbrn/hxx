"""Two temporal19 geometric-augmentation controls using the original seed-0 layouts."""
from pathlib import Path

ROOT=Path('/home/huangxinxin/undergraduate-github').resolve()
RUN=ROOT/'runs/detect'
PRETRAINED=Path('/mnt/data/home_data/huangxinxin/undergraduate/.protocol_a_launch_RDJNiW/yolov8n.pt')
SPLIT_SHA={'train':'60349997fecdb2a4d664a21713ffe58440923b02c61e1f33f0ebf030c45eb70a',
           'val':'0fd62eca90bdaa7e7f0cc72a4144b80ec0306727c3ddabc7ddcb5491d972ef24',
           'test':'6a24d42cf28d13adcac70965a978ee7ffb2a3928659beb12da976f463a31cf5e'}
COUNTS={'train':6518,'val':2799,'test':1713}
GEOMETRY={'degrees':8.0,'shear':2.0,'perspective':0.0003}
STAGES=['p2','p3','p4','p5']
MODELS={
    'C_oldgeom':dict(folder=RUN/'temporal19_20261215_223002_WyTgo4x7',parent='temporal_feature_up',cross=[],input_up=False,gpu=2,experiment='temporal_feature_up'),
    'P2_oldgeom':dict(folder=RUN/'temporal19_cross3_fixed_20261219',parent='two_fixed',cross=['p2'],input_up=False,gpu=3,experiment='temporal_cross_all'),
}
COMPARE_KEYS=('epochs','batch','imgsz','nbs','workers','seed','deterministic','optimizer','lr0','lrf','momentum','weight_decay',
    'warmup_epochs','warmup_momentum','warmup_bias_lr','box','cls','dfl','cos_lr','amp','patience','close_mosaic','degrees',
    'translate','scale','shear','perspective','flipud','fliplr','hsv_h','hsv_s','hsv_v','bgr','mosaic','mixup','copy_paste',
    'copy_paste_mode','auto_augment','erasing','crop_fraction','rect','cache','multi_scale','fraction','save','save_best',
    'save_period','val','val_period','iou','max_det','half','pretrained','plots')


def desired_sources(group):
    return {p:f'p{int(p[1:])-1}' if p in MODELS[group]['cross'] else p for p in STAGES}
