"""Four previously evaluated actual layouts and their physical GPU assignment."""
from pathlib import Path

ROOT=Path('/home/huangxinxin/undergraduate-github').resolve()
RUN=ROOT/'runs/detect'
A_E=RUN/'temporal19_20261215_223002_WyTgo4x7'
OLD_CROSS=RUN/'temporal19_cross6_20261218'
P4=RUN/'temporal19_cross_p4_20261220'
PRETRAINED=Path('/mnt/data/home_data/huangxinxin/undergraduate/.protocol_a_launch_RDJNiW/yolov8n.pt')
DATA_ROOT=Path('/mnt/data/home_data/huangxinxin/undergraduate/RGBT-3M')
STAGES=('p2','p3','p4','p5')
MODELS={
    'C': {'gpu':3,'cross':[],'input_up':False,'experiment':'temporal_feature_up','folder':A_E,'parent':'temporal_feature_up','args_name':'temporal_feature_up','model':ROOT/'configs/yolov8n_dual_concat_ratio2.yaml'},
    'E': {'gpu':1,'cross':[],'input_up':True,'experiment':'temporal_input_up','folder':A_E,'parent':'temporal_input_up','args_name':'temporal_input_up','model':ROOT/'configs/yolov8n_dual_input_up_ratio2.yaml'},
    'two_three_five': {'gpu':2,'cross':['p2','p3','p5'],'input_up':False,'experiment':'temporal_cross_all','folder':OLD_CROSS,'parent':'two_three_five','args_name':'two_five','model':OLD_CROSS/'inputs/yolov8n_dual_two_five_ratio2.yaml'},
    'four': {'gpu':3,'cross':['p4'],'input_up':False,'experiment':'temporal_cross_all','folder':P4,'parent':'four','args_name':'four','model':P4/'inputs/yolov8n_dual_four_ratio2.yaml'},
}
SPLIT_SHA={
    'train':'60349997fecdb2a4d664a21713ffe58440923b02c61e1f33f0ebf030c45eb70a',
    'val':'0fd62eca90bdaa7e7f0cc72a4144b80ec0306727c3ddabc7ddcb5491d972ef24',
    'test':'6a24d42cf28d13adcac70965a978ee7ffb2a3928659beb12da976f463a31cf5e',
}
COUNTS={'train':6518,'val':2799,'test':1713}
SOURCE_SHA={'train.py':'d582e3242a0c131b601344a55cd27b0bc0517b01c03d4213214a81fca9ba5978',
            'ultralytics/nn/tasks.py':'6c7127358b7586f40fc2514d778c438b8a84f6c9fd0d78d76f6ed54bf912e314',
            'pretrained':'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'}


def desired_sources(family):
    stages=MODELS[family]['cross']
    return {p:f'p{int(p[1:])-1}' if p in stages else p for p in STAGES}
