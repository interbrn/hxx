"""Paired fixed-weight RGB/IR input-detail and feature-grid control on temporal19."""
import argparse
import json
import os
import sys
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/home/huangxinxin/undergraduate-github')
sys.path.insert(0, str(ROOT))
from tools.ratio2_complement_runtime import configure_cuda_visibility, check_cuda_visibility

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', required=True)
parser.add_argument('--check', action='store_true')
parser.add_argument('--weights', nargs='+', choices=['C', 'E', 'A_ratio1'], default=['C', 'E'])
parser.add_argument('--gpu', type=int, choices=range(4), default=3)
args = parser.parse_args()
uuid = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
configure_cuda_visibility(uuid, True, cpu=False)
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from ultralytics import YOLO
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou
import protocol as p

torch.set_num_threads(2)
cv2.setNumThreads(0)
check_cuda_visibility(uuid, torch.cuda.device_count())
device = torch.device('cuda:0')
OUT = Path(args.output).resolve()
OUT.mkdir(parents=True, exist_ok=False)
p.args, p.OUT, p.device = args, OUT, device
RUN = ROOT / 'runs/detect/temporal19_20261215_223002_WyTgo4x7'
GROUPS = {'C': 'temporal_feature_up', 'E': 'temporal_input_up'}
HIST = ROOT/'runs/detect/ratio2_queue_o6cqKDDf/results/A_ratio1/train_tqpn9oge'
ROUTES = ('H', 'L_input', 'L_feature')
data = yaml.safe_load((RUN / GROUPS['C'] / 'args.yaml').read_text())['data']
if 'A_ratio1' in args.weights:
    assert args.weights == ['A_ratio1'], 'The historical reference is evaluated separately.'
    historical_test = set((ROOT/'splits/rgbt3m_protocol_a/test.txt').read_text().splitlines())
    new_test = Path(data['test']).read_text().splitlines()
    old_train = set((HIST/'train.txt').read_text().splitlines())
    old_val = set((HIST/'val.txt').read_text().splitlines())
    intersection = [s for s in new_test if s in historical_test and s not in old_train and s not in old_val]
    assert len(intersection) == 517
    eligible = OUT/'historical_test_intersection.txt'
    eligible.write_text('\n'.join(intersection)+'\n')
    data = {**data, 'train':str(HIST/'train.txt'), 'val':str(HIST/'val.txt'), 'test':str(eligible)}
selections = p.samples(data)


def dump(name, obj):
    p.dump(name, obj)


def high_ir(paths):
    rgb_root = Path(data['path']) / data['rgb_dir']
    ir_root = Path(data['path']) / data['thermal_dir']
    images = []
    for path in paths:
        ir_path = ir_root / Path(path).relative_to(rgb_root)
        raw = cv2.imread(str(ir_path))
        if raw is None or raw.shape != (480, 640, 3):
            raise RuntimeError(f'Expected native 640x480 IR: {ir_path}, {None if raw is None else raw.shape}')
        images.append(raw[:, :, ::-1].transpose(2, 0, 1).copy())
    return torch.from_numpy(np.stack(images)).to(device).float() / 255


def make_regions(v, batch):
    local, meta, prepared = [], [], []
    for j, frame in enumerate(batch['im_file']):
        item = v._prepare_batch(j, batch)
        if tuple(item['ori_shape']) != (480, 640) or tuple(item['imgsz']) != (480, 640):
            raise RuntimeError('Annotation geometry changed')
        boxes = item['bbox'].cpu().numpy()
        cls = item['cls'].cpu().numpy().astype(int)
        bg = p.backgrounds(boxes, frame)
        rois = np.asarray([*boxes, *bg], dtype=np.float32).reshape(-1, 4)
        video = Path(frame).stem.split('_frame_')[0]
        local.append(rois)
        prepared.append((item, boxes, cls))
        for k, (box, c) in enumerate(zip(rois, [*cls, *([2] * len(bg))])):
            area = float((box[2] - box[0]) * (box[3] - box[1]))
            meta.append({'frame': frame, 'target': k if k < len(boxes) else k-len(boxes),
                         'class': p.names[int(c)], 'class_id': int(c), 'video': video,
                         'area': area, 'size': p.area_bin(area),
                         'short_edge': float(min(box[2]-box[0], box[3]-box[1]))})
    n = max(map(len, local))
    frac = (torch.arange(5, device=device)+.5)/5
    physical = torch.zeros((len(local), n, 25, 2), device=device)
    for j, boxes in enumerate(local):
        b = torch.as_tensor(boxes, device=device)
        xs = b[:, 0, None]+(b[:, 2]-b[:, 0])[:, None]*frac
        ys = b[:, 1, None]+(b[:, 3]-b[:, 1])[:, None]*frac
        physical[j, :len(b)] = torch.stack((xs[:, None, :].expand(-1, 5, -1),
                                           ys[:, :, None].expand(-1, -1, 5)), dim=-1).reshape(-1, 25, 2)
    return local, meta, prepared, physical


def measure(feature, physical, local, prepared, stride, scale, test):
    # Same RGB-coordinate 5x5 sampling as previous temporal19 diagnostics.
    grid = ((physical-.5*scale)/stride+.5)*physical.new_tensor([2/feature.shape[-1], 2/feature.shape[-2]])-1
    region = F.grid_sample(feature.float(), grid, padding_mode='border', align_corners=False)
    pooled = region.mean(-1)
    features = torch.cat([pooled[j, :, :len(x)].T for j, x in enumerate(local)]).cpu().numpy()
    if not test:
        return features, None
    z = region.reshape(region.shape[0], region.shape[1], physical.shape[1], 5, 5)
    rms = z.square().mean((1, 3, 4)).sqrt()
    frame_rms = feature.float().square().mean((1, 2, 3)).sqrt().clamp_min(1e-8)
    relative = rms/frame_rms[:, None]
    spatial = z.var(dim=(3, 4), unbiased=False).mean(1).sqrt()/rms.clamp_min(1e-8)
    grad = ((z.diff(dim=-1).square().mean((1, 3, 4)) + z.diff(dim=-2).square().mean((1, 3, 4)))/2).sqrt()/rms.clamp_min(1e-8)
    # Frame-local target-to-background contrast, choosing a nearby size-compatible unlabeled ROI.
    contrast = torch.full_like(relative, float('nan'))
    for j, (rois, (_, boxes, _)) in enumerate(zip(local, prepared)):
        n_gt = len(boxes)
        if len(rois) <= n_gt:
            continue
        center = (rois[:, :2] + rois[:, 2:])/2
        wh = (rois[:, 2:] - rois[:, :2]).clip(1e-4)
        for k in range(n_gt):
            distance = np.linalg.norm((center[n_gt:] - center[k])/wh[k].clip(8), axis=1)
            size_cost = np.abs(np.log(wh[n_gt:]/wh[k])).sum(1)
            near = n_gt + int(np.argmin(distance + 2*size_cost))
            contrast[j, k] = relative[j, k] - relative[j, near]
    def flatten(a):
        return torch.cat([a[j, :len(x)] for j, x in enumerate(local)]).cpu().numpy()
    return features, np.column_stack([flatten(a) for a in (relative, spatial, grad, contrast)])


def detection(v, raw, prediction, item, boxes, cls):
    pred = v._prepare_pred(prediction, item).cpu().numpy()
    hits, fps = p.actual_hit(pred, boxes, cls)
    candidate = raw.T
    raw_boxes = ops.scale_boxes(item['imgsz'], ops.xywh2xyxy(candidate[:, :4]), item['ori_shape'], ratio_pad=item['ratio_pad'])
    overlap = box_iou(torch.as_tensor(boxes, device=device), raw_boxes) if len(boxes) else None
    return pred, hits, fps, candidate, overlap


def probe_rows(group, arrays, labels):
    rows = []
    for layer in arrays['H']['train']:
        # Each route gets the same capacity and its own TRAIN/VAL fit.
        for route in ROUTES:
            p.write_probe({s: arrays[route][s][layer] for s in selections}, labels, rows, route, layer)
    p.table(group+'_probe.csv', rows)
    # The H-fitted probe applied without refitting tests retention of the same readout.
    frozen = []
    for layer in arrays['H']['train']:
        src = arrays['H']['train'][layer].astype(np.float64)
        mu, sd = src.mean(0), src.std(0).clip(1e-6)
        z = (src-mu)/sd
        q = min(16, z.shape[1], z.shape[0]-1)
        _, vec = np.linalg.eigh(z.T@z/max(1, len(z)))
        proj = vec[:, -q:]
        scale = (z@proj).std(0).clip(1e-6)
        def transform(x):
            return np.pad(((x-mu)/sd)@proj/scale, ((0, 0), (0, 1)), constant_values=1)
        for task, (positive, negative) in p.TASKS.items():
            sel = {s: np.isin(y, (positive, negative)) for s, y in labels.items()}
            y = {s: (labels[s][sel[s]] == positive).astype(int) for s in labels}
            if any(len(np.unique(ys)) != 2 for ys in y.values()):
                continue
            train, val = [transform(arrays['H'][s][layer][sel[s]]) for s in ('train', 'val')]
            w = np.where(y['train'] == 1, .5/(y['train'] == 1).sum(), .5/(y['train'] == 0).sum())
            gram, rhs = train.T@(w[:, None]*train), train.T@(w*y['train'])
            def ba(pred, truth):
                return float(np.mean([(pred[truth == c] == c).mean() for c in (0, 1)]))
            fits = []
            for alpha in (.001, .01, .1, 1.):
                reg = np.eye(gram.shape[0])*alpha
                reg[-1, -1] = 0
                beta = np.linalg.solve(gram+reg, rhs)
                fits.append((ba(val@beta >= .5, y['val']), alpha, beta))
            val_ba, alpha, beta = max(fits, key=lambda x: x[0])
            for route in ROUTES:
                pred = transform(arrays[route]['test'][layer][sel['test']])@beta >= .5
                frozen.append({'route': route, 'layer': layer, 'task': task, 'alpha': alpha,
                               'val_ba_H': val_ba, 'test_ba': ba(pred, y['test']),
                               'positive_recall': float(pred[y['test'] == 1].mean()),
                               'negative_recall': float((~pred[y['test'] == 0]).mean())})
    p.table(group+'_frozen_probe.csv', frozen)


def run(group):
    pt = HIST/'A_ratio1/weights/best.pt' if group=='A_ratio1' else RUN/GROUPS[group]/'weights/best.pt'
    model = YOLO(str(pt)).model.float().eval().to(device)
    model.fuse(verbose=False)
    assert model.resolution_ratio == (1 if group=='A_ratio1' else 2) and model.fusion_type == 'concat'
    native_input_up = bool(model.yaml.get('upsample_ir_input'))
    assert native_input_up == (group == 'E')
    capture, handles, layer_p = {}, [], {}
    def hook(key, module, level, pre=False):
        layer_p[key] = level
        if pre:
            handles.append(module.register_forward_pre_hook(lambda m, x: capture.__setitem__(key, x[1].detach())))
        else:
            handles.append(module.register_forward_hook(lambda m, x, y: capture.__setitem__(key, y.detach())))
    for level, idx in zip(range(1, 6), (0, 2, 4, 6, 8)):
        hook(f'IR_P{level}', model.backbone_ir[idx], level)
    for level, idx in zip(range(2, 6), (18, 21, 24, 27)):
        fusion = model.fusion_convs[f'p{level}']
        assert getattr(fusion, 'ir_stage', f'p{level}') == f'p{level}'
        hook(f'Aligned_P{level}', fusion, level, pre=True)
        hook(f'Fused_P{level}', fusion, level)
        hook(f'Neck_P{level}', model.model[idx], level)
        hook(f'HeadCls_P{level}', model.model[-1].cv3[level-2][-2], level)
    handles.append(model.backbone_rgb[2].register_forward_hook(lambda m, x, y: capture.__setitem__('RGB_P2', y.detach())))
    handles.append(model.backbone_ir[0].register_forward_pre_hook(lambda m, x: capture.__setitem__('IR_input', x[0].detach())))
    layer_p['IR_input'] = 0
    arrays = {route: {} for route in ROUTES}
    labels, metadata, shapes = {}, {}, {}
    det, fp, stats, preds = ({r: [] for r in ROUTES} for _ in range(4))
    images, annotations = [], []
    max_canvas_error = max_low_error = max_rgb_error = max_native_error = 0.
    for split, (path, count) in selections.items():
        v, loader = p.validator_for(data, path, 8)
        if split == 'test':
            v.init_metrics(model)
        split_feat = {r: defaultdict(list) for r in ROUTES}
        region_meta = []
        seen = 0
        for batch in loader:
            batch = v.preprocess(batch)
            rgb = batch['img'][:, 3:]
            high = high_ir(batch['im_file'])
            low = F.interpolate(batch['img'][:, :3], scale_factor=.5, mode='area')
            # temporal19 keeps the native IR canvas; _predict_once does the float area reduction.
            max_canvas_error = max(max_canvas_error, float((high-batch['img'][:, :3]).abs().max()))
            if max_canvas_error > 1e-6:
                raise RuntimeError(f'Original IR differs from temporal19 canvas: {max_canvas_error}')
            original_error = float((F.avg_pool2d(high, 2)-low).abs().max())
            max_low_error = max(max_low_error, original_error)
            if seen == 0:
                p.log(group, split, 'native canvas shape', tuple(batch['img'].shape), 'native canvas max error', max_canvas_error,
                      'original area max', original_error, 'first frame', batch['im_file'][0])
            if original_error > 1e-6:
                raise RuntimeError(f'Low IR mismatch with original area averaging: {original_error}')
            local, meta, prepared, physical = make_regions(v, batch)
            region_meta.extend(meta)
            if split == 'test':
                for j, (frame, (_, boxes, cls)) in enumerate(zip(batch['im_file'], prepared)):
                    imgid = seen+j+1
                    images.append({'id': imgid, 'width': 640, 'height': 480, 'file_name': frame})
                    for box, c in zip(boxes, cls):
                        w, h = float(box[2]-box[0]), float(box[3]-box[1])
                        annotations.append({'id': len(annotations)+1, 'image_id': imgid, 'category_id': int(c)+1,
                                            'bbox': [float(box[0]), float(box[1]), w, h], 'area': w*h, 'iscrowd': 0})
            rgb_ref = None
            with torch.inference_mode():
                for route in ROUTES:
                    # Both weights use identical DirectConcatFusion modules. Only execution path changes.
                    model.resolution_ratio = 1 if route == 'H' else 2
                    model.yaml['upsample_ir_input'] = route == 'L_input'
                    capture.clear()
                    output = model.forward_pair(rgb, high if route == 'H' else low)
                    expected_ir = high if route == 'H' else F.interpolate(low, scale_factor=2, mode='bilinear', align_corners=False) if route == 'L_input' else low
                    assert torch.equal(expected_ir, capture['IR_input'])
                    if rgb_ref is None:
                        rgb_ref = capture['RGB_P2'].clone()
                    else:
                        max_rgb_error = max(max_rgb_error, float((rgb_ref-capture['RGB_P2']).abs().max()))
                        assert max_rgb_error < 1e-6
                    if seen == 0 and split == 'train' and ((group == 'C' and route == 'L_feature') or (group == 'E' and route == 'L_input') or (group=='A_ratio1' and route=='H')):
                        # Confirm the controlled path reproduces the model's normal native forward.
                        native_raw = output[0].clone()
                        normal = model(batch['img'])[0]
                        max_native_error = float((native_raw-normal).abs().max())
                        assert max_native_error < 1e-5
                    route_shapes = {k: list(capture[k].shape[1:]) for k in layer_p}
                    if route in shapes:
                        assert route_shapes == shapes[route]
                    else:
                        shapes[route] = route_shapes
                    for key, level in layer_p.items():
                        scale = 2 if route == 'L_feature' and (key.startswith('IR_')) else 1
                        feat, stat = measure(capture[key], physical, local, prepared, 2**level*scale, scale, split == 'test')
                        split_feat[route][key].append(feat)
                        if stat is not None:
                            stats[route].extend({'layer': key, **m, 'relative_rms': float(row[0]), 'spatial_variation': float(row[1]),
                                                 'relative_gradient': float(row[2]), 'local_contrast': float(row[3])} for m, row in zip(meta, stat))
                    if split == 'test':
                        pred = v.postprocess(output[0].clone())
                        ends = np.cumsum([x.shape[-2]*x.shape[-1] for x in output[1]])
                        for j, (item, boxes, cls) in enumerate(prepared):
                            frame = batch['im_file'][j]
                            kept, hit, fps, raw, iou = detection(v, output[0][j], pred[j], item, boxes, cls)
                            for k, (box, c) in enumerate(zip(boxes, cls)):
                                w, h = float(box[2]-box[0]), float(box[3]-box[1])
                                qualified = iou[k] >= .5
                                score = raw[:, 4+int(c)]
                                stage_scores = [float(score[a:b][qualified[a:b]].max()) if qualified[a:b].any() else 0. for a, b in zip([0,*ends[:-1]], ends)]
                                best = int(torch.where(qualified, score, -1.).argmax()) if qualified.any() else -1
                                det[route].append({'frame': frame, 'target': k, 'class': p.names[int(c)], 'video': Path(frame).stem.split('_frame_')[0],
                                                   'area': w*h, 'size': p.area_bin(w*h), 'short_edge': min(w,h), 'hit': bool(hit[k]),
                                                   'max_raw_iou': float(iou[k].max()), 'qualified_score': max(stage_scores),
                                                   'best_raw_stage': f'P{2+np.searchsorted(ends,best,side="right")}' if best >= 0 else '',
                                                   **{f'P{stage}_score': s for stage,s in zip(range(2,6),stage_scores)}})
                            for x1,y1,x2,y2,sc,c in kept:
                                preds[route].append({'image_id': seen+j+1, 'category_id': int(c)+1, 'bbox': [float(x1),float(y1),float(x2-x1),float(y2-y1)], 'score': float(sc)})
                            for c in (0,1):
                                fp[route].append({'frame': frame, 'class': p.names[c], 'fp': fps[c]})
            seen += len(local)
            if seen % 200 == 0:
                p.log(group, split, seen, count)
        assert seen == count
        labels[split] = np.asarray([m['class_id'] for m in region_meta])
        metadata[split] = region_meta
        for route in ROUTES:
            arrays[route][split] = {k: np.concatenate(v) for k,v in split_feat[route].items()}
        p.log(group, split, 'complete', seen, 'regions', len(region_meta))
    for handle in handles:
        handle.remove()
    dump(group+'_shapes.json', shapes)
    for route in ROUTES:
        prefix = group+'_'+route
        p.table(prefix+'_targets.csv', det[route])
        p.table(prefix+'_fp.csv', fp[route])
        p.table(prefix+'_spatial.csv', stats[route])
        dump(prefix+'_pred.json', preds[route])
        if not args.check:
            p.table(prefix+'_coco.csv', p.eval_coco(images, annotations, preds[route]))
    probe_rows(group, arrays, labels)
    dump(group+'_manifest.json', {'weights': str(pt), 'sha256': p.sha(pt), 'native_route': 'H' if group=='A_ratio1' else 'L_input' if native_input_up else 'L_feature',
                                 'max_native_canvas_error': max_canvas_error, 'max_low_area_error': max_low_error, 'max_rgb_error': max_rgb_error, 'max_native_replay_error': max_native_error,
                                 'selected': {s: n for s,(_,n) in selections.items()}, 'gpu_uuid': uuid,
                                 'regions': {s: {'n': len(metadata[s]), 'signature': __import__('hashlib').sha256(json.dumps(metadata[s],sort_keys=True).encode()).hexdigest()} for s in labels}})
    del model
    torch.cuda.empty_cache()
    p.log(group, 'FINISHED')


p.log('PID', os.getpid(), 'PHYSICAL GPU', args.gpu, uuid, 'frames', {s: n for s,(_,n) in selections.items()})
dump('manifest.json', {'gpu': uuid, 'pid': os.getpid(), 'weights': args.weights, 'splits': {s:p.sha(data[s]) for s in selections}, 'script_sha256': p.sha(__file__), 'check':args.check})
for group in args.weights:
    run(group)
p.log('COMPLETED', OUT)
