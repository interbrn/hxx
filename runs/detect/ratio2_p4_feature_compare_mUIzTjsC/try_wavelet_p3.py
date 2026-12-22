"""First wavelet tool trial: signed P3 inputs, controlled frequency edits, real detection replay."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BASE / "wavelet_tool_deps"))
GROUP = "K_P2cross"
PARENT = "P2P4_cross"
SOURCE = BASE / "cross_modal_bmobg0xv"
OLD_SIX = BASE / "p3_six_ready_fi1vbmbn"
PHASES = ((0, 0), (1, 1))
CONDITIONS = (
    "reconstruct", "old_coarse", "fine_half", "fine_off", "coarse_off",
    "all_details_off", "fine_band1_off", "fine_band2_off", "fine_band3_off",
    "fine_off_energy", "fine_shuffle", "random_same_l2_1", "random_same_l2_2",
)
LABELS = ("fire", "person")

def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def head(model, fused):
    y = [None] * (max(model.FUSION_LAYER_INDICES.values()) + 1)
    for stage, index in model.FUSION_LAYER_INDICES.items():
        y[index] = fused[stage]
    x = fused["p5"]
    for module in model.head:
        if module.f != -1:
            x = y[module.f] if isinstance(module.f, int) else [x if j == -1 else y[j] for j in module.f]
        x = module(x)
        y.append(x if module.i in model.save else None)
    return x[0] if isinstance(x, (tuple, list)) else x

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--math-only", action="store_true")
    args = parser.parse_args()
    from tools.ratio2_complement_runtime import configure_cuda_visibility, check_cuda_visibility
    uuid = None if args.cpu else subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    configure_cuda_visibility(uuid, args.allow_shared_gpu, cpu=args.cpu)

    import numpy as np
    import pywt
    import torch
    import torch.nn.functional as F
    import pytorch_wavelets
    from pytorch_wavelets import DWTForward, DWTInverse
    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid, torch.cuda.device_count())
    device = torch.device("cuda:0" if uuid else "cpu")
    dwt = DWTForward(J=2, wave="haar", mode="periodization").to(device)
    inverse = DWTInverse(wave="haar", mode="periodization").to(device)

    def split(x):
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=False, allow_tf32=False):
            return dwt(x.float())

    def restore(coeff, shape):
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=False, allow_tf32=False):
            return inverse(coeff)[..., :shape[-2], :shape[-1]]

    # Numerical oracle on signed inputs. The detector retains its original TF32 settings.
    rng = np.random.default_rng(20261214)
    math_checks = []
    for height, width in ((60, 80), (15, 20)):
        a = rng.normal(size=(1, 3, height, width)).astype(np.float32)
        x = torch.from_numpy(a).to(device)
        low, high = split(x)
        reconstructed = restore((low, high), x.shape)
        error = float((reconstructed - x).abs().max())
        oracle = pywt.wavedec2(a[0, 0], "haar", mode="periodization", level=2)
        errs = [float(np.max(np.abs(low[0, 0].cpu().numpy() - oracle[0])))]
        for j in range(2):
            for b in range(3):
                errs.append(float(np.max(np.abs(high[j][0, 0, b].cpu().numpy() - oracle[2 - j][b]))))
        if error > 4e-6 or max(errs) > 4e-6:
            raise RuntimeError(f"Wavelet/PyWavelets numerical mismatch: {error}/{max(errs)}")
        math_checks.append(dict(shape=list(a.shape), reconstruction_max_abs=error, pywavelets_max_abs=max(errs)))
    if args.math_only:
        print(json.dumps(dict(device=str(device), checks=math_checks, torch=torch.__version__,
                              pywavelets=pywt.__version__, pytorch_wavelets=pytorch_wavelets.__version__)), flush=True)
        return

    import evaluate_cross_layouts as archive_io
    from evaluate_multi_cross_layouts import MISSING, loader_for
    from check_cross_branch_recovery import get_cases
    from trace_ab import IMAGE_SIZE, associate
    from ultralytics.utils.metrics import box_iou
    from ultralytics.utils.ops import scale_boxes, xywh2xyxy
    from tools.run_ratio2_extensions import sha256

    started = time.time()
    archive_io.LAYOUTS.update(MISSING)
    archives = archive_io.detector_archives()
    prior_manifest = archive_io.read_json(SOURCE / "manifest.json")
    if archives[GROUP].manifest() != prior_manifest["weights"][GROUP]:
        raise RuntimeError("Checkpoint or data contract changed")
    targets, archived_hits, thresholds = get_cases((GROUP,))
    by_identity = {(r["rgb"], r["target_index"]): key for key, r in targets.items()}
    six_data = archive_io.read_json(OLD_SIX / "manifest.json")["examples"]
    six_keys = [by_identity[r["rgb"], r["target_index"]] for r in six_data]
    six_set = set(six_keys)
    focus = {key: "six_coarse_sensitive" for key in six_keys}

    def cohort(key):
        p, g = key in archived_hits[PARENT], key in archived_hits[GROUP]
        return "common_hit" if p and g else "new_loss" if p else "recovered" if g else "common_miss"

    # Match controls by video and short edge without inspecting wavelet outcomes.
    used = set(six_keys)
    for group in ("common_hit", "new_loss", "common_miss", "recovered"):
        candidates = {k for k, r in targets.items() if r["label"] == "fire" and cohort(k) == group and k not in used}
        for reference in six_keys:
            if not candidates:
                break
            r = targets[reference]
            k = min(candidates, key=lambda z: (targets[z]["video"] != r["video"],
                    abs(np.log(max(targets[z]["short_edge"], 1.) / max(r["short_edge"], 1.))), z))
            focus[k] = "matched_" + group
            used.add(k)
            candidates.remove(k)
    if args.smoke:
        focus = {six_keys[0]: "six_coarse_sensitive"}
    frames = sorted({targets[k]["rgb"] for k in focus})
    output = Path(mkdtemp(prefix="wavelet_p3_smoke_" if args.smoke else "wavelet_p3_trial_", dir=BASE))
    (output / "signed_features").mkdir()
    (output / "maps").mkdir()
    data = archives[GROUP].data
    rgb_root = (Path(data["path"]) / data["rgb_dir"]).resolve()
    frame_keys = [Path(p).relative_to(rgb_root).with_suffix("").as_posix() for p in frames]
    official_path = Path(archive_io.read_json(archive_io.REFERENCE / "manifest.json")["splits"]["official_test"]["path"])
    official = set(official_path.read_text().splitlines())
    if not set(frame_keys) <= official:
        raise RuntimeError("Some frames are outside archived TEST")
    subset = output / "frames.txt"
    subset.write_text("\n".join(frame_keys) + "\n")
    validator, loader = loader_for(subset, data, output, 1, device)
    model = archives[GROUP].model(device).eval()
    archive_io.verify_routing(GROUP, model)
    validator.init_metrics(model)
    if uuid:
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True)
        if not any(line.split(",")[0].strip() == str(os.getpid()) and uuid in line for line in apps.splitlines()):
            raise RuntimeError("Physical GPU/PID check failed")
    print(f"OUTPUT {output}\nPID {os.getpid()}\nGPU_UUID {uuid}\nFRAMES {len(frames)}", flush=True)
    cutoff = thresholds[GROUP]
    results, frame_rows, spectra, checks, examples = [], [], [], [], []

    def rms(x):
        return x[0].float().square().mean(0).sqrt().cpu().numpy()

    def decode(raw, p):
        return scale_boxes(p["imgsz"], xywh2xyxy(raw[0, :4].T), p["ori_shape"], ratio_pad=p["ratio_pad"])

    def post(raw, p):
        pred = validator._prepare_pred(validator.postprocess(raw.clone())[0], p).cpu()
        events = list(associate(pred, p["bbox"].cpu(), p["cls"].cpu(), range(len(p["cls"]))))
        order = []
        for c in (0, 1):
            ids = torch.where(pred[:, 5] == c)[0]
            order.extend(ids[pred[ids, 4].argsort(descending=True)].tolist())
        if len(order) != len(events):
            raise RuntimeError("Prediction association order mismatch")
        matched, fp = {}, Counter()
        for index, (label, score, target, iou) in zip(order, events):
            if score < cutoff[label]:
                continue
            if target is None:
                fp[label] += 1
            else:
                matched[int(target)] = (float(score), float(iou), pred[index, :4])
        return matched, fp

    def edit(x, condition, phase, seed):
        shifted = torch.roll(x.float(), phase, (-2, -1))
        low, high = split(shifted)
        high = [z.clone() for z in high]
        low = low.clone()
        if condition == "old_coarse":
            h, w = x.shape[-2:]
            padded = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
            return F.interpolate(F.avg_pool2d(padded, 2, 2), size=padded.shape[-2:],
                                 mode="bilinear", align_corners=False)[..., :h, :w]
        if condition in ("fine_half", "fine_off", "fine_off_energy") or condition.startswith("random_same_l2"):
            high[0] *= .5 if condition == "fine_half" else 0.
        elif condition == "coarse_off":
            high[1].zero_()
        elif condition == "all_details_off":
            high = [z * 0 for z in high]
        elif condition.startswith("fine_band"):
            high[0][:, :, int(condition[9]) - 1].zero_()
        elif condition == "fine_shuffle":
            generator = torch.Generator(device=device).manual_seed(seed)
            ids = torch.randperm(high[0].shape[-2] * high[0].shape[-1], generator=generator, device=device)
            high[0] = high[0].flatten(-2)[..., ids].reshape_as(high[0])
        restored = torch.roll(restore((low, high), shifted.shape), tuple(-p for p in phase), (-2, -1))
        if condition == "fine_off_energy":
            mean = x.mean((-2, -1), keepdim=True)
            old = (x - mean).square().sum((-2, -1), keepdim=True).sqrt()
            new = (restored - mean).square().sum((-2, -1), keepdim=True).sqrt()
            if bool(((new < 1e-9) & (old > 1e-5)).any()):
                raise RuntimeError("Cannot match centered energy in a constant channel")
            restored = mean + (restored - mean) * (old / new.clamp_min(1e-9))
        if condition.startswith("random_same_l2"):
            generator = torch.Generator(device=device).manual_seed(seed + int(condition[-1]))
            noise = torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
            noise -= noise.mean((-2, -1), keepdim=True)
            target_norm = (restored - x).square().sum((-2, -1), keepdim=True).sqrt()
            noise *= target_norm / noise.square().sum((-2, -1), keepdim=True).sqrt().clamp_min(1e-12)
            restored = x + noise
        return restored.to(x.dtype)

    def roi_mean(z, box):
        h, w = z.shape
        box = np.asarray(box) / np.array([640. / w, 480. / h, 640. / w, 480. / h])
        ax = np.maximum(0., np.minimum(np.arange(w) + 1, box[2]) - np.maximum(np.arange(w), box[0]))
        ay = np.maximum(0., np.minimum(np.arange(h) + 1, box[3]) - np.maximum(np.arange(h), box[1]))
        weights = ay[:, None] * ax[None, :]
        return float((z * weights).sum() / weights.sum())

    with torch.inference_mode():
        for fi, batch in enumerate(loader):
            batch = validator.preprocess(batch)
            path = str(Path(batch["im_file"][0]).resolve())
            p = validator._prepare_batch(0, batch)
            if tuple(p["imgsz"]) != IMAGE_SIZE or tuple(p["ori_shape"]) != IMAGE_SIZE:
                raise RuntimeError("Image coordinate contract changed")
            captured = {}
            with ExitStack() as stack:
                for stage, module in model.fusion_convs.items():
                    def before(_module, inputs, stage=stage):
                        captured["RGB_" + stage] = inputs[0].detach()
                        captured["IR_" + stage] = inputs[1].detach()
                    def after(_module, _inputs, value, stage=stage):
                        captured["FUSED_" + stage] = value.detach()
                    stack.enter_context(module.register_forward_pre_hook(before))
                    stack.enter_context(module.register_forward_hook(after))
                native = model(batch["img"])[0]
            fused = {s: captured["FUSED_" + s] for s in ("p2", "p3", "p4", "p5")}
            replay_error = float((head(model, fused) - native).abs().max())
            if replay_error > 2e-5:
                raise RuntimeError("Complete detection-head replay failed")
            old_matches, old_fp = post(native, p)
            old_boxes = decode(native, p)
            base_info = []
            for j in range(len(p["cls"])):
                key = by_identity[path, j]
                row = targets[key]
                gt = p["bbox"][j].cpu()
                c = int(p["cls"][j])
                if c != LABELS.index(row["label"]):
                    raise RuntimeError("GT class/identity mismatch")
                # Six targets must retain exactly the previously audited coordinates.
                prior = next((e for e in six_data if e["rgb"] == path and e["target_index"] == j), None)
                if prior and max(abs(float(gt[k]) - prior["gt_xyxy"][k]) for k in range(4)) > .002:
                    raise RuntimeError("Six-case GT coordinates changed")
                overlap = box_iou(old_boxes, p["bbox"][j, None]).flatten()
                scores = native[0, 4 + c]
                eligible = overlap >= .5
                anchor = int(scores.masked_fill(~eligible, -1).argmax() if eligible.any() else overlap.argmax())
                if j in old_matches:
                    sc, _, box = old_matches[j]
                    distance = (old_boxes - box.to(device)[None]).abs().amax(1) + 100 * (scores - sc).abs()
                    anchor = int(distance.argmin())
                    if float((old_boxes[anchor] - box.to(device)).abs().max()) > .005 or abs(float(scores[anchor]) - sc) > 1e-6:
                        raise RuntimeError("Kept detection/raw-anchor alignment failed")
                if (j in old_matches) != (key in archived_hits[GROUP]):
                    raise RuntimeError(f"Native archived hit mismatch: {path}/{j}")
                base_info.append(dict(key=key, row=row, gt=gt, label=c, anchor=anchor,
                                      score=float(scores[anchor]), iou=float(overlap[anchor])))
            rgb, ir = captured["RGB_p3"], captured["IR_p3"]
            if ir.shape[-2:] != (60, 80) or rgb.shape[-2:] != ir.shape[-2:]:
                raise RuntimeError("P3 native-grid geometry changed")
            saved_maps = {}
            component_summary = {}
            # Decompose the original signed tensors, never their RMS heatmaps.
            for kind in ("RGB", "IR", "FUSED"):
                x = captured[kind + "_p3"]
                low, high = split(x)
                zero_h = [z * 0 for z in high]
                parts = {"native": x, "base": restore((low, zero_h), x.shape)}
                for lev in range(2):
                    h = [z * 0 for z in high]
                    h[lev] = high[lev]
                    parts["detail" + str(lev + 1)] = restore((low * 0, h), x.shape)
                if kind == "IR":
                    for b in range(3):
                        h = [z * 0 for z in high]
                        h[0][:, :, b] = high[0][:, :, b]
                        parts["band" + str(b + 1)] = restore((low * 0, h), x.shape)
                saved_maps.update({kind + "_" + name: rms(value) for name, value in parts.items()})
                energy = float(x.double().square().sum())
                spectrum = {"rgb": path, "modality": kind, "negative_fraction": float((x < 0).float().mean()),
                            "channels": x.shape[1], "base_fraction": float(low.double().square().sum()) / energy}
                for lev in range(2):
                    for band in range(3):
                        spectrum[f"level{lev+1}_band{band+1}_fraction"] = float(high[lev][:, :, band].double().square().sum()) / energy
                spectrum["energy_fraction_sum"] = sum(v for k, v in spectrum.items() if k.endswith("_fraction") and k != "negative_fraction")
                spectra.append(spectrum)
                component_summary[kind] = spectrum
            six_frame = any(info["key"] in six_set for info in base_info)
            if six_frame:
                np.savez_compressed(output / "signed_features" / (Path(path).stem + ".npz"),
                    **{k: v[0].cpu().numpy() for k, v in captured.items()})
            variants = {}
            rec_max, full_replay_max, reconstruct_flips = 0., 0., 0
            for phase_index, phase in enumerate(PHASES):
                for condition in CONDITIONS:
                    if condition == "old_coarse" and phase_index:
                        continue
                    edited = edit(ir, condition, phase, 20261214 + fi * 1000 + phase_index * 100)
                    err = float((edited - ir).abs().max())
                    if condition == "reconstruct":
                        rec_max = max(rec_max, err)
                        if err > 2e-5:
                            raise RuntimeError("Real-feature reconstruction error is too large")
                    mixed = dict(fused)
                    mixed["p3"] = model.fusion_convs["p3"](rgb, edited)
                    current = head(model, mixed)
                    if fi == 0 and condition in ("old_coarse", "fine_off") and phase_index == 0:
                        def replace_input(_module, inputs):
                            return inputs[0], edited
                        with model.fusion_convs["p3"].register_forward_pre_hook(replace_input):
                            direct = model(batch["img"])[0]
                        e = float((direct - current).abs().max())
                        full_replay_max = max(full_replay_max, e)
                        if e > 2e-5:
                            raise RuntimeError("Intervention head/full-forward mismatch")
                    matches, fp = post(current, p)
                    score_matches, _ = post(torch.cat((current[:, :4], native[:, 4:]), 1), p)
                    box_matches, _ = post(torch.cat((native[:, :4], current[:, 4:]), 1), p)
                    boxes = decode(current, p)
                    tag = f"{phase_index}:{condition}"
                    variant_targets = {}
                    for info in base_info:
                        j = info["row"]["target_index"]
                        a, c = info["anchor"], info["label"]
                        score = float(current[0, 4 + c, a])
                        iou = float(box_iou(boxes[a, None], info["gt"][None].to(device))[0, 0])
                        native_hit, perturbed_hit = j in old_matches, j in matches
                        if condition == "reconstruct":
                            reconstruct_flips += native_hit != perturbed_hit
                        if condition == "old_coarse" and info["key"] in six_set and perturbed_hit:
                            raise RuntimeError("Prior six-case coarsening failure was not reproduced")
                        row = {**info["row"], "cohort": cohort(info["key"]), "focus": focus.get(info["key"], "same_frame_other"),
                            "condition": condition, "phase": phase_index, "native_hit": native_hit, "perturbed_hit": perturbed_hit,
                            "restore_scores_hit": j in score_matches, "restore_boxes_hit": j in box_matches,
                            "anchor": a, "native_score": info["score"], "score": score, "score_delta": score - info["score"],
                            "native_iou": info["iou"], "iou": iou, "iou_delta": iou - info["iou"], "threshold": cutoff[info["row"]["label"]],
                            "edit_l2": float((edited - ir).double().square().sum().sqrt()),
                            "energy_ratio": float(edited.double().square().sum() / ir.double().square().sum()),
                            "channel_mean_max_shift": float((edited.mean((-2,-1)) - ir.mean((-2,-1))).abs().max())}
                        for name in ("native", "base", "detail1", "detail2"):
                            z = saved_maps["IR_" + name] ** 2
                            row["ir_roi_" + name + "_mean_square"] = roi_mean(z, info["gt"].tolist())
                        results.append(row)
                        variant_targets[j] = dict(score=score, iou=iou, hit=perturbed_hit, box=boxes[a].cpu().tolist())
                    frame_rows.append(dict(rgb=path, condition=condition, phase=phase_index,
                        fire_hits=sum(int(p["cls"][j]) == 0 for j in matches),
                        person_hits=sum(int(p["cls"][j]) == 1 for j in matches),
                        fire_fp_candidates=fp["fire"], person_fp_candidates=fp["person"],
                        native_fire_fp_candidates=old_fp["fire"], native_person_fp_candidates=old_fp["person"]))
                    if six_frame:
                        variants[tag] = variant_targets
                    del edited, mixed, current
            if reconstruct_flips:
                raise RuntimeError("Reconstruction-only control changed archived detections")
            checks.append(dict(rgb=path, head_replay_max_abs=replay_error, real_reconstruction_max_abs=rec_max,
                               intervention_full_forward_max_abs=full_replay_max, reconstruction_hit_flips=reconstruct_flips))
            if six_frame:
                np.savez_compressed(output / "maps" / (Path(path).stem + ".npz"), **saved_maps)
                for info in base_info:
                    if info["key"] in six_set:
                        prior = next(e for e in six_data if e["rgb"] == path and e["target_index"] == info["row"]["target_index"])
                        examples.append(dict(rgb=path, target_index=info["row"]["target_index"], gt=info["gt"].tolist(),
                            crop=prior["crop_xyxy"], ir=str(Path(data["path"]) / data["thermal_dir"] / Path(path).relative_to(rgb_root)),
                            native_score=info["score"], native_iou=info["iou"], native_box=old_boxes[info["anchor"]].cpu().tolist(),
                            variants={k: v[info["row"]["target_index"]] for k,v in variants.items()}))
            print(f"FRAME {fi+1}/{len(frames)} targets={len(base_info)}", flush=True)
            write_csv(output / "target_effects.csv", results)
            write_csv(output / "frame_effects.csv", frame_rows)
    write_csv(output / "frequency_energy.csv", spectra)
    write_csv(output / "checks.csv", checks)
    grouped = defaultdict(list)
    for row in results:
        grouped[row["focus"], row["label"], row["condition"], row["phase"]].append(row)
    summary_rows = []
    for (group, label, condition, phase), rows in sorted(grouped.items()):
        lost = [r for r in rows if r["native_hit"] and not r["perturbed_hit"]]
        summary_rows.append(dict(focus=group, label=label, condition=condition, phase=phase, targets=len(rows),
            native_hits=sum(r["native_hit"] for r in rows), hits=sum(r["perturbed_hit"] for r in rows), lost=len(lost),
            newly_hit=sum(not r["native_hit"] and r["perturbed_hit"] for r in rows),
            score_delta_median=float(np.median([r["score_delta"] for r in rows])),
            iou_delta_median=float(np.median([r["iou_delta"] for r in rows])),
            score_only=sum(r["restore_scores_hit"] and not r["restore_boxes_hit"] for r in lost),
            box_only=sum(r["restore_boxes_hit"] and not r["restore_scores_hit"] for r in lost),
            either=sum(r["restore_scores_hit"] and r["restore_boxes_hit"] for r in lost),
            joint_or_other=sum(not r["restore_scores_hit"] and not r["restore_boxes_hit"] for r in lost)))
    write_csv(output / "cohort_summary.csv", summary_rows)
    dump(output / "examples.json", examples)
    state = dict(tool="pytorch_wavelets DWTForward/DWTInverse", pywavelets=pywt.__version__,
        pytorch_wavelets=pytorch_wavelets.__version__, torch=torch.__version__, model=GROUP, parent=PARENT,
        archive=archives[GROUP].manifest(), checkpoint_inherited_hash_matches=True, script_sha256=sha256(Path(__file__)),
        git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
        gpu_uuid=uuid,pid=os.getpid(),smoke=args.smoke,elapsed_seconds=time.time()-started,
        frames=len(frames),all_targets=sum(len(v) for v in [[r for r in results if r["condition"]=="reconstruct" and r["phase"]==0]]),
        selected_focus=Counter(focus.values()),focus=[{**targets[k],"focus":v,"cohort":cohort(k)} for k,v in focus.items()],
        wavelet="haar",levels=2,padding="periodization",phases=PHASES,math_checks=math_checks,checks=checks,
        scope="Selected TEST-frame pilot, six previously coarsening-sensitive fires plus video/size-matched comparison cohorts and all same-frame targets. No training or full TEST AP.",
        controls="Full reconstruction, original meanpool+bilinear coarsening, two Haar grid phases, per-channel centered-energy restoration, shuffled high-frequency coefficients, two random perturbations with equal per-channel L2.",
        limitations=["Frequency bands are not pure texture or semantics.","Box regions mix foreground and background.",
            "Small selected cohort does not estimate full TEST or cross-seed effects.","Two grid phases are sensitivity checks, not an exhaustive phase analysis.",
            "Random equal-L2 edits and shuffled coefficients are artificial interventions, not natural low-resolution sensors.",
            "ROI component energies need not sum to the original ROI energy; global orthogonal coefficients do.",
            "Paired effects are within one frozen model, not architectural causal effects across independently trained weights."])
    dump(output / "summary.json", state)
    print("COMPLETE", output, flush=True)

if __name__ == "__main__":
    main()
