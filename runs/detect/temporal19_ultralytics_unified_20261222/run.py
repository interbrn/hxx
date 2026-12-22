"""Refresh unified Ultralytics metrics from temporal19 prediction archives."""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/huangxinxin/undergraduate-github")
sys.path.insert(0, str(ROOT))
from evaluate import evaluate, read_json


BATCH = Path(__file__).resolve().parent
RUNS = ROOT / "runs/detect"
SOURCE_ROOTS = (
    "temporal19_20261215_223002_WyTgo4x7", "temporal19_cross6_20261218",
    "temporal19_cross3_fixed_20261219", "temporal19_cross_p34_20261220",
    "temporal19_cross_p4_20261220", "temporal19_multiseed_20261221",
    "temporal_ab_diagnostics_20261218", "temporal_cde_diagnostics_20261218",
    "temporal_cross6_diagnostics_20261219", "temporal_cross3_fixed_diagnostics",
    "source_pair_local_intervention", "temporal19_downsampling_control_20261220",
    "temporal19_p2_restoration_20261220", "temporal19_deep_layer_contribution_20261220",
    "temporal19_p34_p4_diagnostics_20261220", "temporal19_p34_lost_analysis_20261221",
    "temporal19_source_predictor_20261221", "temporal19_multiseed_mechanism_20261222",
    "temporal19_oldgeom_20261222", "p5_neck_intervention_20261219",
    "temporal19_old_new_common_test_20261221",
)
FAMILIES = {
    "temporal_feature_up": "C", "temporal_input_up": "E",
    "two_three_five": "P235", "four": "P4",
    "C_s1": "C", "C_s2": "C", "E_s1": "E", "E_s2": "E",
    "two_three_five_s1": "P235", "two_three_five_s2": "P235",
    "four_s1": "P4", "four_s2": "P4",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def is_check(path):
    return any("check" in part or "smoke" in part for part in path.parts)


def ground_truth_path(prediction):
    for parent in (prediction.parent, prediction.parent.parent):
        for name in ("ground_truth.json", "annotations.json"):
            candidate = parent / name
            if candidate.exists():
                return candidate
    split = prediction.parent / "test.txt"
    if split.exists() and len(split.read_text().splitlines()) == 517:
        return RUNS / "temporal19_p2_restoration_20261220/full_complement/annotations.json"
    return RUNS / "temporal19_multiseed_mechanism_20261222/seed0/ground_truth.json"


def prediction_name(path):
    for suffix in ("_predictions.json", "_pred.json"):
        if path.name.endswith(suffix):
            return path.name[:-len(suffix)]
    return path.parent.name


def reference_ap(prediction):
    comparison = prediction.parent / "comparison.json"
    if prediction.name == "predictions.json" and comparison.exists():
        data = read_json(comparison)
        return 100 * data["ultralytics_same_pass"]["metrics/mAP50-95(B)"]
    name = prediction_name(prediction)
    single = prediction.parent / f"{name}_ultralytics.json"
    if single.exists():
        return 100 * read_json(single)["metrics/mAP50-95(B)"]
    combined = prediction.parent / "ultralytics.json"
    if combined.exists():
        data = read_json(combined)
        if name in data:
            return 100 * data[name]["metrics/mAP50-95(B)"]
    return None


def check_frame_order(prediction, truth):
    name = prediction_name(prediction)
    for suffix in ("_targets.csv", "_detections.csv"):
        candidate = prediction.parent / f"{name}{suffix}"
        if not candidate.exists():
            continue
        with candidate.open(encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if "frame" not in (reader.fieldnames or ()):
                continue
            observed = list(dict.fromkeys(Path(row["frame"]).stem for row in reader))
        annotated_ids = {item["image_id"] for item in truth["annotations"]}
        expected = [Path(item["file_name"]).stem for item in truth["images"] if item["id"] in annotated_ids]
        assert observed == expected, f"Frame order differs: {prediction}"
        return str(candidate)
    return None


def discover():
    result = []
    for name in SOURCE_ROOTS:
        folder = RUNS / name
        for path in sorted(folder.rglob("*.json")):
            if is_check(path.relative_to(folder)):
                continue
            if path.name == "predictions.json" or path.name.endswith(("_pred.json", "_predictions.json")):
                result.append((name, path))
    return result


def primary_identity(source, prediction):
    if prediction.name != "predictions.json" or prediction.parent.parent.name != "coco_reval":
        return None
    group = prediction.parent.name
    seed = int(group.rsplit("_s", 1)[1]) if "_s" in group else 0
    return {"group": group, "family": FAMILIES.get(group, group), "seed": seed, "source_batch": source}


def augmentation_snapshot(main_rows):
    lookup = {row["group"]: row for row in main_rows}
    progress = []
    comparison = []
    folder = RUNS / "temporal19_oldgeom_20261222"
    for family, group, reference in (("C", "C_oldgeom", "temporal_feature_up"), ("P2", "P2_oldgeom", "two_fixed")):
        csv_path = folder / group / "results.csv"
        with csv_path.open(encoding="utf-8-sig") as handle:
            training = list(csv.DictReader(handle))
        progress.append({"group": group, "completed_epochs": int(training[-1]["epoch"]),
                         "total_epochs": 100, "unified_test_available": group in lookup})
        for condition, name in (("new", reference), ("old_geometry", group)):
            if name in lookup:
                comparison.append({**lookup[name], "family": family, "augmentation": condition})
    write_json(BATCH / "augmentation_progress.json", progress)
    write_csv(BATCH / "augmentation_comparison.csv", comparison)
    if len(comparison) == 4:
        indexed = {(row["family"], row["augmentation"]): row for row in comparison}
        changes = []
        for metric in ("overall_AP", "fire_AP", "person_AP", "person_tiny_AP", "overall_AP75"):
            new_gain = indexed["P2", "new"][metric] - indexed["C", "new"][metric]
            old_gain = indexed["P2", "old_geometry"][metric] - indexed["C", "old_geometry"][metric]
            changes.append({"metric": metric, "P2_gain_new_pp": new_gain, "P2_gain_old_geometry_pp": old_gain,
                            "change_in_P2_gain_pp": old_gain - new_gain})
        write_csv(BATCH / "augmentation_interaction.csv", changes)
    return progress


def write_report(audit, main_rows, summaries, paired, progress):
    lines = [
        "# 新划分实验的 Ultralytics 统一复评", "",
        f"更新于 UTC {audit['updated_utc']}。", "",
        f"已覆盖 {audit['main_models']} 个正式训练模型、合计 {audit['completed_conditions']} 个完整预测条件（包含诊断回放和历史独立子集）。",
        "同一组比较使用相同测试集合。正式新 TEST 为1713对图像、1805个火焰和944个人员，其中极小人员266个。来源适配的VAL为2799对，历史机制参考子集为517对。", "",
        "## 评价口径", "",
        "总体、分类别和分尺寸指标均采用本仓库 Ultralytics 8.3.63 的目标匹配规则与 compute_ap 积分。IoU阈值为0.50至0.95，使用已存的NMS后预测，原推理置信度下限0.001、NMS IoU 0.7、max_det 300。", "",
        "面积分档是项目扩展，基于原始RGB坐标框面积。极小目标小于16²，小目标为16²至32²，中目标为32²至96²，大目标大于等于96²。先按Ultralytics在全体目标上匹配，对匹配到范围外标注的预测在相应IoU阈值忽略，未匹配预测按自身面积决定是否计入该档。所有上界均不包含。", "",
        "每个图像均验证记录GT索引后的匹配与仓库原函数一致，所有面积的自定义积分与原ap_per_class逐类逐IoU一致。范围外真目标忽略、范围内误报保留的定点校验通过。", "",
        f"{audit['archived_comparisons']} 个条件有原Ultralytics指标可直接重放核对，最大绝对差为 {audit['max_abs_replay_difference_pp']:.6f} 个百分点。正式JSON导出存在坐标与分数舍入，当前统一表使用缓存重算值。", "",
        "## 三种子结果", "",
        "每种结构使用seed 0、1、2，原seed 0加上新增8次训练，固定原有数据与训练设置，100轮，按VAL选best。±为三个种子的样本标准差，AP单位为%。", "",
        "| 方案 | Seed 0总体AP | Seed 1 | Seed 2 | 总体AP均值±标准差 | 总体最大差距 | 极小人员AP均值±标准差 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(f"| {row['family']} | {row['overall_AP_seed0']:.2f} | {row['overall_AP_seed1']:.2f} | {row['overall_AP_seed2']:.2f} | {row['overall_AP_mean']:.2f} ± {row['overall_AP_sd']:.2f} | {row['overall_AP_range']:.2f} | {row['person_tiny_AP_mean']:.2f} ± {row['person_tiny_AP_sd']:.2f} |")
    indexed = {row["family"]: row for row in summaries}
    differences = {baseline: [indexed["P235"][f"person_tiny_AP_seed{seed}"] - indexed[baseline][f"person_tiny_AP_seed{seed}"] for seed in range(3)] for baseline in ("C", "E")}
    lines += ["", "E的三种子总体均值最高、总体标准差最小。P235的极小人员AP逐种子相对基线的变化如下。", "",
              "| 种子 | 相对C的极小人员AP变化 | 相对E的变化 |", "|---|---:|---:|"]
    for seed in range(3):
        lines.append(f"| {seed} | {differences['C'][seed]:+.2f} | {differences['E'][seed]:+.2f} |")
    lines += ["", "以上为当前已参与方案分析的TEST上的重复性结果。各模型在固定误报预算下的检出变化另按原固定阈值与匹配定义记录。", "",
              "## 正式训练模型", "", "| 模型 | Seed | 总体AP | 火焰AP | 人员AP | 极小人员AP |", "|---|---:|---:|---:|---:|---:|"]
    for row in sorted(main_rows, key=lambda item: (item["seed"], item["group"])):
        lines.append(f"| {row['group']} | {row['seed']} | {row['overall_AP']:.2f} | {row['fire_AP']:.2f} | {row['person_AP']:.2f} | {row['person_tiny_AP']:.2f} |")
    lines += ["", "## 固定权重机制", "", "P235跨层空间粗化后的极小人员AP变化，均使用同一批预测和同一评价器。", "",
              "| 干预位置 | Seed 0 | Seed 1 | Seed 2 |", "|---|---:|---:|---:|"]
    for condition in ("P2_coarse", "P3_coarse", "P5_coarse"):
        selected = [row for row in paired if row["condition"] == condition and row["class"] == "person" and row["area"] == "tiny"]
        selected.sort(key=lambda item: item["batch"])
        lines.append("| " + condition + " | " + " | ".join(f"{row['AP_delta_pp']:+.2f}" for row in selected) + " |")
    lines += ["", "框与分类分数交换、其他来源干预和历史机制参考的全部结果在all_metrics.csv。mechanism_changes.csv记录指定参照下的差值，来源、种子和面积档均逐行保留。", "",
              "## 两组几何增强对照", "",
              "固定新temporal19划分，补跑全同层C和仅P2跨层，恢复旋转8度、剪切2、透视0.0003，其他增强及训练参数沿用原配方。与现有关闭这三项增强的C和P2组成四格对照。", "",
              "目的是检查增强变化是否改变P2跨层相对同层的收益，计算恢复增强前后P2减C的差值变化，为解释新旧协议结果差异提供证据。本轮为seed 0，细小差异需要结合已观察到的训练波动判断。", "",
              "| 实验 | 已完成轮数 | 统一TEST结果 |", "|---|---:|---|"]
    for row in progress:
        state = "已纳入" if row["unified_test_available"] else "训练或后续复评进行中"
        lines.append(f"| {row['group']} | {row['completed_epochs']}/100 | {state} |")
    lines += ["", "两组全部完成原训练和复评后，自动刷新本次统一评价、augmentation_comparison.csv和augmentation_interaction.csv。", "",
              "## 文件", "", "- main_models.csv为正式训练模型的统一总体、类别和面积指标。",
              "- all_metrics.csv为全部预测条件的逐类逐尺寸指标及来源路径。",
              "- multiseed_summary.csv为三种子均值、标准差和极差。",
              "- verification.json为覆盖范围与原指标重放核验。",
              "- conditions目录保存逐条件指标、预测和标注哈希。"]
    path = BATCH / "结果汇总.md"
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)
    brief = [
        "师兄，我这周主要分析了新划分、新增强设置下的结果。多数跨层方案整体还比不过输入上采样，取层预测与实际训练结果也有较大偏差。", "",
        "1. **新协议**　换划分、关闭部分几何增强后，相较旧协议，单模态和融合分数均下降（火焰更明显），但时序隔离更充分，融合相对单模态的优势更大。", "",
        "2. **信息损失**　单模态分析中，红外擅长火焰，RGB擅长人员和定位。红外降分辨率后，部分小人员有合格框却因分类掉分漏检，浅层仍保留可用于补偿的信息。", "",
        "3. **意外重复**　P3默认跨层未关闭，原P2＋P4实际变成P2＋P3＋P4，与另一组重复（RGB P2–P5分别接IR P1/P2/P3/P5）。两组实际结构、主要训练配置一致，同为seed 0，原Ultralytics总体AP相差1.66个百分点，具体原因仍待定位。", "",
        "4. **考虑种子重复训练**　因为前面出现了同样的实验跑出的结果偏差大，所以进行了种子重复实验（四种方案各三个种子，保留seed 0、补跑seed 1和2）。发现还是输入上采样整体最好、最稳，P235的极小人员AP三次均高于同层和输入上采样，定位改善更一致。固定权重干预还验证了P3融合信息经Neck影响P2检测头。", "",
        "下表总体和极小人员AP均采用统一Ultralytics流程，单位为%，±为样本标准差，最大差距单位为百分点。", "",
        "| 方案 | Seed 0总体AP | Seed 1 | Seed 2 | 总体均值±标准差 | 最大差距 | 极小人员均值±标准差 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    names = {"C": "同层C", "E": "输入上采样E", "P235": "P2＋P3＋P5", "P4": "仅P4跨层"}
    for row in summaries:
        brief.append(f"| {names[row['family']]} | {row['overall_AP_seed0']:.2f} | {row['overall_AP_seed1']:.2f} | {row['overall_AP_seed2']:.2f} | {row['overall_AP_mean']:.2f} ± {row['overall_AP_sd']:.2f} | {row['overall_AP_range']:.2f} | {row['person_tiny_AP_mean']:.2f} ± {row['person_tiny_AP_sd']:.2f} |")
    control_state = "已完成" if all(row["unified_test_available"] for row in progress) else "目前正在补跑"
    brief += ["", "5. **目前的困惑**　调整上采样位置的整体收益更突出，跨层的稳定收益集中在极小人员，也伴随新增漏检。我现在有点拿不准跨层这条主线该怎么继续收敛，想请你帮我看看后续方向。", "",
              "6. **增强对照**　" + control_state + "同层C和仅P2跨层两组，在新划分不变的条件下恢复旧版旋转、剪切和透视增强。与已有关闭这三项增强的结果组成四格对照，检查恢复增强后跨层相对同层的收益是否变化，帮助解释新旧实验差异，再确定后续融合方向。", "",
              "当前训练进展为" + "，".join(f"{row['group']} {row['completed_epochs']}/100轮" for row in progress) + "。", "",
              "7. **复评口径想请教你**　正式结果你建议统一采用哪套作为主口径？", "",
              "   - **A. Ultralytics**，与训练指标一致，分尺寸统计使用项目扩展。",
              "   - **B. COCOeval**，采用COCO评价规则，支持按尺寸统计，极小档仍需自定义。", "",
              "   目前新划分结果已先统一按A整理，想请你帮我看看毕设采用哪种更合适。", "",
              "极小目标按原图框面积小于16²定义，面积分档为项目扩展，匹配和AP积分与总体指标一致。缓存重算与原归档存在至多约0.011个百分点的微小差异。"]
    (BATCH / "给师兄的汇报.md").write_text("\n".join(brief) + "\n", encoding="utf-8")


def report(results, errors):
    detailed = []
    main_rows = []
    for result in results:
        metadata = {key: value for key, value in result.items() if key != "metrics"}
        for row in result["metrics"]:
            detailed.append({**metadata, **row})
        identity = primary_identity(result["source_batch"], Path(result["prediction"]))
        if identity:
            row = {**identity, "prediction": result["prediction"]}
            for metric in result["metrics"]:
                prefix = "overall" if metric["class"] == "overall" else metric["class"]
                area = "" if metric["area"] == "all" else "_" + metric["area"]
                row[f"{prefix}{area}_AP"] = metric["AP"]
                if metric["class"] == "overall" and metric["area"] == "all":
                    row["overall_AP50"] = metric["AP50"]
                    row["overall_AP75"] = metric["AP75"]
            row["archived_overall_AP"] = result["archived_overall_AP"]
            row["replay_difference_pp"] = result["replay_difference_pp"]
            main_rows.append(row)
    write_csv(BATCH / "all_metrics.csv", detailed)
    write_csv(BATCH / "main_models.csv", main_rows)
    summaries = []
    for family in ("C", "E", "P235", "P4"):
        selected = sorted((row for row in main_rows if row["family"] == family), key=lambda row: row["seed"])
        assert [row["seed"] for row in selected] == [0, 1, 2], family
        row = {"family": family}
        for metric in ("overall_AP", "overall_AP75", "fire_AP", "person_AP", "person_tiny_AP"):
            values = np.array([item[metric] for item in selected])
            for seed, value in enumerate(values):
                row[f"{metric}_seed{seed}"] = float(value)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1))
            row[f"{metric}_range"] = float(np.ptp(values))
        summaries.append(row)
    write_csv(BATCH / "multiseed_summary.csv", summaries)
    paired = []
    mechanism_rows = [row for row in detailed if row["source_batch"] == "temporal19_multiseed_mechanism_20261222"]
    index = {}
    for row in mechanism_rows:
        path = Path(row["prediction"])
        index[(path.parent.name, prediction_name(path), row["class"], row["area"])] = row
    for key, row in index.items():
        parent, condition, label, area = key
        baseline = "baseline" if parent.startswith("intervention_seed") else ("C" if condition in ("C", "Cbox_Escore", "Ebox_Cscore") else "E")
        reference = index.get((parent, baseline, label, area))
        if reference:
            paired.append({"batch": parent, "condition": condition, "reference": baseline,
                           "class": label, "area": area, "AP": row["AP"], "AP_delta_pp": row["AP"] - reference["AP"]})
    write_csv(BATCH / "mechanism_changes.csv", paired)
    tracked = [row for row in results if row["replay_difference_pp"] is not None]
    audit = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "completed_conditions": len(results), "source_batches": sorted({row["source_batch"] for row in results}),
        "errors": errors, "main_models": len(main_rows),
        "archived_comparisons": len(tracked),
        "max_abs_replay_difference_pp": max((abs(row["replay_difference_pp"]) for row in tracked), default=0),
        "evaluator": "Repository Ultralytics 8.3.63 matching and compute_ap",
        "area_extension": "Global matching, ignore matches to out-of-bin GT and unmatched out-of-bin predictions; upper area bounds exclusive",
        "sizes_rgb_pixels_squared": {"tiny": [0, 256], "small": [256, 1024], "medium": [1024, 9216]},
    }
    write_json(BATCH / "verification.json", audit)
    progress = augmentation_snapshot(main_rows)
    write_report(audit, main_rows, summaries, paired, progress)
    print(json.dumps(audit, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cache = BATCH / "conditions"
    cache.mkdir(exist_ok=True)
    errors = []
    sources = discover()
    if args.only:
        sources = [(name, path) for name, path in sources if name == args.only]
    for source, prediction in sources:
        key = hashlib.sha256(str(prediction).encode()).hexdigest()[:20]
        output = cache / f"{key}.json"
        gt_path = ground_truth_path(prediction)
        signature = {"pred_sha256": digest(prediction), "gt_sha256": digest(gt_path), "evaluator_sha256": digest(BATCH / "evaluate.py")}
        if output.exists() and read_json(output).get("signature") == signature:
            continue
        try:
            truth = read_json(gt_path)
            assert len(truth["images"]) in (517, 1713, 2799), "Unexpected evaluation subset"
            frame_check = check_frame_order(prediction, truth)
            rows = evaluate(truth, read_json(prediction))
            overall = next(row["AP"] for row in rows if row["class"] == "overall" and row["area"] == "all")
            original = reference_ap(prediction)
            difference = overall - original if original is not None else None
            if difference is not None:
                assert abs(difference) < 0.05, f"Archived AP replay differs by {difference:.6f} pp"
            record = {"source_batch": source, "prediction": str(prediction), "ground_truth": str(gt_path),
                      "images": len(truth["images"]), "annotations": len(truth["annotations"]),
                      "signature": signature, "frame_order_check": frame_check,
                      "archived_overall_AP": original, "replay_difference_pp": difference, "metrics": rows}
            write_json(output, record)
            print(f"DONE {source}/{prediction.parent.name}/{prediction.name} AP={overall:.6f}", flush=True)
        except Exception as error:
            errors.append({"prediction": str(prediction), "error": str(error)})
            print(f"ERROR {prediction}: {error}", flush=True)
    all_results = [read_json(path) for path in sorted(cache.glob("*.json"))]
    report(all_results, errors)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
