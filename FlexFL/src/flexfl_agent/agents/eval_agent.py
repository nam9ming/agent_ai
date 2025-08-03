# evaluation_agent.py
import json
import os
import re
from pathlib import Path

def extract_predicted_methods(txt_path, topk=5):
    methods = []
    pattern = re.compile(r"Top[_\s]*\d+\s*[:\-]\s*(.+)")
    if not os.path.exists(txt_path):
        return []
    with open(txt_path, encoding='utf-8') as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                methods.append(m.group(1).strip())
            if len(methods) >= topk:
                break
    return methods

def evaluate_single_bug(bug, dataset, results_dir, gt_dict, topk=5):
    pred_path = Path(results_dir) / f"{bug}.txt"
    preds = extract_predicted_methods(pred_path, topk=topk)

    gt_methods = gt_dict.get(bug, [])
    top1_flag = 1 if preds and preds[0] in gt_methods else 0
    top3_flag = int(any(pred in gt_methods for pred in preds[:3]))
    top5_flag = int(any(pred in gt_methods for pred in preds[:5]))

    # MRR
    mrr = 0.0
    for idx, pred in enumerate(preds[:5]):
        if pred in gt_methods:
            mrr = 1.0 / (idx + 1)
            break

    # MAP: average precision over each ground-truth method
    avg_prec = 0.0
    if len(gt_methods) > 0:
        for gt in gt_methods:
            num_correct = 0
            for i, pred in enumerate(preds[:5]):
                if pred in gt_methods:
                    num_correct += 1
                if pred == gt:
                    precision_at_i = num_correct / (i + 1)
                    avg_prec += precision_at_i
                    break
        avg_prec /= len(gt_methods)

    return {
        "top1": top1_flag,
        "top3": top3_flag,
        "top5": top5_flag,
        "MRR": mrr,
        "AP": avg_prec,
        "num_predictions": len(preds),
    }

def find_gt_json(gt_base, dataset):
    """
    주어진 gt_base(파일 또는 디렉토리)에서 실제 ground-truth gt.json을 찾아 반환.
    실패하면 FileNotFoundError를 던짐.
    """
    base = Path(gt_base)
    tried = []

    # 1. 직접 gt.json 파일을 넘겼을 경우
    if base.is_file():
        tried.append(str(base.resolve()))
        if base.name == "gt.json":
            return base.resolve()

    # 후보 탐색 루트들 설정
    search_roots = []
    if base.exists():
        search_roots.append(base.resolve())
    if base.parent.exists():
        search_roots.append(base.parent.resolve())
    # 현재 작업 디렉터리도 포함
    search_roots.append(Path.cwd().resolve())
    # nested flexfl 디렉토리가 있으면 포함
    flexfl_sub = Path.cwd() / "flexfl"
    if flexfl_sub.exists():
        search_roots.append(flexfl_sub.resolve())

    seen = set()
    for root in search_roots:
        if root in seen:
            continue
        seen.add(root)
        # 표준 위치: root/data/input/ground_truth/{dataset}/gt.json
        candidate = root / "data" / "input" / "ground_truth" / dataset / "gt.json"
        tried.append(str(candidate))
        if candidate.exists():
            return candidate.resolve()
        # 가능성: root/{dataset}/gt.json
        candidate2 = root / dataset / "gt.json"
        tried.append(str(candidate2))
        if candidate2.exists():
            return candidate2.resolve()
        # 재귀적으로 모든 gt.json 파일을 뒤져서 부모 디렉토리 이름이 dataset인 것 선택
        for p in root.rglob("gt.json"):
            tried.append(str(p))
            if p.parent.name == dataset:
                return p.resolve()

    raise FileNotFoundError(f"gt.json not found for dataset '{dataset}'. Tried paths:\n" + "\n".join(tried))

def evaluate_all(bugs, dataset, results_dir, gt_path, topk=5):
    # gt.json 위치를 유연하게 찾음
    try:
        resolved_gt_path = find_gt_json(gt_path, dataset)
    except FileNotFoundError as e:
        raise

    with open(resolved_gt_path, encoding='utf-8') as f:
        gt = json.load(f)

    metrics = {
        "Top-1": 0,
        "Top-3": 0,
        "Top-5": 0,
        "MRR": 0.0,
        "MAP": 0.0,
        "Total": 0
    }
    top1_list, top3_list, top5_list = [], [], []

    for bug in bugs:
        res = evaluate_single_bug(bug, dataset, results_dir, gt, topk=topk)
        metrics["Top-1"] += res["top1"]
        metrics["Top-3"] += res["top3"]
        metrics["Top-5"] += res["top5"]
        metrics["MRR"] += res["MRR"]
        metrics["MAP"] += res["AP"]
        metrics["Total"] += 1
        if res["top1"]:
            top1_list.append(bug)
        if res["top3"]:
            top3_list.append(bug)
        if res["top5"]:
            top5_list.append(bug)

    # 평균 계산
    if metrics["Total"] > 0:
        metrics["MRR"] /= metrics["Total"]
        metrics["MAP"] /= metrics["Total"]

    summary = {
        "metrics": metrics,
        "top1_bugs": top1_list,
        "top3_bugs": top3_list,
        "top5_bugs": top5_list,
        "resolved_gt_path": str(resolved_gt_path),
    }
    return summary
