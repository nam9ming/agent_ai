import os
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
import javalang  # 구조 피처 추출용

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask

def load_text_embedding(texts, tokenizer, model, device, batch_size=16):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        with torch.no_grad():
            output = model(input_ids=input_ids, attention_mask=attention_mask)
            embeddings = mean_pooling(output, attention_mask)
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        all_embeddings.append(embeddings.cpu().numpy())
    if all_embeddings:
        return np.vstack(all_embeddings)
    # 빈 입력 대비
    return np.zeros((0, model.config.hidden_size))

def extract_structure_features(method_code: str):
    wrapped = f"public class Dummy {{ {method_code} }}"
    features = {
        "if": 0, "for": 0, "while": 0, "switch": 0, "try": 0, "return": 0,
        "method_invocation": 0, "max_depth": 0, "total_nodes": 0, "branch_points": 0,
    }
    max_depth = 0
    total_nodes = 0
    branch_points = 0
    try:
        tree = javalang.parse.parse(wrapped)
    except Exception:
        return np.zeros(10, dtype=float)

    def walk(node, depth=0):
        nonlocal max_depth, total_nodes, branch_points
        if node is None:
            return
        total_nodes += 1
        max_depth = max(max_depth, depth)
        if isinstance(node, javalang.tree.IfStatement):
            features["if"] += 1; branch_points += 1
        elif isinstance(node, javalang.tree.ForStatement):
            features["for"] += 1; branch_points += 1
        elif isinstance(node, javalang.tree.WhileStatement):
            features["while"] += 1; branch_points += 1
        elif isinstance(node, javalang.tree.SwitchStatement):
            features["switch"] += 1
            if hasattr(node, "cases") and node.cases:
                branch_points += len(node.cases)
        elif isinstance(node, javalang.tree.TryStatement):
            features["try"] += 1
            if node.catches:
                branch_points += len(node.catches)
        elif isinstance(node, javalang.tree.ReturnStatement):
            features["return"] += 1
        elif isinstance(node, javalang.tree.MethodInvocation):
            features["method_invocation"] += 1
        for child in getattr(node, "children", []) or []:
            if isinstance(child, list):
                for c in child:
                    if isinstance(c, javalang.tree.Node):
                        walk(c, depth + 1)
            elif isinstance(child, javalang.tree.Node):
                walk(child, depth + 1)

    walk(tree)
    features["max_depth"] = max_depth
    features["total_nodes"] = total_nodes
    features["branch_points"] = branch_points
    cyclomatic = 1 + branch_points
    vec = [
        features["if"], features["for"], features["while"], features["switch"],
        features["try"], features["return"], features["method_invocation"],
        features["max_depth"], features["total_nodes"], cyclomatic
    ]
    arr = np.array(vec, dtype=float)
    if np.linalg.norm(arr) > 0:
        arr = arr / np.linalg.norm(arr)
    return arr

def combine_scores(sem_sims, struct_scores, alpha=0.7):
    def minmax(x):
        if x.size == 0:
            return x
        if x.max() == x.min():
            return np.ones_like(x)
        return (x - x.min()) / (x.max() - x.min())
    s_sem = minmax(sem_sims)
    s_struct = minmax(struct_scores)
    return alpha * s_sem + (1 - alpha) * s_struct

def _locate_bug_report_and_trigger(bug: str, dataset: str):
    """
    가능한 위치를 위로 올라가며 찾아본다:
      - .../FlexFL/data/input/bug_reports/...
      - .../data/input/bug_reports/...
    """
    p = Path(__file__).resolve()
    for up in p.parents:
        br1 = up / "FlexFL" / "data" / "input" / "bug_reports" / dataset / f"{bug}.json"
        tt1 = up / "FlexFL" / "data" / "input" / "trigger_tests" / dataset / f"{bug}.txt"
        if br1.exists():
            return br1, tt1 if tt1.exists() else Path("")
        br2 = up / "data" / "input" / "bug_reports" / dataset / f"{bug}.json"
        tt2 = up / "data" / "input" / "trigger_tests" / dataset / f"{bug}.txt"
        if br2.exists():
            return br2, tt2 if tt2.exists() else Path("")
    # fallback (상대 경로)
    return Path(f"data/input/bug_reports/{dataset}/{bug}.json"), Path(f"data/input/trigger_tests/{dataset}/{bug}.txt")

def _locate_inner_data_root():
    """
    embedding 결과 저장 / 읽기용: bug_report/trigger_tests와 같은 데이터 루트 찾기
    """
    p = Path(__file__).resolve()
    for up in p.parents:
        if (up / "FlexFL" / "data" / "input" / "bug_reports").exists():
            return up / "FlexFL"
        if (up / "data" / "input" / "bug_reports").exists():
            return up
    # fallback to cwd-equivalent
    return Path(".")

def _locate_method_corpus_dir(bug: str):
    """
    method-level corpus 경로를 여러 후보에서 찾는다:
      - .../prepare/buggy_program/methods_buggy_Defects4j/
      - .../FlexFL/prepare/buggy_program/methods_buggy_Defects4j/
    """
    p = Path(__file__).resolve()
    for up in p.parents:
        cand1 = up / "prepare" / "buggy_program" / "methods_buggy_Defects4j"
        cand2 = up / "FlexFL" / "prepare" / "buggy_program" / "methods_buggy_Defects4j"
        if (cand1 / f"{bug}.corpusRawMethodLevelGranularity").exists() and (cand1 / f"{bug}.corpusMappingWithPackageSeparatorMethodLevelGranularity").exists():
            return cand1
        if (cand2 / f"{bug}.corpusRawMethodLevelGranularity").exists() and (cand2 / f"{bug}.corpusMappingWithPackageSeparatorMethodLevelGranularity").exists():
            return cand2
    raise FileNotFoundError(f"전처리된 method-level corpus를 찾을 수 없음 for bug {bug} in expected locations")

class EmbeddingAgent:
    def __init__(self, model_name="microsoft/codebert-base"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def build_query_text(self, bug: str, dataset: str):
        desc = ""
        br_path, tt_path = _locate_bug_report_and_trigger(bug, dataset)
        types = []
        if br_path.exists():
            types.append("버그 리포트")
            with open(br_path) as f:
                br = json.load(f)
                if dataset == "Defects4J":
                    desc += f"제목: {br.get('title','')}\n설명: {br.get('description','')}\n"
                else:
                    desc += f"제목: {br.get('title','')}\n설명: {br.get('description_text','')}\n"
        if tt_path.exists():
            types.append("트리거 테스트")
            with open(tt_path) as f:
                tt = f.read()
                desc += f"트리거 테스트:\n{tt}\n"
        if not types:
            return ""
        return f"{', '.join(types)} 정보:\n{desc}"

    def load_method_corpus(self, bug: str, dataset: str):
        corpus_dir = _locate_method_corpus_dir(bug)
        mapping = corpus_dir / f"{bug}.corpusMappingWithPackageSeparatorMethodLevelGranularity"
        raw = corpus_dir / f"{bug}.corpusRawMethodLevelGranularity"
        if not mapping.exists() or not raw.exists():
            raise FileNotFoundError(f"전처리된 method-level corpus가 없습니다: {mapping}, {raw}")
        with open(mapping) as f:
            method_names = [e.strip() for e in f.readlines()]
        with open(raw) as f:
            method_codes = [e.strip() for e in f.readlines()]
        return method_names, method_codes

    def run(self, bug: str, dataset: str, alpha=0.7, topk=20, skip_if_exists=False):
        inner_root = _locate_inner_data_root()
        emb_dir = inner_root / "FlexFL" / "data" / "input" / "embeddings" / dataset / bug
        emb_dir.mkdir(parents=True, exist_ok=True)

        if skip_if_exists and (emb_dir / "retrieval_topk.json").exists():
            with open(emb_dir / "retrieval_topk.json") as f:
                return json.load(f)

        query_text = self.build_query_text(bug, dataset)
        method_names, method_codes = self.load_method_corpus(bug, dataset)

        if not query_text:
            print(f"[WARN] query_text empty for {dataset}/{bug}; semantic similarity will be zero.")

        query_emb = (
            load_text_embedding([query_text], self.tokenizer, self.model, self.device)[0]
            if query_text else np.zeros((self.model.config.hidden_size,), dtype=float)
        )
        func_sem_embs = load_text_embedding(method_codes, self.tokenizer, self.model, self.device)
        struct_vecs = np.stack([extract_structure_features(code) for code in method_codes], axis=0)

        cyclomatic = struct_vecs[:, -1]
        struct_scores = 1 / (1 + cyclomatic)

        sem_sims = func_sem_embs @ query_emb
        final_scores = combine_scores(sem_sims, struct_scores, alpha=alpha)

        np.save(emb_dir / "query_embedding.npy", query_emb)
        np.save(emb_dir / "function_semantic_embeddings.npy", func_sem_embs)
        np.save(emb_dir / "function_structure_embeddings.npy", struct_vecs)
        with open(emb_dir / "function_names.json", "w") as f:
            json.dump(method_names, f, indent=2)

        result = {
            "semantic_topk": [
                {"method": method_names[i], "semantic_similarity": float(sem_sims[i])}
                for i in np.argsort(-sem_sims)[:topk]
            ],
            "structure_aware_topk": [
                {
                    "method": method_names[i],
                    "semantic_similarity": float(sem_sims[i]),
                    "struct_score": float(struct_scores[i]),
                    "combined_score": float(final_scores[i]),
                }
                for i in np.argsort(-final_scores)[:topk]
            ],
        }
        with open(emb_dir / "retrieval_topk.json", "w") as f:
            json.dump(result, f, indent=2)
        return result
