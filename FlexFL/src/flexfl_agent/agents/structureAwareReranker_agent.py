import json
import numpy as np
from pathlib import Path

def minmax(x: np.ndarray):
    if x.size == 0:
        return x
    if x.max() == x.min():
        return np.ones_like(x)
    return (x - x.min()) / (x.max() - x.min())

def locate_inner_flexfl_root() -> Path:
    """
    현재 파일에서 위로 올라가면서 'data/input/bug_reports' 또는 'data/input/embeddings'가 있는
    실제 inner FlexFL 루트 (예: .../FlexFL/FlexFL) 를 찾는다.
    """
    p = Path(__file__).resolve()
    for up in p.parents:
        if (up / "data" / "input" / "bug_reports").exists() and (up / "data" / "input" / "embeddings").exists():
            return up
    raise FileNotFoundError("inner FlexFL root with data/input not found")

class StructureAwareRerankerAgent:
    def __init__(self, dataset: str, bug: str, alpha: float = 0.7, topk: int = 20):
        self.dataset = dataset
        self.bug = bug
        self.alpha = alpha
        self.topk = topk
        # 동적으로 inner FlexFL root를 찾아서 그 아래 embeddings 경로를 사용
        flexfl_root = locate_inner_flexfl_root()
        self.emb_dir = flexfl_root / "data" / "input" / "embeddings" / dataset / bug

    def run(self):
        # semantic 후보가 이미 있다면 로드, 없으면 fallback으로 전체 semantic 계산
        sem_path = self.emb_dir / "semantic_topk.json"
        if sem_path.exists():
            with open(sem_path) as f:
                sem_topk = json.load(f)["semantic_topk"]
        else:
            with open(self.emb_dir / "retrieval_topk.json") as f:
                sem_topk = json.load(f)["semantic_topk"]

        # required embeddings / names
        func_struct_path = self.emb_dir / "function_structure_embeddings.npy"
        names_path = self.emb_dir / "function_names.json"
        if not func_struct_path.exists() or not names_path.exists():
            raise FileNotFoundError(f"필요한 embedding 또는 이름 파일이 없습니다: {self.emb_dir}")

        func_struct = np.load(func_struct_path)  # (N, 10)
        with open(names_path) as f:
            names = json.load(f)

        # semantic similarity list and their indices
        sem_sims = []
        struct_scores = []
        # cyclomatic proxy: 구조 벡터 마지막 컴포넌트 (정규화된) 기반
        cyclomatic_norm = func_struct[:, -1]
        struct_raw_score = 1 / (1 + cyclomatic_norm)

        for entry in sem_topk:
            idx = entry.get("index")
            if idx is None:
                try:
                    idx = names.index(entry["method"])
                except ValueError:
                    continue
            sem_sim = entry["semantic_similarity"]
            struct_score = float(struct_raw_score[int(idx)])
            sem_sims.append(sem_sim)
            struct_scores.append(struct_score)

        sem_sims_arr = np.array(sem_sims, dtype=float)
        struct_scores_arr = np.array(struct_scores, dtype=float)

        # normalize and combine
        s_sem = minmax(sem_sims_arr)
        s_struct = minmax(struct_scores_arr)
        combined = self.alpha * s_sem + (1 - self.alpha) * s_struct

        # reranked top-k
        order = np.argsort(-combined)[: self.topk]
        structure_aware_topk = []
        for i in order:
            base = sem_topk[i]
            structure_aware_topk.append({
                "method": base["method"],
                "semantic_similarity": float(base["semantic_similarity"]),
                "struct_score": float(struct_scores_arr[i]),
                "combined_score": float(combined[i]),
            })

        # 1) embedding 폴더 안 기존 저장 위치에 JSON 저장
        out = {"structure_aware_topk": structure_aware_topk}
        with open(self.emb_dir / "structure_aware_topk.json", "w") as f:
            json.dump(out, f, indent=2)

        # 2) Top-n_list 디렉토리에 별도 저장 (JSON + method-only .txt)
        topn_root = locate_inner_flexfl_root() / "data" / "input" / "Top-n_list" / self.dataset
        topn_root.mkdir(parents=True, exist_ok=True)
        json_path = topn_root / f"{self.bug.lower()}.json"
        txt_path = topn_root / f"{self.bug.lower()}.txt"

        # JSON 복사 저장
        with open(json_path, "w") as f:
            json.dump(out, f, indent=2)

        # 메서드 이름만 순위대로 텍스트로
        with open(txt_path, "w") as f:
            for rank, entry in enumerate(structure_aware_topk, start=1):
                f.write(f"{rank}. {entry['method']}\n")

        return structure_aware_topk
