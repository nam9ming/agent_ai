import json
import numpy as np
from pathlib import Path

class SemanticRetrievalAgent:
    def __init__(self, dataset: str, bug: str, topk: int = 20):
        self.dataset = dataset
        self.bug = bug
        self.topk = topk  # 여기를 빠뜨리면 AttributeError 발생
        self.emb_dir = Path("FlexFL") / "FlexFL" / "data" / "input" / "embeddings" / dataset / bug

    def run(self):
        # 로드
        query_emb_path = self.emb_dir / "query_embedding.npy"
        func_sem_path = self.emb_dir / "function_semantic_embeddings.npy"
        names_path = self.emb_dir / "function_names.json"

        if not (query_emb_path.exists() and func_sem_path.exists() and names_path.exists()):
            raise FileNotFoundError(f"필요한 임베딩/메서드 이름 파일이 없습니다: {self.emb_dir}")

        query_emb = np.load(query_emb_path)  # (D,)
        func_sem = np.load(func_sem_path)    # (N,D)
        with open(names_path) as f:
            names = json.load(f)

        # similarity (dot product, embeddings are normalized)
        sem_sims = func_sem @ query_emb  # (N,)
        order = np.argsort(-sem_sims)
        topk_idx = order[: self.topk]
        semantic_topk = [
            {"method": names[i], "semantic_similarity": float(sem_sims[i]), "index": int(i)}
            for i in topk_idx
        ]

        out = {"semantic_topk": semantic_topk}
        with open(self.emb_dir / "semantic_topk.json", "w") as f:
            json.dump(out, f, indent=2)
        return semantic_topk
