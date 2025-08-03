#!/usr/bin/env python3
import argparse
from pathlib import Path
import json
import sys
import re

# 기준 루트: 이 스크립트가 있는 디렉토리 (예: FlexFL_agent/flexfl/)
BASE = Path(__file__).resolve().parent

# 모듈 경로 추가
sys.path.insert(0, str(BASE))

# 기존 에이전트들
from FlexFL.src.flexfl_agent.agents.preprocessing_agent import PreprocessingAgent
from FlexFL.src.flexfl_agent.agents.embedding_agent import EmbeddingAgent
from FlexFL.src.flexfl_agent.agents.semanticRetrieval_agent import SemanticRetrievalAgent
from FlexFL.src.flexfl_agent.agents.structureAwareReranker_agent import StructureAwareRerankerAgent

# localization agent import with fallback
try:
    from FlexFL.src.flexfl_agent.agents.localization_agent import LocalizationAgentLLamaSimple
except ImportError:
    try:
        from FlexFL.src.flexfl_agent.agents.localization_agent_llama import LocalizationAgentLLamaSimple
    except ImportError:
        LocalizationAgentLLamaSimple = None
        print("[경고] LocalizationAgentLLamaSimple을 가져오지 못했습니다. localization 단계는 건너뜁니다.")

# evaluation agent import (eval_agent.py or evaluation_agent.py)
try:
    from FlexFL.src.flexfl_agent.agents.eval_agent import evaluate_all
except ImportError:
    try:
        from evaluation_agent import evaluate_all
    except ImportError:
        evaluate_all = None
        print("[경고] evaluation agent를 가져오지 못했습니다. 평가 단계는 생략됩니다.")


def extract_topk_from_conversation(conversation, k):
    """
    assistant 마지막 응답에서 Top_1..Top_k 형태 라인들 추출.
    반환: ["Top_1: method", ...] (최대 k개)
    """
    for msg in reversed(conversation):
        if msg.get("role", "").lower() == "assistant":
            text = msg.get("content", "")
            break
    else:
        return []

    pattern = re.compile(r"^(Top[_\s]*\d+)\s*[:\-]\s*(.+)$", re.IGNORECASE)
    matches = []
    for line in text.splitlines():
        m = pattern.match(line.strip())
        if m:
            label = m.group(1).replace(" ", "_")
            method = m.group(2).strip()
            matches.append((label.upper(), method))
            if len(matches) >= k:
                break
    # 정렬: Top_1, Top_2, ...
    def key(item):
        num_m = re.search(r"\d+", item[0])
        return int(num_m.group()) if num_m else 0
    matches = sorted(matches, key=key)
    formatted = [f"{label}: {method}" for label, method in matches[:k]]
    return formatted


def main():
    print("[orchestrator] 시작")
    parser = argparse.ArgumentParser(
        description="Full pipeline: preprocess → embed → semantic retrieval → structure-aware rerank → localization → evaluation"
    )
    parser.add_argument('--dataset', default='Defects4J', choices=['Defects4J', 'GHRB'])
    parser.add_argument('--bug', default=None, help='예: Chart-1. 지정 안 하면 bug_list.txt 전체를 순회')
    parser.add_argument('--alpha', type=float, default=0.7, help='semantic vs structure 결합 가중치')
    parser.add_argument('--semantic_topk', type=int, default=50, help='의미 기반 후보 개수')
    parser.add_argument('--rerank_topk', type=int, default=20, help='재정렬 후 최종 후보 개수')
    parser.add_argument('--localization_topk', type=int, default=5, help='LLM이 출력할 top-K (Top_1..Top_K)')
    parser.add_argument('--skip_preprocess', action='store_true', help='이미 전처리된 경우 preprocessing 건너뜀')
    parser.add_argument('--skip_embedding', action='store_true', help='이미 임베딩된 경우 embedding 건너뜀 (retrieval_topk.json 존재 시)')
    parser.add_argument('--skip_semantic', action='store_true', help='semantic retrieval 단계 건너뜀')
    parser.add_argument('--skip_rerank', action='store_true', help='structure-aware reranker 단계 건너뜀')
    parser.add_argument('--llm_output_dir', default=None, help='localization 결과 저장 디렉토리 (기본 자동 구성)')
    parser.add_argument('--gt_dir', default="data/input/ground_truth", help='ground truth base directory')
    args = parser.parse_args()
    print(f"[orchestrator] 받은 인자: {args}")

    # 경로 설정
    bug_list_path = BASE / "data" / "bug_list" / args.dataset / "bug_list.txt"
    preprocess_repos = BASE / "prepare" / "buggy_program" / "Collect_Methods" / "repos"
    collect_methods_dir = preprocess_repos.parent
    d4j_home = BASE / "tools" / "defects4j-2.0.0"

    # 에이전트 초기화
    pp_agent = PreprocessingAgent(defects4j_home=d4j_home, repos_root=preprocess_repos, collect_methods_dir=collect_methods_dir)
    emb_agent = EmbeddingAgent(model_name="microsoft/codebert-base")

    # localization agent: topn/output_topk을 CLI 인자 기반으로 설정
    if LocalizationAgentLLamaSimple is not None:
        loc_agent = LocalizationAgentLLamaSimple(topn=args.rerank_topk, output_topk=args.localization_topk)
    else:
        loc_agent = None
        print("[경고] LocalizationAgentLLamaSimple 없어서 localization 단계는 생략됩니다.")

    # 버그 리스트 확보
    if args.bug:
        bugs = [args.bug]
    else:
        if not bug_list_path.exists():
            print(f"[오류] bug_list 파일이 없음: {bug_list_path}")
            return
        with open(bug_list_path) as f:
            bugs = [line.strip() for line in f if line.strip()]

    # localization output 디렉토리 기본 구성
    if args.llm_output_dir:
        llm_base_output = Path(args.llm_output_dir)
    else:
        # BASE는 flexfl_agent/flexfl 이므로, 여기 아래 res 디렉토리를 사용
        llm_base_output = BASE / "res" / f"Llama3_{args.dataset}_LR_top{args.localization_topk}"
    llm_base_output.mkdir(parents=True, exist_ok=True)

    processed_bugs = []

    for bug in bugs:
        print(f"\n[orchestrator] 처리하는 bug: {bug}")
        processed_bugs.append(bug)

        # 1. Preprocessing
        if not args.skip_preprocess:
            try:
                print(f"[orchestrator] 전처리 실행: {bug}")
                pp_agent.run(bug)
            except Exception as e:
                print(f"[오류] preprocessing 실패 ({bug}): {e}")
        else:
            print(f"[orchestrator] 전처리 스킵됨: {bug}")

        # 2. Embedding
        print(f"[orchestrator] 임베딩 에이전트 실행: {bug}")
        try:
            embedding_result = emb_agent.run(
                bug,
                args.dataset,
                alpha=args.alpha,
                topk=args.semantic_topk,
                skip_if_exists=args.skip_embedding,
            )
            semantic_preview = embedding_result.get('semantic_topk', [])[:4]
            print(f"[orchestrator] embedding 결과 요약: semantic_topk[0..3]={semantic_preview}")
        except Exception as e:
            print(f"[오류] embedding 실패 ({bug}): {e}")
            continue

        # 3. Semantic Retrieval (선택)
        semantic_topk = []
        if args.skip_semantic:
            print(f"[orchestrator] semantic retrieval 스킵됨: {bug}")
        else:
            print(f"[orchestrator] semantic retrieval 실행: {bug}")
            try:
                sem_agent = SemanticRetrievalAgent(args.dataset, bug, topk=args.semantic_topk)
                semantic_topk = sem_agent.run()
                print(f"[orchestrator] semantic top-{args.semantic_topk} 개수: {len(semantic_topk)}")
            except Exception as e:
                print(f"[오류] semantic retrieval 실패 ({bug}): {e}")
                semantic_topk = []

        # 4. Structure-aware reranking (선택)
        structure_aware_topk = []
        if args.skip_rerank:
            print(f"[orchestrator] structure-aware reranker 스킵됨: {bug}")
        else:
            print(f"[orchestrator] structure-aware reranker 실행: {bug}")
            try:
                rerank_agent = StructureAwareRerankerAgent(args.dataset, bug, alpha=args.alpha, topk=args.rerank_topk)
                structure_aware_topk = rerank_agent.run()
                print(f"[orchestrator] structure-aware top-{args.rerank_topk}:")
                for entry in structure_aware_topk[:5]:
                    print(f"  {entry}")
            except Exception as e:
                print(f"[오류] reranker 실패 ({bug}): {e}")
                structure_aware_topk = []

        # 5. Localization (LLM)
        if loc_agent is not None:
            print(f"[orchestrator] localization (LLM) 실행: {bug}")
            try:
                if hasattr(loc_agent, "localize_with_retries"):
                    conversation = loc_agent.localize_with_retries(args.dataset, bug)
                elif hasattr(loc_agent, "localize"):
                    try:
                        conversation = loc_agent.localize(
                            args.dataset,
                            bug,
                            topn=args.rerank_topk,
                            output_topk=args.localization_topk,
                        )
                    except TypeError:
                        conversation = loc_agent.localize(args.dataset, bug)
                else:
                    raise RuntimeError("Localization agent에 적절한 호출 가능한 메서드가 없습니다.")

                # conversation 저장
                out_json_path = llm_base_output / f"{bug}.json"
                with open(out_json_path, "w", encoding="utf-8") as f:
                    json.dump(conversation, f, indent=4, ensure_ascii=False)
                print(f"[orchestrator] localization conversation 저장됨: {out_json_path}")

                # Top-K 추출해서 .txt로 저장
                topk_lines = extract_topk_from_conversation(conversation, args.localization_topk)
                out_txt_path = llm_base_output / f"{bug}.txt"
                if topk_lines and len(topk_lines) >= args.localization_topk:
                    with open(out_txt_path, "w", encoding="utf-8") as f:
                        f.write("\n".join(topk_lines))
                    print(f"[orchestrator] localization Top-{args.localization_topk} (정제) 저장됨: {out_txt_path}")
                else:
                    # 실패한 경우 assistant 마지막 응답 전체를 덤프
                    with open(out_txt_path, "w", encoding="utf-8") as f:
                        last_assist = ""
                        for msg in reversed(conversation):
                            if msg.get("role", "").lower() == "assistant":
                                last_assist = msg.get("content", "")
                                break
                        f.write(f"# WARNING: Top-{args.localization_topk} 파싱 실패. 전체 응답:\n{last_assist}")
                    print(f"[경고] Top-{args.localization_topk} 파싱 실패. 전체 응답을 {out_txt_path}에 저장했습니다.")
            except Exception as e:
                print(f"[orchestrator] localization 실패 ({bug}): {e}")
        else:
            print("[orchestrator] localization 에이전트 없음, 건너뜁니다.")

    # 6. Evaluation 단계 (모든 버그 처리 후)
    if evaluate_all is not None:
        try:
            gt_path = BASE / args.gt_dir / args.dataset / "gt.json"
            summary = evaluate_all(processed_bugs, args.dataset, llm_base_output, gt_path, topk=args.localization_topk)
            metrics = summary.get("metrics", {})
            print("\n=== Evaluation Summary ===")
            print(f"Top-1: {metrics.get('Top-1', 0)} / {metrics.get('Total', 0)}")
            print(f"Top-3: {metrics.get('Top-3', 0)}")
            print(f"Top-5: {metrics.get('Top-5', 0)}")
            print(f"MRR: {metrics.get('MRR', 0.0):.4f}")
            print(f"MAP: {metrics.get('MAP', 0.0):.4f}")

            # 저장
            eval_out = llm_base_output / "evaluation_summary.json"
            with open(eval_out, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print(f"[orchestrator] evaluation summary 저장됨: {eval_out}")
        except Exception as e:
            print(f"[오류] evaluation 실패: {e}")
    else:
        print("[경고] 평가 모듈이 없어 evaluation 단계를 건너뜁니다.")

if __name__ == "__main__":
    main()
