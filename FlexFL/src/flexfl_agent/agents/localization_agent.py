# localization_agent_llama.py
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel


def default_fallback(conversation: List[Dict[str, str]], topk: int = 5) -> str:
    # structure-aware reranker 후보에서 앞에서부터 topk개를 그대로 Top_i : method 형식으로 리턴
    methods = []
    for msg in reversed(conversation):
        if msg["role"] != "user":
            continue
        content = msg["content"]
        if "SECTION 3" in content:
            for line in content.splitlines():
                line = line.strip()
                m = re.match(r"^\d+\.\s*(.+)$", line)
                if m:
                    methods.append(m.group(1).strip())
            break
    if not methods:
        methods = [f"unknown.method{i}()" for i in range(1, topk + 1)]
    # 중복 제거 while preserving order
    seen = set()
    unique = []
    for m in methods:
        if m not in seen:
            seen.add(m)
            unique.append(m)
        if len(unique) == topk:
            break
    while len(unique) < topk:
        unique.append(f"unknown.method{len(unique)+1}()")
    lines = [f"Top_{i} : {m}" for i, m in enumerate(unique, start=1)]
    return "\n".join(lines)


class LocalizationAgentLLamaSimple:
    def __init__(
        self,
        lora_type: str = "LoRa",  # "LoRa", "QLoRa8", "QLoRa4"
        model_dir: Optional[Path] = None,
        topn: int = 10,
        output_topk: int = 5,
        max_new_tokens: int = 128,
        temperature: float = 0.3,
        top_p: float = 0.9,
        max_attempts: int = 3,
        device: Optional[torch.device] = None,
    ):
        """
        lora_type: 어느 PEFT adapter를 쓸지.
        model_dir: Meta-Llama-3-8B 루트 디렉토리 (transformers 호환 포맷)
        topn: reranker 후보 개수 (프롬프트에 보여줄)
        output_topk: 최종 Top_1..Top_K
        temperature / top_p: 샘플링 조절 (temperature=0이면 결정론적)
        max_attempts: 재시도 횟수
        """
        if model_dir is None:
            # orchestrator 기준으로 상대경로: ../../FlexFL/Meta-Llama-3-8B
            model_dir = Path.cwd().parents[1] / "FlexFL" / "Meta-Llama-3-8B"
        self.model_dir = Path(model_dir)
        self.lora_type = lora_type
        self.topn = topn
        self.output_topk = output_topk
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.max_attempts = max_attempts
        self.device = device if device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )

        self._load_model_and_tokenizer()

    def _load_model_and_tokenizer(self):
        quant_config = None
        torch_dtype = torch.float16
        if self.lora_type == "QLoRa8":
            quant_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0,
                llm_int8_enable_fp32_cpu_offload=True,
            )
        elif self.lora_type == "QLoRa4":
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            torch_dtype = torch.bfloat16

        # tokenizer 로드
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=False, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # base model 로드
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            device_map="auto",
            quantization_config=quant_config,
            torch_dtype=torch_dtype if quant_config is None else None,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        # PEFT adapter 적용
        adapter_dir = self.model_dir / (
            "lora_weights" if self.lora_type == "LoRa" else ("lora8_weights" if self.lora_type == "QLoRa8" else "lora4_weights")
        )
        self.model = PeftModel.from_pretrained(self.model, adapter_dir, is_trainable=False)
        self.model.eval()
        self.model.to(self.device)

    def locate_inner_flexfl_root(self) -> Path:
        p = Path(__file__).resolve()
        for up in p.parents:
            if (up / "data" / "input" / "bug_reports").exists() and (up / "data" / "input" / "embeddings").exists():
                return up
        return Path.cwd()

    def build_bug_report_block(self, dataset: str, bug: str) -> str:
        root = self.locate_inner_flexfl_root()
        br_path = root / "data" / "input" / "bug_reports" / dataset / f"{bug}.json"
        if not br_path.exists():
            return "SECTION 1: BUG REPORT\nNo bug report available.\n\n"
        with open(br_path) as f:
            br = json.load(f)
        if dataset == "Defects4J":
            title = br.get("title", "")
            desc = br.get("description", "")
        else:
            title = br.get("title", "")
            desc = br.get("description_text", "")
        block = (
            "SECTION 1: BUG REPORT\n"
            f"Title: {title}\n"
            f"Description: {desc.strip()}\n\n"
        )
        return block

    def build_trigger_block(self, dataset: str, bug: str) -> str:
        root = self.locate_inner_flexfl_root()
        tt_path = root / "data" / "input" / "trigger_tests" / dataset / f"{bug}.txt"
        if not tt_path.exists():
            return "SECTION 2: TRIGGER TEST\nNo trigger test available.\n\n"
        with open(tt_path) as f:
            tt = f.read()
        block = (
            "SECTION 2: TRIGGER TEST\n"
            f"{tt.strip()}\n\n"
        )
        return block

    def load_structure_methods(self, dataset: str, bug: str) -> List[str]:
        root = self.locate_inner_flexfl_root()
        path = root / "data" / "input" / "embeddings" / dataset / bug / "structure_aware_topk.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found")
        with open(path) as f:
            obj = json.load(f)
        entries = obj.get("structure_aware_topk", [])[: self.topn]
        return [e["method"] for e in entries]

    def format_suggested_methods(self, methods: List[str]) -> str:
        lines = [f"{i}. {m}" for i, m in enumerate(methods, start=1)]
        return "SECTION 3: SUGGESTED METHODS (from structure-aware reranker)\n" + "\n".join(lines) + "\n\n"

    def build_prompt(self, dataset: str, bug: str) -> List[Dict[str, str]]:
        conversation: List[Dict[str, str]] = []
        system_prompt = (
            "You are a debugging assistant for Java software. Given a bug report, a failing test, "
            f"and a list of suspicious methods, you will rank and output the top-{self.output_topk} most likely culprit methods.\n"
            "Requirements:\n"
            f"1. Output exactly {self.output_topk} lines labeled Top_1 ... Top_{self.output_topk}.\n"
            "2. Each line must contain a fully qualified method signature with argument types, e.g., "
            "'org.jfree.chart.plot.CategoryPlot.setRenderer(int,CategoryItemRenderer,boolean)'.\n"
            "3. Methods must be unique; do not repeat. If you cannot identify enough distinct methods, fill remaining slots with "
            "'unknown.methodX()' where X increments starting at 1.\n"
            "4. Answer in English only. No explanation or extra text before or after the Top lines.\n"
            "5. Follow the exact format. Example correct output (for illustration only):\n"
            "Top_1 : org.jfree.chart.renderer.category.BarRenderer.paintBar(Graphics2D,BarRenderer,int)\n"
            "Top_2 : org.jfree.chart.plot.CategoryPlot.setRenderer(int,CategoryItemRenderer,boolean)\n"
            "Top_3 : org.jfree.chart.plot.PiePlot.draw(Graphics2D,Rectangle2D,Point2D,PlotState,PlotRenderingInfo)\n"
            "Top_4 : org.jfree.chart.title.Title.clone()\n"
            "Top_5 : unknown.method1()\n"
        )
        conversation.append({"role": "system", "content": system_prompt})

        user_content = ""
        user_content += self.build_bug_report_block(dataset, bug)
        user_content += self.build_trigger_block(dataset, bug)
        try:
            candidates = self.load_structure_methods(dataset, bug)
        except FileNotFoundError:
            candidates = []
        user_content += self.format_suggested_methods(candidates)
        user_content += (
            "Based on the above information, provide complete names of the top-"
            f"{self.output_topk} most likely culprit methods for the bug. "
            "Output in the exact format below (one per line):\n"
        )
        for i in range(1, self.output_topk + 1):
            user_content += f"Top_{i} : fully.qualified.Class.method(arguments)\n"
        conversation.append({"role": "user", "content": user_content})
        return conversation

    def _generate_once(self, prompt_conversation: List[Dict[str, str]]) -> str:
        # internal single-shot generation with sampling or deterministic depending on temperature
        prompt = ""
        for message in prompt_conversation:
            role = message["role"]
            content = message["content"]
            prompt += f"<|{role}|>\n{content}</s>\n"
        prompt += "<|assistant|>\n"

        inputs = self.tokenizer([prompt], return_tensors="pt", padding=True, truncation=True).to(self.device)

        gen_kwargs = {
            "input_ids": inputs.input_ids,
            "max_new_tokens": self.max_new_tokens,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
            "no_repeat_ngram_size": 2,
        }
        if self.temperature > 0:
            gen_kwargs.update({
                "do_sample": True,
                "temperature": self.temperature,
                "top_p": self.top_p,
            })
        else:
            gen_kwargs.update({
                "do_sample": False,
            })

        output_ids = self.model.generate(**gen_kwargs)
        gen = output_ids[0][inputs.input_ids.shape[1]:]
        reply = self.tokenizer.decode(gen, skip_special_tokens=True).strip()
        return reply

    def parse_topk_from_reply(self, reply: str) -> List[str]:
        methods = []
        pattern = re.compile(r"Top_[1-9][0-9]*\s*:\s*(.+)")
        for line in reply.splitlines():
            m = pattern.match(line.strip())
            if m:
                methods.append(m.group(1).strip())
        # dedupe while preserving order
        seen = set()
        unique = []
        for m in methods:
            if m not in seen:
                seen.add(m)
                unique.append(m)
            if len(unique) == self.output_topk:
                break
        return unique[: self.output_topk]

    def localize_with_retries(self, dataset: str, bug: str) -> List[Dict[str, str]]:
        """
        Attempts multiple times to get a valid Top-K answer, with feedback if needed.
        Returns the full conversation log (including system/user/assistant entries and any feedback loops).
        """
        conversation = self.build_prompt(dataset, bug)
        last_valid_methods: List[str] = []
        for attempt in range(1, self.max_attempts + 1):
            assistant_reply = self._generate_once(conversation)
            conversation.append({"role": "assistant", "content": assistant_reply})
            topk_methods = self.parse_topk_from_reply(assistant_reply)

            # validation: correct count and unique
            if len(topk_methods) == self.output_topk and len(set(topk_methods)) == self.output_topk:
                return conversation  # success

            # prepare feedback
            feedback_parts = []
            if len(topk_methods) < self.output_topk:
                feedback_parts.append(f"Only parsed {len(topk_methods)} methods.")
            if len(set(topk_methods)) < len(topk_methods):
                feedback_parts.append("There were duplicate methods.")
            if not topk_methods:
                feedback_parts.append("No valid Top_N lines parsed.")
            feedback = "Your previous answer had issues: " + " ".join(feedback_parts) + (
                f" Please provide exactly {self.output_topk} unique fully qualified method signatures in the format:\n"
                + "\n".join([f"Top_{i} : PathName.ClassName.MethodName(ArgType1, ArgType2)" for i in range(1, self.output_topk + 1)])
                + " No extra text."
            )
            conversation.append({"role": "user", "content": feedback})
            last_valid_methods = topk_methods  # keep for fallback

        # all attempts failed: fallback
        fallback_reply = default_fallback(conversation, self.output_topk)
        conversation.append({"role": "assistant", "content": fallback_reply})
        return conversation

    def run_and_persist(
        self,
        dataset: str,
        bug: str,
        convo_out_path: Path,
        suspicious_methods_txt_path: Path,
    ) -> List[str]:
        conversation = self.localize_with_retries(dataset, bug)
        convo_out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(convo_out_path, "w", encoding="utf-8") as f:
            json.dump(conversation, f, indent=2)

        assistant_reply = conversation[-1]["content"]
        topk_methods = self.parse_topk_from_reply(assistant_reply)

        # fallback: 부족하면 구조 reranker 후보 기반으로 채움
        if len(topk_methods) < self.output_topk:
            fallback_reply = default_fallback(conversation, self.output_topk)
            topk_methods = self.parse_topk_from_reply(fallback_reply)
            if len(topk_methods) < self.output_topk:
                # 명시적 채움
                fallback_lines = []
                for line in fallback_reply.splitlines():
                    if ":" in line:
                        _, method = line.split(":", 1)
                        fallback_lines.append(method.strip())
                topk_methods = (topk_methods + fallback_lines)[: self.output_topk]

        # ensure uniqueness and pad
        seen = set()
        fixed = []
        for m in topk_methods:
            if m not in seen:
                seen.add(m)
                fixed.append(m)
        while len(fixed) < self.output_topk:
            candidate = f"unknown.method{len(fixed)+1}()"
            if candidate not in seen:
                fixed.append(candidate)
                seen.add(candidate)
        topk_methods = fixed[: self.output_topk]

        suspicious_methods_txt_path.parent.mkdir(parents=True, exist_ok=True)
        with open(suspicious_methods_txt_path, "w", encoding="utf-8") as f:
            for m in topk_methods:
                f.write(m + "\n")

        return topk_methods
