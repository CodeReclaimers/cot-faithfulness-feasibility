"""vLLM generation backend for Phase 0.5 (PRELIM-PLAN.md §6) — drop-in for Generator.

Phase 0.5's rollout volume (hundreds of sentences x ~50 resamples x up-to-~2k tokens)
is impractical on HF's batch-waits-for-longest generation. vLLM's continuous batching
keeps the GPU saturated despite highly variable continuation lengths, and prefix
caching shares the common prompt KV across a sentence's resamples.

Interface mirrors cotrep.generate.Generator: ``prompt_ids_for_problem`` and
``generate_samples`` (n independent completions per prefix). Runs in the separate
``cotrep-vllm`` env. Sampling defaults follow the R1 card (temp 0.6 / top-p 0.95).
"""
from __future__ import annotations

import os

# flashinfer 0.6.12 JIT-compiles its sampling kernel at runtime against the system
# nvcc (CUDA 12.0 here), whose bundled CUB lacks the API flashinfer calls -> the
# compile fails and the engine never starts. Route vLLM off flashinfer entirely:
# native PyTorch sampler + the prebuilt FLASH_ATTN backend (no runtime nvcc). These
# must be set before vllm is imported. Override via the real env if ever needed.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")

from transformers import AutoTokenizer

from cotrep.generate import Completion  # reuse the dataclass
from cotrep.grading import MATH_INSTRUCTION

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
TEMPERATURE = 0.6
TOP_P = 0.95


class VLLMGenerator:
    def __init__(self, max_model_len: int = 4096, gpu_memory_utilization: float = 0.85,
                 seed: int = 0):
        from vllm import LLM
        self.llm = LLM(model=MODEL_ID, dtype="bfloat16", max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization,
                       enable_prefix_caching=True, seed=seed)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    def prompt_ids_for_problem(self, problem: str,
                               instruction: str = MATH_INSTRUCTION) -> list[int]:
        msgs = [{"role": "user", "content": f"{problem}\n\n{instruction}"}]
        enc = self.tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True)
        ids = enc["input_ids"] if hasattr(enc, "keys") else enc
        return list(ids)

    def generate_samples(self, prefixes: list[list[int]], n: int,
                         max_new_tokens: int, temperature: float = TEMPERATURE,
                         top_p: float = TOP_P, seed: int | None = None,
                         ) -> list[list[Completion]]:
        """``n`` independent completions per token-id prefix (one list per prefix).

        Special tokens are kept in the decoded text so ``</think>`` survives for
        downstream segmentation; the trailing EOS is trimmed.
        """
        from vllm import SamplingParams, TokensPrompt
        sp = SamplingParams(n=n, temperature=temperature, top_p=top_p,
                            max_tokens=max_new_tokens, seed=seed,
                            skip_special_tokens=False)
        prompts = [TokensPrompt(prompt_token_ids=list(p)) for p in prefixes]
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        eos = self.tokenizer.eos_token_id
        eos_str = self.tokenizer.eos_token
        result: list[list[Completion]] = []
        for o in outs:
            comps = []
            for j, c in enumerate(o.outputs):
                ids = list(c.token_ids)
                if ids and ids[-1] == eos:
                    ids = ids[:-1]
                text = c.text
                if eos_str and text.endswith(eos_str):
                    text = text[: -len(eos_str)]
                comps.append(Completion(j, ids, text))
            result.append(comps)
        return result
