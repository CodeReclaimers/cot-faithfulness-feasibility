"""Batched HuggingFace generation for the 1.5B (black-box; no nnsight needed in 0.5).

Phase 0.5 is pure sampling + grading, so we load the checkpoint with plain
``transformers`` (faster, trivially batched) rather than through nnsight. Sampling
follows the DeepSeek-R1 card: temperature 0.6, top-p 0.95 (PRELIM-PLAN.md §2).

The ``Generator`` supports two prefix modes, both needed by Phase 0.5:
  * ``prompt_ids_for_problem`` -> chat-templated prompt that starts the model in its
    ``<think>`` block (for solve-band calibration and trace generation);
  * ``generate_from_ids`` -> continue from an arbitrary token-id prefix (for the
    counterfactual-importance resampling, which restarts mid-CoT).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cotrep.grading import MATH_INSTRUCTION

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
TEMPERATURE = 0.6
TOP_P = 0.95


@dataclass
class Completion:
    prompt_index: int        # index into the prompts passed to generate_from_ids
    new_ids: list[int]       # generated token ids (excludes the prefix)
    text: str                # decoded new tokens, special tokens skipped


class Generator:
    def __init__(self, device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        # Left padding is required for correct batched generation with a decoder.
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=dtype, device_map=device)
        self.model.eval()
        self.eos_id = self.tokenizer.eos_token_id

    # ---- prompt construction -------------------------------------------------
    def prompt_ids_for_problem(self, problem: str,
                               instruction: str = MATH_INSTRUCTION) -> list[int]:
        msgs = [{"role": "user", "content": f"{problem}\n\n{instruction}"}]
        enc = self.tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True)
        # transformers>=5 returns a BatchEncoding (a UserDict, NOT a dict subclass)
        # here, not a bare list of ids.
        ids = enc["input_ids"] if hasattr(enc, "keys") else enc
        return list(ids)

    # ---- generation ----------------------------------------------------------
    @torch.no_grad()
    def generate_from_ids(self, prefixes: list[list[int]], max_new_tokens: int,
                          temperature: float = TEMPERATURE, top_p: float = TOP_P,
                          batch_size: int = 32,
                          seed: int | None = None) -> list[Completion]:
        """Continue each token-id prefix. Returns one Completion per prefix (in order).

        Prefixes may differ in length; they are left-padded per batch. Sampling is
        stochastic unless ``temperature==0`` (greedy). ``seed`` seeds the RNG once.
        """
        if seed is not None:
            torch.manual_seed(seed)
        do_sample = temperature is not None and temperature > 0
        out: list[Completion] = [None] * len(prefixes)  # type: ignore
        for b0 in range(0, len(prefixes), batch_size):
            batch = prefixes[b0:b0 + batch_size]
            maxlen = max(len(p) for p in batch)
            input_ids = torch.full((len(batch), maxlen), self.tokenizer.pad_token_id,
                                   dtype=torch.long)
            attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
            for j, p in enumerate(batch):
                input_ids[j, maxlen - len(p):] = torch.tensor(p, dtype=torch.long)
                attn[j, maxlen - len(p):] = 1
            input_ids = input_ids.to(self.device)
            attn = attn.to(self.device)
            gen = self.model.generate(
                input_ids=input_ids, attention_mask=attn,
                max_new_tokens=max_new_tokens, do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                top_k=None, pad_token_id=self.tokenizer.pad_token_id)
            new = gen[:, maxlen:]
            for j in range(len(batch)):
                ids = new[j].tolist()
                # trim at first EOS
                if self.eos_id in ids:
                    ids = ids[:ids.index(self.eos_id)]
                text = self.tokenizer.decode(ids, skip_special_tokens=True)
                out[b0 + j] = Completion(b0 + j, ids, text)
        return out

    def generate_samples(self, prefixes: list[list[int]], n: int,
                         max_new_tokens: int, temperature: float = TEMPERATURE,
                         top_p: float = TOP_P, batch_size: int = 32,
                         seed: int | None = None) -> list[list[Completion]]:
        """``n`` independent completions per prefix. Returns one list per prefix.

        Interface-compatible with the vLLM backend (cotrep.vllm_backend). HF samples
        each batch row independently, so replicating prefixes yields independent draws.
        """
        flat = [p for p in prefixes for _ in range(n)]
        comps = self.generate_from_ids(flat, max_new_tokens, temperature, top_p,
                                       batch_size, seed)
        out: list[list[Completion]] = []
        for i in range(len(prefixes)):
            group = comps[i * n:(i + 1) * n]
            out.append([Completion(j, c.new_ids, c.text) for j, c in enumerate(group)])
        return out

    def sample_problem(self, problem: str, n: int, max_new_tokens: int = 2048,
                       temperature: float = TEMPERATURE, top_p: float = TOP_P,
                       batch_size: int = 32,
                       seed: int | None = None) -> list[Completion]:
        """Draw ``n`` independent completions for one problem (chat-templated)."""
        prefix = self.prompt_ids_for_problem(problem)
        return self.generate_from_ids([prefix] * n, max_new_tokens, temperature,
                                      top_p, batch_size, seed)
