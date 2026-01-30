from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

@dataclass
class LLMConfig:
    model_name: str = "THUDM/chatglm3-6b"
    device: str = "cuda"
    max_new_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.9
    load_in_4bit: bool = False

class LocalLLM:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        kwargs = {"trust_remote_code": True}
        if cfg.load_in_4bit:
            kwargs.update(dict(load_in_4bit=True, device_map="auto"))
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, **kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kwargs)
        if not cfg.load_in_4bit:
            self.model.to(cfg.device)
        self.model.eval()

    @torch.inference_mode()
    def generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        out = self.model.generate(
            **inputs,
            max_new_tokens=self.cfg.max_new_tokens,
            do_sample=True if self.cfg.temperature > 0 else False,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p
        )
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        # 尝试截掉 prompt 前缀（不同模型行为略有差异）
        if prompt in text:
            return text.split(prompt, 1)[-1].strip()
        return text.strip()
