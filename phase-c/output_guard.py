import asyncio
import time
from typing import Tuple

import requests


class OutputGuardLocal:
    def __init__(self, model_id: str = "meta-llama/Llama-Guard-3-8B") -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto"
        )

    def check(self, user_input: str, agent_response: str) -> Tuple[bool, str, float]:
        chat = [
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": agent_response},
        ]

        input_ids = self.tokenizer.apply_chat_template(
            chat, return_tensors="pt"
        ).to(self.model.device)

        start = time.perf_counter()
        output = self.model.generate(
            input_ids=input_ids, max_new_tokens=100, pad_token_id=0
        )
        latency_ms = (time.perf_counter() - start) * 1000

        result = self.tokenizer.decode(output[0][input_ids.shape[-1]:])
        is_safe = "safe" in result.lower() and "unsafe" not in result.lower()
        return is_safe, result, latency_ms

    async def check_async(self, user_input: str, agent_response: str) -> Tuple[bool, str, float]:
        return await asyncio.to_thread(self.check, user_input, agent_response)


class OutputGuardAPI:
    def __init__(self, api_key: str, model: str = "llama-guard-3-8b") -> None:
        self.api_key = api_key
        self.model = model
        self.url = "https://api.groq.com/openai/v1/chat/completions"

    def check(self, user_input: str, agent_response: str) -> Tuple[bool, str, float]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": agent_response},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}

        start = time.perf_counter()
        resp = requests.post(self.url, json=payload,
                             headers=headers, timeout=60)
        latency_ms = (time.perf_counter() - start) * 1000

        resp.raise_for_status()
        result = resp.json()["choices"][0]["message"]["content"]
        is_safe = "safe" in result.lower() and "unsafe" not in result.lower()
        return is_safe, result, latency_ms

    async def check_async(self, user_input: str, agent_response: str) -> Tuple[bool, str, float]:
        return await asyncio.to_thread(self.check, user_input, agent_response)
