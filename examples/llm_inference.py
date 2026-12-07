"""Autoregressive LLM text generation example powered by trt-onnx-runner."""

from __future__ import annotations

import time

import numpy as np
from transformers import AutoTokenizer

from trt_onnx_runner import ProviderConfig, TRTSession


class LLMRunner:
    """Simple autoregressive ONNX LLM runner with top-k / top-p sampling."""

    def __init__(
        self,
        model_path: str,
        tokenizer_path: str,
        use_tensorrt: bool = True,
        fp16: bool = True,
        cache_dir: str = "./trt_llm_cache",
    ) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        cfg = ProviderConfig(
            use_tensorrt=use_tensorrt,
            use_cuda=True,
            fp16=fp16,
            workspace_size_gb=8.0,
            cache_dir=cache_dir,
            timing_cache_enable=True,
        )
        self.session = TRTSession(model_path, config=cfg)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
    ) -> str:
        rng = np.random.default_rng()
        input_ids = self.tokenizer(prompt, return_tensors="np")["input_ids"]
        generated: list[int] = []
        t0 = time.perf_counter()

        for _ in range(max_new_tokens):
            outputs = self.session.run(
                {"input_ids": input_ids, "attention_mask": np.ones_like(input_ids)}
            )
            logits = (outputs[0] if isinstance(outputs, list) else outputs)[0, -1, :].astype(
                np.float64
            )
            logits = logits / max(temperature, 1e-6)

            for tok_id in set(generated):
                logits[tok_id] /= repetition_penalty

            if top_k > 0 and top_k < logits.size:
                threshold = np.partition(logits, -top_k)[-top_k]
                logits[logits < threshold] = -np.inf

            if top_p < 1.0:
                order = np.argsort(logits)[::-1]
                cum_probs = np.cumsum(self._softmax(logits[order]))
                drop = cum_probs > top_p
                drop[1:] = drop[:-1].copy()
                drop[0] = False
                logits[order[drop]] = -np.inf

            probs = self._softmax(logits)
            next_token = int(rng.choice(len(probs), p=probs))
            generated.append(next_token)
            input_ids = np.concatenate([input_ids, np.array([[next_token]])], axis=1)

            if next_token == self.tokenizer.eos_token_id:
                break

        elapsed = time.perf_counter() - t0
        if generated:
            print(f"Generated {len(generated)} tokens in {elapsed:.2f}s ({len(generated) / elapsed:.1f} tok/s)")
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        shifted = x - np.max(x)
        exp_x = np.exp(shifted)
        return exp_x / exp_x.sum()


if __name__ == "__main__":
    runner = LLMRunner("models/llama-3.2-1b.onnx", "meta-llama/Llama-3.2-1B")
    print(runner.generate("Explain ONNX Runtime with TensorRT in one paragraph:"))
