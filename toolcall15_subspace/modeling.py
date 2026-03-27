from __future__ import annotations

import importlib.util
import json
import os
import re
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from toolcall15_subspace.runtime import ensure_overlay

ensure_overlay()

import torch
from openai import OpenAI
from transformers import AutoModelForImageTextToText, AutoTokenizer

os.environ.setdefault("HF_ENABLE_PARALLEL_LOADING", "1")
os.environ.setdefault("HF_PARALLEL_LOADING_WORKERS", str(min(32, os.cpu_count() or 8)))


TOOL_CALL_RE = re.compile(r"<tool_call>\s*<function=([^\n>]+)>\s*(.*?)</function>\s*</tool_call>", re.DOTALL)
PARAM_RE = re.compile(r"<parameter=([^\n>]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
THINK_RE = re.compile(r"^\s*<think>\s*(.*?)\s*</think>\s*(.*)$", re.DOTALL)


@dataclass
class BackendToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class AssistantTurn:
    content: str
    tool_calls: list[BackendToolCall]
    raw_text: str
    reasoning: str = ""
    latency_seconds: float | None = None


@dataclass
class InterventionSpec:
    kind: str
    layer: int
    target: str = "layer"
    phase: str = "all"
    strength: float = 1.0
    positions: str = "all"
    channels: list[int] | None = None
    vector_path: str | None = None
    name: str | None = None

    def label(self) -> str:
        return self.name or f"{self.kind}@{self.target}:{self.layer}:{self.phase}:{self.strength}"


@dataclass
class ActivationRecord:
    module_name: str
    phase: str
    shape: list[int]
    last_token_norm: float
    mean_abs: float
    top_channels: list[dict[str, float]]
    vector_key: str | None = None
    context: dict[str, Any] = field(default_factory=dict)


class ActivationRecorder:
    def __init__(self, watch_modules: Iterable[str], top_k: int = 16, store_full_vectors: bool = False):
        self.watch_modules = set(watch_modules)
        self.top_k = top_k
        self.store_full_vectors = store_full_vectors
        self.records: list[ActivationRecord] = []
        self.vectors: dict[str, np.ndarray] = {}
        self.context: dict[str, Any] = {}
        self._seen_counts: dict[tuple[str, str], int] = {}

    def set_context(self, **context: Any) -> None:
        self.context = dict(context)

    def record(self, module_name: str, tensor: torch.Tensor, phase: str) -> None:
        if module_name not in self.watch_modules:
            return
        if tensor.ndim < 3:
            return
        vector = tensor[0, -1].detach().float().cpu()
        top_k = min(self.top_k, vector.numel())
        values, indices = torch.topk(vector.abs(), k=top_k)
        key_base = (module_name, phase)
        count = self._seen_counts.get(key_base, 0)
        self._seen_counts[key_base] = count + 1
        vector_key = None
        if self.store_full_vectors:
            vector_key = f"{module_name}|{phase}|{count}"
            self.vectors[vector_key] = vector.numpy()
        self.records.append(
            ActivationRecord(
                module_name=module_name,
                phase=phase,
                shape=list(tensor.shape),
                last_token_norm=float(vector.norm().item()),
                mean_abs=float(vector.abs().mean().item()),
                top_channels=[
                    {"index": int(index.item()), "value": float(vector[index].item()), "abs": float(value.item())}
                    for value, index in zip(values, indices)
                ],
                vector_key=vector_key,
                context=dict(self.context),
            )
        )

    def save_vectors(self, path: Path) -> None:
        if not self.vectors:
            return
        np.savez_compressed(path, **self.vectors)


class InterventionController:
    def __init__(self, specs: list[InterventionSpec] | None = None, recorder: ActivationRecorder | None = None):
        self.specs = specs or []
        self.recorder = recorder
        self._vector_cache: dict[str, torch.Tensor] = {}

    def _resolve_module_name(self, spec: InterventionSpec, modules: dict[str, torch.nn.Module]) -> str:
        prefix = f"model.language_model.layers.{spec.layer}"
        if spec.target == "layer":
            return prefix
        if spec.target == "mlp":
            return f"{prefix}.mlp"
        if spec.target == "self_attn":
            return f"{prefix}.self_attn"
        if spec.target == "linear_attn":
            return f"{prefix}.linear_attn"
        if spec.target == "attn":
            self_attn = f"{prefix}.self_attn"
            return self_attn if self_attn in modules else f"{prefix}.linear_attn"
        raise ValueError(f"Unsupported intervention target: {spec.target}")

    def _load_vector(self, spec: InterventionSpec, hidden_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if not spec.vector_path:
            raise ValueError(f"{spec.label()} requires vector_path.")
        if spec.vector_path not in self._vector_cache:
            vector_path = Path(spec.vector_path)
            if vector_path.suffix == ".json":
                raw = json.loads(vector_path.read_text())
                vector = np.asarray(raw, dtype=np.float32)
            elif vector_path.suffix == ".npz":
                data = np.load(vector_path)
                key = data.files[0]
                vector = data[key]
            else:
                vector = np.load(vector_path)
            if vector.shape[-1] != hidden_size:
                raise ValueError(f"{spec.label()} vector width {vector.shape[-1]} != hidden size {hidden_size}.")
            self._vector_cache[spec.vector_path] = torch.from_numpy(vector.astype(np.float32))
        return self._vector_cache[spec.vector_path].to(device=device, dtype=dtype)

    def _apply_spec(self, spec: InterventionSpec, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim < 3:
            return tensor
        phase = "decode" if tensor.shape[1] == 1 else "prefill"
        if spec.phase != "all" and spec.phase != phase:
            return tensor
        modified = tensor.clone()
        positions = slice(None) if spec.positions == "all" else slice(-1, None)
        if spec.kind == "residual_scale":
            modified[:, positions, :] *= spec.strength
            return modified
        if spec.kind == "channel_scale":
            if not spec.channels:
                raise ValueError(f"{spec.label()} requires channels.")
            modified[:, positions, spec.channels] *= spec.strength
            return modified
        if spec.kind == "channel_mask":
            if not spec.channels:
                raise ValueError(f"{spec.label()} requires channels.")
            modified[:, positions, spec.channels] = 0
            return modified
        if spec.kind == "residual_add":
            vector = self._load_vector(spec, modified.shape[-1], modified.device, modified.dtype)
            modified[:, positions, :] += spec.strength * vector
            return modified
        raise ValueError(f"Unsupported intervention kind: {spec.kind}")

    def _wrap_output(self, original: Any, updated_tensor: torch.Tensor) -> Any:
        if isinstance(original, torch.Tensor):
            return updated_tensor
        if isinstance(original, tuple):
            return (updated_tensor, *original[1:])
        return original

    def build_handles(self, model: torch.nn.Module, watch_modules: Iterable[str]) -> ExitStack:
        modules = dict(model.named_modules())
        stack = ExitStack()
        watched = set(watch_modules)
        grouped_specs: dict[str, list[InterventionSpec]] = {}
        for spec in self.specs:
            module_name = self._resolve_module_name(spec, modules)
            grouped_specs.setdefault(module_name, []).append(spec)
        for module_name in sorted(watched | set(grouped_specs)):
            if module_name not in modules:
                raise ValueError(f"Module {module_name} not found in model.")
            module = modules[module_name]
            specs = grouped_specs.get(module_name, [])

            def hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any, *, module_name: str = module_name, specs: list[InterventionSpec] = specs) -> Any:
                tensor = output[0] if isinstance(output, tuple) else output
                if not isinstance(tensor, torch.Tensor):
                    return output
                phase = "decode" if tensor.ndim >= 3 and tensor.shape[1] == 1 else "prefill"
                if self.recorder is not None:
                    self.recorder.record(module_name, tensor, phase)
                updated = tensor
                for spec in specs:
                    updated = self._apply_spec(spec, updated)
                if updated is tensor:
                    return output
                return self._wrap_output(output, updated)

            stack.enter_context(module.register_forward_hook(hook))
        return stack


class DirectHFBackend:
    def __init__(
        self,
        model_id: str,
        device: str = "cuda:0",
        torch_dtype: str = "bfloat16",
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        enable_thinking: bool = False,
    ):
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.enable_thinking = enable_thinking
        dtype = getattr(torch, torch_dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "dtype": dtype,
            "device_map": {"": device} if device.startswith("cuda") else None,
            "low_cpu_mem_usage": True,
        }
        if device.startswith("cuda") and importlib.util.find_spec("flash_attn") is not None:
            model_kwargs["attn_implementation"] = "flash_attention_2"
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
        if not device.startswith("cuda"):
            self.model.to(device)
        self.model.eval()

    def _parse_tool_calls(self, raw_text: str) -> tuple[str, str, list[BackendToolCall]]:
        text = raw_text.replace("<|im_end|>", "").strip()
        reasoning = ""
        match = THINK_RE.match(text)
        if match:
            reasoning = match.group(1).strip()
            text = match.group(2).strip()
        tool_calls: list[BackendToolCall] = []
        for index, match in enumerate(TOOL_CALL_RE.finditer(text), start=1):
            function_name = match.group(1).strip()
            body = match.group(2)
            arguments: dict[str, Any] = {}
            for param_match in PARAM_RE.finditer(body):
                key = param_match.group(1).strip()
                raw_value = param_match.group(2).strip()
                try:
                    arguments[key] = json.loads(raw_value)
                except Exception:
                    arguments[key] = raw_value
            tool_calls.append(BackendToolCall(id=f"direct_tool_call_{index}", name=function_name, arguments=arguments))
        content = TOOL_CALL_RE.sub("", text).strip()
        return reasoning, content, tool_calls

    def generate_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        interventions: list[InterventionSpec] | None = None,
        recorder: ActivationRecorder | None = None,
        watch_modules: Iterable[str] | None = None,
    ) -> AssistantTurn:
        watch_modules = list(watch_modules or [])
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=self.enable_thinking,
        )
        model_device = next(self.model.parameters()).device
        inputs = {key: value.to(model_device) for key, value in inputs.items()}
        controller = InterventionController(interventions, recorder)
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if self.temperature > 0:
            generation_kwargs["do_sample"] = True
            generation_kwargs["temperature"] = self.temperature
        else:
            generation_kwargs["do_sample"] = False
        if self.top_p is not None:
            generation_kwargs["top_p"] = self.top_p
        if self.top_k is not None:
            generation_kwargs["top_k"] = self.top_k
        if self.min_p is not None:
            generation_kwargs["min_p"] = self.min_p
        start = time.perf_counter()
        with torch.inference_mode():
            with controller.build_handles(self.model, watch_modules):
                outputs = self.model.generate(**inputs, **generation_kwargs)
        latency = time.perf_counter() - start
        prompt_length = inputs["input_ids"].shape[1]
        generated = outputs[0, prompt_length:]
        raw_text = self.tokenizer.decode(generated, skip_special_tokens=False)
        reasoning, content, tool_calls = self._parse_tool_calls(raw_text)
        return AssistantTurn(content=content, tool_calls=tool_calls, raw_text=raw_text, reasoning=reasoning, latency_seconds=latency)


class OpenAICompatibleBackend:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        timeout: float = 600.0,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p

    def generate_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        interventions: list[InterventionSpec] | None = None,
        recorder: ActivationRecorder | None = None,
        watch_modules: Iterable[str] | None = None,
    ) -> AssistantTurn:
        if interventions:
            raise ValueError("OpenAI-compatible backend does not support direct activation interventions.")
        if recorder is not None or watch_modules:
            raise ValueError("OpenAI-compatible backend does not expose activation recording.")
        provider_messages: list[dict[str, Any]] = []
        for message in messages:
            payload = dict(message)
            if payload.get("tool_calls"):
                payload["tool_calls"] = [
                    {
                        "id": tool_call.get("id", f"tool_call_{index + 1}"),
                        "type": "function",
                        "function": {
                            "name": tool_call["function"]["name"],
                            "arguments": json.dumps(tool_call["function"]["arguments"], ensure_ascii=False),
                        },
                    }
                    for index, tool_call in enumerate(payload["tool_calls"])
                ]
            provider_messages.append(payload)
        extra_body: dict[str, Any] = {}
        if self.top_k is not None:
            extra_body["top_k"] = self.top_k
        if self.min_p is not None:
            extra_body["min_p"] = self.min_p
        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=provider_messages,
            tools=tools,
            tool_choice="auto",
            parallel_tool_calls=True,
            temperature=self.temperature,
            top_p=self.top_p,
            extra_body=extra_body or None,
        )
        latency = time.perf_counter() - start
        message = response.choices[0].message
        content = message.content or ""
        tool_calls: list[BackendToolCall] = []
        for call in message.tool_calls or []:
            arguments = call.function.arguments
            if isinstance(arguments, str):
                try:
                    parsed = json.loads(arguments)
                except Exception:
                    parsed = {}
            else:
                parsed = arguments or {}
            tool_calls.append(BackendToolCall(id=call.id or f"tool_call_{len(tool_calls)+1}", name=call.function.name, arguments=parsed))
        return AssistantTurn(content=content, tool_calls=tool_calls, raw_text=content, latency_seconds=latency)


def messages_for_qwen(
    system_prompt: str,
    user_message: str,
    reference_date: str = "2026-03-20",
    reference_day: str = "Friday",
) -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": f"{system_prompt}\n\nBenchmark context: today is {reference_date} ({reference_day}). Use this date for any relative time request.",
        },
        {"role": "user", "content": user_message},
    ]


def encode_assistant_message(turn: AssistantTurn) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": turn.content}
    if turn.tool_calls:
        message["tool_calls"] = [
            {"type": "function", "function": {"name": call.name, "arguments": call.arguments}} for call in turn.tool_calls
        ]
    return message
