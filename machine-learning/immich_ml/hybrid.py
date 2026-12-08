import asyncio
import json
import os
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any, AsyncIterator, NamedTuple

import httpx
import numpy as np
import onnx
import onnxruntime as ort
from fastapi import Depends, FastAPI, File, Form, HTTPException
from fastapi.responses import PlainTextResponse
from numpy.typing import NDArray
from pydantic import TypeAdapter

from .config import clean_name, settings
from .main import ORJSONResponse, get_entries
from .models.base import InferenceEntry, InferenceModel
from .schemas import ModelFormat, ModelInput, ModelSession, SessionNode, Shape
from .sessions.ort import GraphSpec


class Rule(NamedTuple):
    backend: str
    provider: str
    precision: str
    prepared_graph: bool = False


GPU = "MIGraphXExecutionProvider"
NPU = "VitisAIExecutionProvider"
CPU = "CPUExecutionProvider"
RULES = {
    ("ViT-SO400M-16-SigLIP2-256__webli", "clip", "visual"): Rule("gpu", GPU, "fp16"),
    ("ViT-SO400M-16-SigLIP2-256__webli", "clip", "textual"): Rule("gpu", GPU, "fp16"),
    ("buffalo_l", "facial-recognition", "detection"): Rule("npu", NPU, "bf16"),
    ("buffalo_l", "facial-recognition", "recognition"): Rule("npu", NPU, "u16s8", True),
    ("PP-OCRv5_mobile", "ocr", "detection"): Rule("gpu", GPU, "fp16"),
    ("PP-OCRv5_mobile", "ocr", "recognition"): Rule("gpu", CPU, "fp32"),
}


def find_rule(name: str, task: str, kind: str) -> Rule | None:
    if not settings.legacy_models:
        return None
    return RULES.get((clean_name(name), task, kind))


def create_hybrid_session(model: InferenceModel[Any]) -> ModelSession | None:
    rule = find_rule(model.model_name, model.model_task.value, model.model_type.value)
    if rule is None or model.model_format != ModelFormat.ONNX:
        return None
    if os.getenv("IMMICH_ML_BACKEND") != rule.backend:
        return None
    return HybridSession(model, rule)


def route_port(entries: list[InferenceEntry[Any]]) -> int:
    rules = [find_rule(entry.name, entry.model.identity[1].value, entry.model.identity[0].value) for entry in entries]
    return 3005 if rules and all(rule is not None and rule.backend == "npu" for rule in rules) else 3004


VAIML = {
    "passes": [
        {"name": "init", "plugin": "vaip-pass_init"},
        {
            "name": "vaiml_partition",
            "plugin": "vaip-pass_vaiml_partition",
            "vaiml_config": {"optimize_level": 2, "preferred_data_storage": "auto"},
        },
    ],
    "target": "VAIML",
    "targets": [{"name": "VAIML", "pass": ["init", "vaiml_partition"]}],
}


def _static_ocr_model(source: Path, kind: str) -> Path:
    target = source.parent / "hybrid/ocr-static.onnx"
    if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return target

    model = onnx.load(source)
    dimensions = model.graph.input[0].type.tensor_type.shape.dim
    if all(dimension.HasField("dim_value") for dimension in dimensions):
        return source

    shape = (1, 3, 544, 960) if kind == "detection" else (1, 3, 48, 320)
    for dimension, size in zip(dimensions, shape, strict=True):
        if not dimension.HasField("dim_value"):
            dimension.dim_value = size
    if kind == "recognition":
        model.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 1

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / target.name
        onnx.save(model, temporary)
        temporary.replace(target)
    return target


class HybridSession:
    def __init__(self, model: InferenceModel[Any], rule: Rule) -> None:
        self.task, self.kind = model.model_task.value, model.model_type.value
        role, provider, precision, prepared_graph = rule
        self.model_path = model.model_dir / "hybrid/model.onnx" if prepared_graph else model.model_path
        if prepared_graph and not self.model_path.is_file():
            raise FileNotFoundError(
                f"Prepare the hybrid model artifact at {self.model_path}; keep the original model intact"
            )
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"Required provider is unavailable: {provider}")
        if self.task == "ocr":
            self.model_path = _static_ocr_model(self.model_path, self.kind)
        self.provider = provider
        cache = model.model_dir / "hybrid" / precision
        cache.mkdir(parents=True, exist_ok=True)
        options = {"arena_extend_strategy": "kSameAsRequested"}
        if provider == "MIGraphXExecutionProvider":
            options = {
                "device_id": settings.device_id,
                "migraphx_fp16_enable": "1",
                "migraphx_model_cache_dir": str(cache),
            }
        elif provider == "VitisAIExecutionProvider":
            options = {"cache_dir": str(cache), "cache_key": "model", "enable_cache_file_io_in_mem": "0"}
            if precision == "bf16":
                config = cache / "vaiml.json"
                config.write_text(json.dumps(VAIML))
                options["config_file"] = str(config)
            else:
                options["target"] = "X2"
        session_options = GraphSpec(self.model_path, {}, (), [provider], [], threads=model.threads).sess_options()
        session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session_options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        if role == "npu":
            session_options.enable_mem_reuse = False
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=session_options, providers=[(provider, options)]
        )
        self.session.disable_fallback()
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"Failed to load {provider}")
        if provider == "MIGraphXExecutionProvider":
            if self.session.get_provider_options()[provider].get("migraphx_fp16_enable") != "1":
                raise RuntimeError("GPU FP16 was not enabled")
        self.lock = nullcontext() if provider == "CPUExecutionProvider" else Lock()
        self.inputs = self.session.get_inputs()
        self.metadata: dict[str, str] = self.session.get_modelmeta().custom_metadata_map
        first = self.inputs[0]
        self.normalizes_input = first.type == "tensor(uint8)"
        height = first.shape[2] if len(first.shape) == 4 and isinstance(first.shape[2], int) else None
        width = first.shape[3] if len(first.shape) == 4 and isinstance(first.shape[3], int) else None
        self.shapes, self.batches = (Shape(1, height=height, width=width),), (1,)

    def for_shape(self, shape: Shape) -> "HybridSession":
        if shape.batch != 1:
            raise ValueError("The selected model exports require batch=1")
        return self

    def get_inputs(self) -> list[SessionNode]:
        return list(self.inputs)

    def get_outputs(self) -> list[SessionNode]:
        return list(self.session.get_outputs())

    def get_metadata(self) -> dict[str, str]:
        return self.metadata

    def run(
        self, output_names: list[str] | None, input_feed: ModelInput, run_options: Any = None
    ) -> list[NDArray[np.float32]]:
        dtypes = {
            "tensor(float)": np.float32,
            "tensor(float16)": np.float16,
            "tensor(int32)": np.int32,
            "tensor(int64)": np.int64,
            "tensor(uint8)": np.uint8,
            "tensor(uint16)": np.uint16,
        }
        feed: dict[str, Any] = {}
        for node in self.inputs:
            value = input_feed[node.name]
            if (self.task, self.kind) == ("ocr", "detection"):
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
                value = ((value + np.float32(1)) * np.float32(0.5) - mean) / std
            if node.type == "tensor(uint16)":
                scale = np.float32(self.metadata["geak.input_quant_scale"])
                zero = int(self.metadata["geak.input_quant_zero_point"])
                value = np.clip(np.rint(value * (np.float32(1) / scale)) + zero, 0, 65535)
            feed[node.name] = np.ascontiguousarray(value, dtype=dtypes[node.type])
        with self.lock:
            outputs = self.session.run(output_names, feed, run_options)
            if self.provider != "CPUExecutionProvider":
                outputs = [value.copy() for value in outputs]
        result = [value.astype(np.float32, copy=False) for value in outputs]
        if (self.task, self.kind) == ("facial-recognition", "recognition"):
            result = [value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-12) for value in result]
        return result

    def warm(self) -> None:
        self.run(
            None,
            {
                node.name: np.zeros(
                    [
                        dim if isinstance(dim, int) and dim > 0 else 320 if index == 3 else 1
                        for index, dim in enumerate(node.shape)
                    ],
                    dtype=np.float32,
                )
                for node in self.inputs
            },
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with httpx.AsyncClient(timeout=settings.worker_timeout) as client:
        app.state.client = client
        yield


app = FastAPI(lifespan=lifespan)


@app.get("/ping")
def ping() -> PlainTextResponse:
    return PlainTextResponse("pong")


@app.post("/predict")
async def predict(
    entries: list[InferenceEntry[Any]] = Depends(get_entries),
    image: bytes | None = File(default=None),
    text: str | None = Form(default=None),
) -> ORJSONResponse:
    tasks: dict[str, list[InferenceEntry[Any]]] = {}
    for entry in entries:
        tasks.setdefault(entry.model.identity[1].value, []).append(entry)
    grouped: dict[int, dict[str, Any]] = {}
    for task, task_entries in tasks.items():
        port = route_port(task_entries)
        for entry in task_entries:
            kind = entry.model.identity[0].value
            grouped.setdefault(port, {}).setdefault(task, {})[kind] = {
                "modelName": entry.name,
                "options": TypeAdapter(type(entry.options)).dump_python(entry.options, by_alias=True),
            }

    async def request(port: int, payload: dict[str, Any]) -> dict[str, Any]:
        data = {"entries": json.dumps(payload)}
        if text is not None:
            data["text"] = text
        try:
            response = await app.state.client.post(
                f"http://127.0.0.1:{port}/predict",
                data=data,
                files={"image": ("image", image, "application/octet-stream")} if image is not None else None,
            )
        except httpx.HTTPError as error:
            raise HTTPException(503, f"ML backend unavailable on port {port}") from error
        try:
            result = response.json()
        except ValueError as error:
            raise HTTPException(502, "ML backend returned invalid JSON") from error
        if response.is_error:
            detail = result.get("detail", response.text) if isinstance(result, dict) else response.text
            raise HTTPException(response.status_code, detail)
        if not isinstance(result, dict) or not set(payload).issubset(result):
            raise HTTPException(502, "ML backend returned an incomplete result")
        return result

    outputs = await asyncio.gather(*(request(port, payload) for port, payload in grouped.items()))
    return ORJSONResponse({key: value for output in outputs for key, value in output.items()})
