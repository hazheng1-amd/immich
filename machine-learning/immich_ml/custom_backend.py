import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any, NamedTuple

import httpx
import numpy as np
import onnx
import onnxruntime as ort
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse
from numpy.typing import NDArray
from pydantic import TypeAdapter

from . import main
from .config import settings
from .main import ORJSONResponse, get_entries
from .models.base import InferenceEntry, InferenceModel
from .schemas import ModelFormat, ModelInput, ModelSession, ModelTensor, SessionNode, Shape
from .sessions.ort import GraphSpec


class ModelIO(NamedTuple):
    shape: tuple[int, ...] | None = None
    pin_output_batch: bool = False
    prepare_input: Callable[[ModelTensor], NDArray[Any]] | None = None
    prepare_output: Callable[[NDArray[np.float32]], NDArray[np.float32]] | None = None
    warmup_width: int = 320


class Rule(NamedTuple):
    provider: str
    precision: str
    custom_model_path: str | Path | None = None
    model_io: ModelIO = ModelIO()

    @property
    def backend(self) -> str:
        return {GPU: "gpu", NPU: "npu", CPU: "gpu"}[self.provider]


GPU = "MIGraphXExecutionProvider"
NPU = "VitisAIExecutionProvider"
CPU = "CPUExecutionProvider"
GPU_PRECISION_FLAGS = {
    "fp16": "migraphx_fp16_enable",
    "bf16": "migraphx_bf16_enable",
    "int8": "migraphx_int8_enable",
    "fp8": "migraphx_fp8_enable",
}
GPU_CALIBRATION_OPTION = "migraphx_int8_calibration_table_name"
GPU_NATIVE_CALIBRATION_OPTION = "migraphx_int8_use_native_calibration_table"
NPU_QUANTIZED_PRECISIONS = {"int8", "xint8", "a8w8", "a16w8", "s8s8", "u8s8", "s16s8", "u16s8"}
QUANTIZED_INPUT_DTYPES: dict[str, np.dtype[np.integer[Any]]] = {
    "tensor(int8)": np.dtype(np.int8),
    "tensor(uint8)": np.dtype(np.uint8),
    "tensor(int16)": np.dtype(np.int16),
    "tensor(uint16)": np.dtype(np.uint16),
}


def create_hybrid_session(model: InferenceModel[Any]) -> ModelSession | None:
    from .models.custom import find_rule

    rule = find_rule(model.model_name, model.model_task.value, model.model_type.value)
    if rule is None or model.model_format != ModelFormat.ONNX:
        return None
    if os.getenv("IMMICH_ML_BACKEND") != rule.backend:
        return None
    return HybridSession(model, rule)


def backend_port(backend: str) -> int:
    name, default = ("IMMICH_ML_NPU_PORT", 3005) if backend == "npu" else ("IMMICH_ML_GPU_PORT", 3004)
    value = os.getenv(name)
    if value is None:
        return default
    try:
        port = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a TCP port from 1 to 65535") from error
    if not 1 <= port <= 65535:
        raise ValueError(f"{name} must be a TCP port from 1 to 65535")
    return port


def route_port(entries: list[InferenceEntry[Any]]) -> int:
    from .models.custom import model_backend, split_task_backend

    detector_backend = split_task_backend(entries)
    if detector_backend is not None:
        return backend_port(detector_backend)
    backends = {model_backend(entry.name, entry.model.identity) for entry in entries}
    if len(backends) > 1:
        raise HTTPException(500, "The selected task does not support splitting stages across backends")
    return backend_port(next(iter(backends), "gpu"))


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


def _gpu_model(model_path: Path, rule: Rule, cache: Path) -> tuple[Path, dict[str, str]]:
    precision = rule.precision
    match precision:
        case "fp32" | "fp16" | "bf16":
            needs_calibration = False
        case "int8" | "fp8":
            needs_calibration = True
        case _:
            raise ValueError(f"Unsupported GPU precision: {precision}")

    cache.mkdir(parents=True, exist_ok=True)
    options = {"device_id": str(settings.device_id), "migraphx_model_cache_dir": str(cache)}
    for mode, flag in GPU_PRECISION_FLAGS.items():
        enabled = "1" if mode == precision else "0"
        override = os.getenv(f"ORT_{flag.upper()}")
        if override and override != enabled:
            raise ValueError(f"ORT_{flag.upper()} conflicts with GPU {precision.upper()}")
        options[flag] = enabled
    if not needs_calibration:
        return model_path, options

    table = cache / "calibration.flatbuffers"
    override = os.getenv(f"ORT_{GPU_CALIBRATION_OPTION.upper()}")
    if override and Path(override).resolve() != table.resolve():
        raise ValueError(f"ORT_{GPU_CALIBRATION_OPTION.upper()} conflicts with {table}")
    if os.getenv(f"ORT_{GPU_NATIVE_CALIBRATION_OPTION.upper()}", "0") != "0":
        raise ValueError(f"{table} requires ONNX Runtime's FlatBuffers calibration format")
    try:
        with table.open("rb") as calibration:
            compiled = cache / file_digest(calibration, "sha256").hexdigest()
    except OSError as error:
        raise ValueError(f"GPU {precision.upper()} cannot read MIGraphX calibration table at {table}") from error
    compiled.mkdir(exist_ok=True)
    options["migraphx_model_cache_dir"] = str(compiled)
    options[GPU_CALIBRATION_OPTION] = str(table.resolve())
    options[GPU_NATIVE_CALIBRATION_OPTION] = "0"
    return model_path, options


def _npu_model(model_path: Path, rule: Rule, cache: Path) -> tuple[Path, dict[str, str]]:
    precision = rule.precision
    options = {"cache_dir": str(cache), "cache_key": "model", "enable_cache_file_io_in_mem": "0"}

    match precision:
        case "bf16":
            cache.mkdir(parents=True, exist_ok=True)
            config = cache / "vaiml.json"
            with TemporaryDirectory(dir=cache) as directory:
                temporary = Path(directory) / config.name
                temporary.write_text(json.dumps(VAIML))
                temporary.replace(config)
            return model_path, options | {"config_file": str(config)}
        case _ if precision in NPU_QUANTIZED_PRECISIONS:
            if rule.custom_model_path is not None:
                prepared = model_path.parent / rule.custom_model_path
            else:
                prepared = cache / "model.onnx"
                legacy = cache.parent / "model.onnx"
                if precision == "u16s8" and not prepared.is_file() and legacy.is_file():
                    prepared = legacy
            if not prepared.is_file():
                raise ValueError(f"NPU {precision.upper()} requires a quantized ONNX model at {prepared}")
            cache.mkdir(parents=True, exist_ok=True)
            return prepared, options | {"target": "X2"}
        case _:
            raise ValueError(f"Unsupported NPU precision: {precision}")


def _cpu_model(model_path: Path, rule: Rule, threads: int) -> tuple[Path, dict[str, Any]]:
    if rule.precision != "fp32":
        raise ValueError(f"Unsupported CPU precision: {rule.precision}")
    graph = GraphSpec(model_path, {}, (), [CPU], [], threads=threads)
    return model_path, graph.provider_options[0]


def _prepare_model(model: InferenceModel[Any], rule: Rule) -> tuple[Path, dict[str, Any]]:
    provider, precision = rule.provider, rule.precision
    if rule.custom_model_path is not None and (provider != NPU or precision not in NPU_QUANTIZED_PRECISIONS):
        raise ValueError("custom_model_path requires an NPU quantized precision")
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"Required provider is unavailable: {provider}")

    path = model.model_path
    cache = model.model_dir / "hybrid" / precision
    if provider == GPU:
        return _gpu_model(path, rule, cache)
    if provider == NPU:
        return _npu_model(path, rule, cache)
    if provider == CPU:
        return _cpu_model(path, rule, model.threads)
    raise ValueError(f"Unsupported hybrid provider: {provider}")


def _static_model(source: Path, shape: tuple[int, ...], pin_output_batch: bool = False) -> Path:
    model = onnx.load(source, load_external_data=False)
    model_input = model.graph.input[0]
    dimensions = model_input.type.tensor_type.shape.dim
    input_shape = tuple(dimension.dim_value if dimension.HasField("dim_value") else None for dimension in dimensions)
    if len(input_shape) != len(shape) or any(
        actual is not None and actual != expected for actual, expected in zip(input_shape, shape, strict=True)
    ):
        raise ValueError(f"Model {source} input '{model_input.name}' has shape {input_shape}, expected {shape}")

    output_batch = model.graph.output[0].type.tensor_type.shape.dim[0] if pin_output_batch else None
    if None not in input_shape and (output_batch is None or output_batch.dim_value == 1):
        return source

    for dimension, size in zip(dimensions, shape, strict=True):
        if not dimension.HasField("dim_value"):
            dimension.dim_value = size
    if output_batch is not None:
        output_batch.dim_value = 1

    onnx.load_external_data_for_model(model, str(source.parent))
    data = model.SerializeToString()
    cache_key = sha256(os.fsencode(source.resolve()))
    cache_key.update(repr((shape, pin_output_batch)).encode())
    cache_key.update(data)
    dimensions_key = "x".join(map(str, shape))
    target = source.parent / "hybrid" / f"static-{dimensions_key}-{cache_key.hexdigest()}.onnx"
    if target.is_file():
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / target.name
        temporary.write_bytes(data)
        temporary.replace(target)
    return target


class HybridSession:
    def __init__(self, model: InferenceModel[Any], rule: Rule) -> None:
        self.model_io = rule.model_io
        provider, precision = rule.provider, rule.precision
        self.model_path, options = _prepare_model(model, rule)
        if self.model_io.shape is not None:
            self.model_path = _static_model(self.model_path, self.model_io.shape, self.model_io.pin_output_batch)
        self.provider = provider
        graph = GraphSpec(self.model_path, {}, (), [provider], [], threads=model.threads)
        session_options = graph.sess_options()
        session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session_options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        if provider == NPU:
            session_options.enable_mem_reuse = False
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=session_options, providers=[(provider, options)]
        )
        self.session.disable_fallback()
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"Failed to load {provider}")
        if provider == GPU:
            applied = self.session.get_provider_options()[provider]
            if any(applied.get(flag, "0") != options[flag] for flag in GPU_PRECISION_FLAGS.values()):
                raise RuntimeError(f"MIGraphX did not apply the GPU {precision.upper()} options")
        self.lock = nullcontext() if provider == CPU else Lock()
        self.inputs = self.session.get_inputs()
        self.metadata: dict[str, str] = self.session.get_modelmeta().custom_metadata_map
        if provider == GPU and precision == "fp16":
            has_quantization_metadata = not {"geak.input_quant_scale", "geak.input_quant_zero_point"}.isdisjoint(
                self.metadata
            )
            for node in self.inputs:
                if node.type in QUANTIZED_INPUT_DTYPES and (node.type != "tensor(uint8)" or has_quantization_metadata):
                    raise ValueError(
                        f"GPU FP16 cannot use quantized input '{node.name}' ({node.type}) in {self.model_path}. "
                        "Use the original ONNX model with a floating-point image input."
                    )
        first = self.inputs[0]
        self.input_quantization: tuple[float, int, int, int] | None = None
        if provider == NPU and precision in NPU_QUANTIZED_PRECISIONS and first.type in QUANTIZED_INPUT_DTYPES:
            limits = np.iinfo(QUANTIZED_INPUT_DTYPES[first.type])
            try:
                scale = float(self.metadata["geak.input_quant_scale"])
                zero_point = int(self.metadata["geak.input_quant_zero_point"])
            except (KeyError, ValueError) as error:
                raise ValueError(f"{self.model_path} needs input quantization scale and zero point") from error
            if not np.isfinite(scale) or scale <= 0 or not limits.min <= zero_point <= limits.max:
                raise ValueError(f"{self.model_path} has invalid input quantization parameters")
            self.input_quantization = scale, zero_point, limits.min, limits.max
        self.normalizes_input = first.type == "tensor(uint8)" and self.input_quantization is None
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
        dtypes: dict[str, np.dtype[Any]] = {
            "tensor(float)": np.dtype(np.float32),
            "tensor(float16)": np.dtype(np.float16),
            "tensor(int32)": np.dtype(np.int32),
            "tensor(int64)": np.dtype(np.int64),
            **QUANTIZED_INPUT_DTYPES,
        }
        prepare_input = self.model_io.prepare_input
        feed: dict[str, Any] = {}
        for node in self.inputs:
            value = input_feed[node.name]
            if prepare_input is not None and not self.normalizes_input:
                value = prepare_input(value)
            dtype = dtypes[node.type]
            if node.name == self.inputs[0].name and self.input_quantization is not None:
                scale, zero_point, minimum, maximum = self.input_quantization
                value = np.clip(np.rint(value / scale) + zero_point, minimum, maximum)
            feed[node.name] = np.ascontiguousarray(value, dtype=dtype)
        with self.lock:
            outputs = self.session.run(output_names, feed, run_options)
            if self.provider != CPU:
                outputs = [value.copy() for value in outputs]
        result = [value.astype(np.float32, copy=False) for value in outputs]
        prepare_output = self.model_io.prepare_output
        if prepare_output is not None:
            result = [prepare_output(value) for value in result]
        return result

    def warm(self) -> None:
        self.run(
            None,
            {
                node.name: np.zeros(
                    [
                        dim if isinstance(dim, int) and dim > 0 else self.model_io.warmup_width if index == 3 else 1
                        for index, dim in enumerate(node.shape)
                    ],
                    dtype=np.float32,
                )
                for node in self.inputs
            },
        )


def backend_entries(request: Request, entries: str = Form()) -> list[InferenceEntry[Any]]:
    from .models.custom import adapt_entries

    return adapt_entries(get_entries(entries), request.app.state.backend_role)


async def internal_request(operation: str, request: Request) -> Response:
    from .models.custom import handle_internal_request

    return await handle_internal_request(f"/internal/{operation}", request)


@asynccontextmanager
async def backend_lifespan(app: FastAPI) -> AsyncIterator[None]:
    from .models.custom import preload_for_backend

    preload = settings.preload
    async with AsyncExitStack() as stack:
        client = stack.enter_context(httpx.Client(timeout=settings.worker_timeout, trust_env=False))
        app.state.backend_client = client
        try:
            if preload is not None:
                settings.preload = preload_for_backend(preload, app.state.backend_role)
            await stack.enter_async_context(main.lifespan(app))
        finally:
            settings.preload = preload
        yield


def backend_app() -> FastAPI:
    backend = os.getenv("IMMICH_ML_BACKEND")
    if backend not in {"gpu", "npu"}:
        raise RuntimeError("Set IMMICH_ML_BACKEND to gpu or npu")
    main.app.state.backend_role = backend
    main.app.dependency_overrides[get_entries] = backend_entries
    main.app.add_api_route(
        "/internal/{operation}", internal_request, methods=["POST"], dependencies=[Depends(main.update_state)]
    )
    main.app.router.lifespan_context = backend_lifespan
    return main.app


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with httpx.AsyncClient(timeout=settings.worker_timeout, trust_env=False) as client:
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
