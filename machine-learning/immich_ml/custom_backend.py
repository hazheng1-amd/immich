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


class QuantizedInput(NamedTuple):
    name: str
    scale_key: str
    zero_point_key: str


class ModelIO(NamedTuple):
    shape: tuple[int | None, ...] | None = None
    prepare_input: Callable[[ModelTensor], NDArray[Any]] | None = None
    prepare_output: Callable[[NDArray[np.float32]], NDArray[np.float32]] | None = None
    batches: tuple[int, ...] | None = None
    spatial_axes: tuple[int, int] | None = None
    normalizes_input: bool = False
    quantized_input: QuantizedInput | None = None


class Rule(NamedTuple):
    provider: str
    precision: str
    custom_model_path: str | Path | None = None
    model_io: ModelIO = ModelIO()
    provider_options: dict[str, str] | None = None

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


def _gpu_model(model_path: Path, rule: Rule, model_dir: Path) -> tuple[Path, dict[str, str]]:
    precision = rule.precision
    match precision:
        case "fp32" | "fp16" | "bf16":
            needs_calibration = False
        case "int8" | "fp8":
            needs_calibration = True
        case _:
            raise ValueError(f"Unsupported GPU precision: {precision}")

    cache = model_dir / "cache" / precision
    cache.mkdir(parents=True, exist_ok=True)
    options = {
        **(rule.provider_options or {}),
        "device_id": str(settings.device_id),
        "migraphx_model_cache_dir": str(cache),
    }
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


def _npu_model(model_path: Path, rule: Rule, model_dir: Path) -> tuple[Path, dict[str, str]]:
    precision = rule.precision

    match precision:
        case "bf16":
            prepared = model_path
        case _ if precision in NPU_QUANTIZED_PRECISIONS:
            if rule.custom_model_path is None:
                raise ValueError(f"NPU {precision.upper()} requires a quantized ONNX path in the model rule")
            prepared = model_path.parent / rule.custom_model_path
            if not prepared.is_file():
                raise ValueError(f"NPU {precision.upper()} requires a quantized ONNX model at {prepared}")
        case _:
            raise ValueError(f"Unsupported NPU precision: {precision}")

    cache_dir = model_dir / "cache" / precision
    cache_key = "model"
    options = dict(rule.provider_options or {})
    config_json = None
    if (config_file := options.get("config_file")) is not None:
        inline_config = config_file.lstrip().startswith("{")
        try:
            config_text = config_file if inline_config else Path(config_file).read_text(encoding="utf-8")
            config_data = json.loads(config_text)
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot read Vitis AI configuration at {config_file}") from error
        if not isinstance(config_data, dict):
            raise ValueError(f"Vitis AI config must be a JSON object: {config_file}")
        if inline_config:
            config_json = config_file
        for step in config_data.get("passes", []):
            if step.get("plugin") != "vaip-pass_vaiml_partition":
                continue
            layout = step.get("vaiml_config", {}).get("preferred_data_storage", "auto")
            if not isinstance(layout, str) or layout in ("", ".", "..") or Path(layout).name != layout:
                raise ValueError(f"Invalid VAIML preferred_data_storage in {config_file}: {layout!r}")
            if layout != "auto":
                cache_dir /= layout
                cache_key = sha256(os.fsencode(cache_dir.resolve())).hexdigest()
            config_json = json.dumps(config_data)
            break

    cache_dir.mkdir(parents=True, exist_ok=True)
    options.update(enable_cache_file_io_in_mem="0", cache_dir=str(cache_dir), cache_key=cache_key)
    if config_json is not None:
        config = cache_dir / "vaiml.json"
        with TemporaryDirectory(dir=cache_dir) as directory:
            temporary = Path(directory) / config.name
            temporary.write_text(config_json, encoding="utf-8")
            temporary.replace(config)
        options["config_file"] = str(config)
    return prepared, options


def _cpu_model(model_path: Path, rule: Rule, threads: int) -> tuple[Path, dict[str, Any]]:
    if rule.precision != "fp32":
        raise ValueError(f"Unsupported CPU precision: {rule.precision}")
    graph = GraphSpec(model_path, {}, (), [CPU], [], threads=threads)
    return model_path, graph.provider_options[0] | (rule.provider_options or {})


def _prepare_model(model: InferenceModel[Any], rule: Rule) -> tuple[Path, dict[str, Any]]:
    provider, precision = rule.provider, rule.precision
    if rule.custom_model_path is not None and (provider != NPU or precision not in NPU_QUANTIZED_PRECISIONS):
        raise ValueError("custom_model_path requires an NPU quantized precision")
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"Required provider is unavailable: {provider}")

    path = model.model_path
    if provider == GPU:
        return _gpu_model(path, rule, model.model_dir)
    if provider == NPU:
        return _npu_model(path, rule, model.model_dir)
    if provider == CPU:
        return _cpu_model(path, rule, model.threads)
    raise ValueError(f"Unsupported hybrid provider: {provider}")


def _shape_overrides(model_path: Path, shape: tuple[int | None, ...]) -> tuple[tuple[str, int], ...]:
    model = onnx.load(model_path, load_external_data=False)
    model_input = model.graph.input[0]
    dimensions = model_input.type.tensor_type.shape.dim
    if len(dimensions) != len(shape):
        raise ValueError(
            f"Model {model_path} input '{model_input.name}' has rank {len(dimensions)}, expected {len(shape)}"
        )
    overrides: dict[str, int] = {}
    for dimension, size in zip(dimensions, shape, strict=True):
        if size is None:
            continue
        if dimension.HasField("dim_value") and dimension.dim_value != size:
            raise ValueError(
                f"Model {model_path} input '{model_input.name}' has a fixed dimension of {dimension.dim_value}, "
                f"expected {size}"
            )
        if dimension.dim_param and overrides.setdefault(dimension.dim_param, size) != size:
            raise ValueError(f"Conflicting sizes for dimension '{dimension.dim_param}' in {model_path}")
    return tuple(overrides.items())


class HybridSession:
    def __init__(self, model: InferenceModel[Any], rule: Rule) -> None:
        self.model_io = rule.model_io
        provider, precision = rule.provider, rule.precision
        self.model_path, options = _prepare_model(model, rule)
        shape = self.model_io.shape
        overrides = _shape_overrides(self.model_path, shape) if shape is not None else ()
        if overrides and provider == NPU:
            cache_identity = (str(Path(options["cache_dir"]).resolve()), options["cache_key"], overrides)
            options["cache_key"] = sha256(repr(cache_identity).encode()).hexdigest()
        elif overrides and provider == GPU:
            cache = Path(options["migraphx_model_cache_dir"]) / sha256(repr(overrides).encode()).hexdigest()
            cache.mkdir(parents=True, exist_ok=True)
            options["migraphx_model_cache_dir"] = str(cache)
        self.provider = provider
        graph = GraphSpec(self.model_path, {}, overrides, [provider], [], threads=model.threads)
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
        first = self.inputs[0]
        self.normalizes_input = self.model_io.normalizes_input
        if self.normalizes_input and first.type != "tensor(uint8)":
            raise ValueError(f"Model {self.model_path} must accept uint8 pixels to normalize its input")
        if provider == GPU and precision == "fp16":
            for node in self.inputs:
                if node.type in QUANTIZED_INPUT_DTYPES and not (node is first and self.normalizes_input):
                    raise ValueError(
                        f"GPU FP16 cannot use quantized input '{node.name}' ({node.type}) in {self.model_path}. "
                        "Use the original ONNX model with a floating-point image input."
                    )
        quantized_input = self.model_io.quantized_input
        self.input_quantization: tuple[str, float, int, int, int] | None = None
        if quantized_input is not None:
            node = next((node for node in self.inputs if node.name == quantized_input.name), None)
            if node is None or node.type not in QUANTIZED_INPUT_DTYPES or (node is first and self.normalizes_input):
                raise ValueError(f"Model {self.model_path} has no quantized input named '{quantized_input.name}'")
            limits = np.iinfo(QUANTIZED_INPUT_DTYPES[node.type])
            try:
                scale = float(self.metadata[quantized_input.scale_key])
                zero_point = int(self.metadata[quantized_input.zero_point_key])
            except (KeyError, ValueError) as error:
                raise ValueError(f"{self.model_path} needs quantization metadata for '{node.name}'") from error
            if not np.isfinite(scale) or scale <= 0 or not limits.min <= zero_point <= limits.max:
                raise ValueError(f"{self.model_path} has invalid input quantization parameters")
            self.input_quantization = node.name, scale, zero_point, limits.min, limits.max
        if (
            provider == NPU
            and precision in NPU_QUANTIZED_PRECISIONS
            and first.type in QUANTIZED_INPUT_DTYPES
            and not self.normalizes_input
            and (quantized_input is None or quantized_input.name != first.name)
        ):
            raise ValueError(f"NPU quantized input '{first.name}' in {self.model_path} requires a rule")

        self.input_shape = tuple(first.shape)
        if shape is not None:
            self.input_shape = tuple(
                actual if configured is None else configured
                for configured, actual in zip(shape, first.shape, strict=True)
            )
        batches = self.model_io.batches
        batch = first.shape[0] if first.shape else None
        self.batches: tuple[int, ...]
        if isinstance(batch, int):
            if batches is not None and set(batches) != {batch}:
                raise ValueError(f"Model {self.model_path} has batch size {batch}, rule declares {batches}")
            self.batches = (batch,)
        else:
            self.batches = (1,) if batches is None else tuple(sorted(set(batches), reverse=True))
        if not self.batches or self.batches[-1] < 1:
            raise ValueError(f"Model {self.model_path} requires at least one positive batch size")

        height = width = None
        if self.model_io.spatial_axes is not None:
            height_axis, width_axis = self.model_io.spatial_axes
            if height_axis == width_axis or any(
                axis <= 0 or axis >= len(self.input_shape) for axis in self.model_io.spatial_axes
            ):
                raise ValueError(f"Invalid spatial axes {self.model_io.spatial_axes} for model {self.model_path}")
            height = self.input_shape[height_axis]
            width = self.input_shape[width_axis]
        self.shapes = tuple(
            Shape(batch, height if isinstance(height, int) else None, width if isinstance(width, int) else None)
            for batch in self.batches
        )

    def for_shape(self, shape: Shape) -> "HybridSession":
        if shape.batch not in self.batches:
            raise ValueError(f"Batch size {shape.batch} is unsupported. Model accepts {self.batches}")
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
            if self.input_quantization is not None and node.name == self.input_quantization[0]:
                _, scale, zero_point, minimum, maximum = self.input_quantization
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
        batch = self.batches[-1]
        feed = {}
        for position, node in enumerate(self.inputs):
            shape = self.input_shape if position == 0 else node.shape
            dimensions = [
                dim if isinstance(dim, int) and dim > 0 else (batch if index == 0 else 1)
                for index, dim in enumerate(shape)
            ]
            feed[node.name] = np.zeros(dimensions, dtype=np.float32)
        self.run(None, feed)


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
