import json
from math import prod
from typing import Any, NamedTuple

import httpx
import numpy as np
from fastapi import HTTPException, Request, Response
from immich_model.constants import FACE_DETECTION_SIZE
from numpy.typing import NDArray

from .. import main
from ..config import PreloadModelData, clean_name, settings
from ..custom_backend import GPU, NPU, ModelIO, Rule, backend_port
from ..schemas import (
    FaceRecognitionOptions,
    ModelIdentity,
    ModelInput,
    ModelTask,
    ModelTensor,
    ModelType,
    SessionNode,
    Shape,
)
from ..sessions.policy import runs
from .base import InferenceEntry
from .facial_recognition._ops import ALIGNED_SIZE
from .facial_recognition.recognition import FaceRecognizer
from .transforms import normalize


def normalize_ocr_input(value: ModelTensor) -> NDArray[Any]:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
    return ((value + np.float32(1)) * np.float32(0.5) - mean) / std


def normalize_face_embeddings(value: NDArray[np.float32]) -> NDArray[np.float32]:
    norm = np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-12)
    return np.asarray(value / norm, dtype=np.float32)


FACE_EMBEDDINGS_PATH = "/internal/face-embeddings"
CROP_SHAPE = (ALIGNED_SIZE, ALIGNED_SIZE, 3)
EMBEDDING_SIZE = 512
NCHW_SPATIAL_AXES = (2, 3)
RULES = {
    ("ViT-SO400M-16-SigLIP2-256__webli", "clip", "visual"): Rule(
        GPU, "fp16", model_io=ModelIO(spatial_axes=NCHW_SPATIAL_AXES)
    ),
    ("ViT-SO400M-16-SigLIP2-256__webli", "clip", "textual"): Rule(GPU, "fp16"),
    ("buffalo_l", "facial-recognition", "detection"): Rule(
        NPU,
        "bf16",
        model_io=ModelIO((1, 3, FACE_DETECTION_SIZE, FACE_DETECTION_SIZE), spatial_axes=NCHW_SPATIAL_AXES),
        provider_options={
            "config_file": json.dumps(
                {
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
            )
        },
    ),
    ("buffalo_l", "facial-recognition", "recognition"): Rule(
        GPU,
        "fp16",
        model_io=ModelIO(
            (1, 3, ALIGNED_SIZE, ALIGNED_SIZE), prepare_output=normalize_face_embeddings, spatial_axes=NCHW_SPATIAL_AXES
        ),
    ),
    ("PP-OCRv5_mobile", "ocr", "detection"): Rule(
        GPU,
        "fp16",
        model_io=ModelIO((1, 3, 544, 960), prepare_input=normalize_ocr_input, spatial_axes=NCHW_SPATIAL_AXES),
    ),
    ("PP-OCRv5_mobile", "ocr", "recognition"): Rule(
        GPU, "fp16", model_io=ModelIO((1, 3, 48, 320), spatial_axes=NCHW_SPATIAL_AXES)
    ),
}


def find_rule(name: str, task: str, kind: str) -> Rule | None:
    if not settings.legacy_models:
        return None
    return RULES.get((clean_name(name), task, kind))


def model_backend(name: str, identity: ModelIdentity) -> str:
    kind, task = identity
    rule = find_rule(name, task.value, kind.value)
    return rule.backend if rule is not None else "gpu"


def preload_for_backend(preload: PreloadModelData, backend: str) -> PreloadModelData:
    data = preload.model_dump()
    for task in ModelTask:
        stages = data.get(task.value.replace("-", "_"), {})
        for kind in ModelType:
            if (names := stages.get(kind.value)) is not None:
                selected = [name for name in main._names(names) if model_backend(name, (kind, task)) == backend]
                stages[kind.value] = ",".join(selected) if selected else None
    return PreloadModelData.model_validate(data)


def split_task_backend(entries: list[InferenceEntry[Any]]) -> str | None:
    face_backends = {
        entry.model.identity[0]: model_backend(entry.name, entry.model.identity)
        for entry in entries
        if entry.model.identity[1] == ModelTask.FACIAL_RECOGNITION
    }
    detector = face_backends.get(ModelType.DETECTION)
    recognizer = face_backends.get(ModelType.RECOGNITION)
    if detector is not None and recognizer is not None and detector != recognizer:
        return detector
    return None


class FaceNode(NamedTuple):
    name: str
    shape: tuple[int, ...]


class RemoteFaceSession:
    normalizes_input = True
    batches = (1,)
    shapes = (Shape(1, height=ALIGNED_SIZE, width=ALIGNED_SIZE),)

    def __init__(self, client: httpx.Client, backend: str, model_name: str) -> None:
        self.client = client
        self.backend = backend
        self.model_name = model_name

    def for_shape(self, shape: Shape) -> "RemoteFaceSession":
        if shape.batch != 1:
            raise ValueError("The face embedding model uses batch size one")
        return self

    def get_inputs(self) -> list[SessionNode]:
        return [FaceNode("crops", (1, *CROP_SHAPE))]

    def get_outputs(self) -> list[SessionNode]:
        return [FaceNode("embeddings", (1, EMBEDDING_SIZE))]

    def get_metadata(self) -> dict[str, str]:
        return {}

    def run(
        self, output_names: list[str] | None, input_feed: ModelInput, run_options: Any = None
    ) -> list[NDArray[np.float32]]:
        return [self.run_crops(input_feed["crops"])]

    def run_crops(self, crops: NDArray[Any]) -> NDArray[np.float32]:
        if crops.dtype != np.uint8 or crops.shape[1:] != CROP_SHAPE:
            raise ValueError("Expected aligned uint8 face crops")
        try:
            response = self.client.post(
                f"http://127.0.0.1:{backend_port(self.backend)}{FACE_EMBEDDINGS_PATH}",
                params={"modelName": self.model_name},
                content=crops.tobytes(),
                headers={"Content-Type": "application/octet-stream"},
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise HTTPException(502, f"The {self.backend.upper()} face embedding backend failed") from error
        if len(response.content) != len(crops) * EMBEDDING_SIZE * np.dtype(np.float32).itemsize:
            raise HTTPException(502, f"The {self.backend.upper()} face embedding backend returned an invalid result")
        return np.frombuffer(response.content, dtype=np.float32).reshape(len(crops), EMBEDDING_SIZE)

    def warm(self) -> None:
        self.run_crops(np.zeros((1, *CROP_SHAPE), dtype=np.uint8))


class RemoteFaceRecognizer(FaceRecognizer):
    def download(self) -> None:
        pass

    def _load(self) -> RemoteFaceSession:
        backend = model_backend(self.model_name, self.identity)
        return RemoteFaceSession(main.app.state.backend_client, backend, self.model_name)

    def _predict_batch(self, crops: NDArray[np.float32] | NDArray[np.uint8], sizes: list[int]) -> NDArray[np.float32]:
        assert isinstance(self.session, RemoteFaceSession)
        return self.session.run_crops(crops)


def adapt_entries(entries: list[InferenceEntry[Any]], backend: str) -> list[InferenceEntry[Any]]:
    if split_task_backend(entries) != backend:
        return entries
    return [
        InferenceEntry(RemoteFaceRecognizer, entry.name, entry.options) if entry.model is FaceRecognizer else entry
        for entry in entries
    ]


async def face_embeddings(request: Request) -> Response:
    name = request.query_params.get("modelName")
    if not name:
        raise HTTPException(422, "Expected a face recognition model name")
    try:
        entry = InferenceEntry(FaceRecognizer, name, FaceRecognitionOptions())
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if model_backend(entry.name, entry.model.identity) != request.app.state.backend_role:
        raise HTTPException(404, "Not Found")

    body = await request.body()
    if not body or len(body) % prod(CROP_SHAPE):
        raise HTTPException(422, "Expected aligned uint8 face crops")
    crops = np.frombuffer(body, dtype=np.uint8).reshape(-1, *CROP_SHAPE)
    model = await main.load(main.model_cache.get(entry, ttl=settings.model_ttl))
    assert isinstance(model, FaceRecognizer)
    sizes = runs(len(crops), model.session.batches)

    def embed() -> NDArray[np.float32]:
        inputs: NDArray[np.uint8] | NDArray[np.float32] = crops
        if not model.session.for_shape(Shape(sizes[0])).normalizes_input:
            inputs = normalize(crops.transpose(0, 3, 1, 2).astype(np.float32, order="C"), mean=127.5, std=127.5)
        return model._predict_batch(inputs, sizes)

    embeddings = await main.run(embed)
    return Response(embeddings.tobytes(), media_type="application/octet-stream")


async def handle_internal_request(path: str, request: Request) -> Response:
    if path == FACE_EMBEDDINGS_PATH:
        return await face_embeddings(request)
    raise HTTPException(404, "Not Found")
