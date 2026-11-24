"""Fit an SSCD post-processing artifact from an existing Qdrant collection."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
from backend.app.postprocess import DIMENSION, unit
from qdrant_client import QdrantClient

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "sscd_images_postprocess.npz"


@dataclass(frozen=True)
class Transform:
    mean: np.ndarray
    whitening: np.ndarray
    background_ids: np.ndarray
    center_background: np.ndarray
    whiten_background: np.ndarray

    @classmethod
    def fit(cls, vectors: np.ndarray, image_ids: np.ndarray) -> "Transform":
        if vectors.shape[0] <= DIMENSION:
            raise ValueError("full-dimensional PCA requires more than 512 samples")
        vectors = unit(vectors.astype(np.float64))
        mean = vectors.mean(axis=0)
        centered = vectors - mean
        covariance = (centered.T @ centered) / (len(centered) - 1)
        values, axes = np.linalg.eigh(covariance)
        if values[0] <= np.finfo(values.dtype).eps * values[-1]:
            raise ValueError("the background covariance is rank deficient")
        whitening = axes / np.sqrt(values)
        return cls(
            mean,
            whitening,
            image_ids,
            unit(centered).astype(np.float32),
            unit(centered @ whitening).astype(np.float32),
        )


def scan(client, source):
    offset = None
    while True:
        points, offset = client.scroll(
            source,
            limit=1024,
            offset=offset,
            with_payload=["model_id", "sha256"],
            with_vectors=True,
        )
        if points:
            yield points
        if offset is None:
            return


def fit(client, source, artifact, sample_size, expected):
    # Retain the lowest random priorities so each model gets a uniform sample.
    rng = np.random.default_rng(20261124)
    samples = {}
    count = 0
    for page in scan(client, source):
        grouped = defaultdict(list)
        for point in page:
            grouped[point.payload["model_id"]].append(point)
        for model_id, points in grouped.items():
            keys, vectors, ids = samples.get(
                model_id,
                (np.empty(0), np.empty((0, DIMENSION)), np.empty(0, dtype="U64")),
            )
            keys = np.concatenate((keys, rng.random(len(points))))
            vectors = np.concatenate((vectors, np.asarray([p.vector for p in points])))
            ids = np.concatenate((ids, [p.payload["sha256"] for p in points]))
            keep = (
                np.argpartition(keys, sample_size - 1)[:sample_size]
                if len(keys) > sample_size
                else slice(None)
            )
            samples[model_id] = (keys[keep], vectors[keep], ids[keep])
        count += len(page)
        if count % 20480 == 0:
            print(f"Scanned {count:,} vectors for fitting", flush=True)
    if count != expected or client.count(source, exact=True).count != expected:
        raise ValueError("source count changed during fitting")
    run_id = uuid4().hex
    transforms = {
        model_id: Transform.fit(vectors, ids)
        for model_id, (_, vectors, ids) in samples.items()
    }
    arrays = {
        f"{index}_{name}": getattr(transform, name)
        for index, transform in enumerate(transforms.values())
        for name in Transform.__annotations__
    }
    artifact.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=artifact.parent, suffix=".partial") as handle:
        np.savez(
            handle, source=source, run_id=run_id, models=list(transforms), **arrays
        )
        handle.flush()
        # Publish atomically and preserve any artifact created by a concurrent run.
        artifact.hardlink_to(handle.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:6333")
    parser.add_argument("--grpc-port", type=int)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sample-size", type=int, default=20000)
    args = parser.parse_args()
    if args.sample_size <= DIMENSION:
        parser.error("--sample-size must exceed 512")
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a new --output path")

    client = QdrantClient(
        url=args.url,
        grpc_port=args.grpc_port or 6334,
        prefer_grpc=args.grpc_port is not None,
        timeout=90,
    )
    try:
        expected = client.count(args.source, exact=True).count
        if expected == 0:
            parser.error("source collection is empty")
        fit(client, args.source, args.output, args.sample_size, expected)
    finally:
        client.close()
    print(args.output)


if __name__ == "__main__":
    main()
