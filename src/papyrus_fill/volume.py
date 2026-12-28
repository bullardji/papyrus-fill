"""Read local or hosted Zarr arrays in ZYX order, sampling at XYZ positions."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import struct
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import requests
from scipy import ndimage as ndi


class Volume:
    def __init__(self, url, cache, jobs=6):
        self.url = str(url).rstrip("/")
        if self.url.startswith("s3://"):
            bucket, key = self.url[5:].split("/", 1)
            self.url = f"https://{bucket}.s3.amazonaws.com/{key}"
        remote = urlsplit(self.url)
        if remote.scheme == "https" and (
            remote.username
            or remote.password
            or remote.query
            or remote.fragment
            or not remote.hostname
        ):
            raise ValueError(
                "Use an anonymous HTTPS array URL without credentials or query parameters"
            )
        if not isinstance(jobs, int) or not 1 <= jobs <= 32:
            raise ValueError("Use between 1 and 32 workers")
        self.cache = Path(cache) / hashlib.sha256(self.url.encode()).hexdigest()[:20]
        self.jobs = jobs
        self.local = threading.local()
        self.zero_fill = False
        self.missing = set()
        self._lock = threading.Lock()
        self.array = None
        self.compressor = None
        self.count = 0
        if self.url.startswith("https://"):
            self.cache.mkdir(parents=True, exist_ok=True)
            meta = self.cache / ".zarray"
            if not meta.exists():
                self._download(".zarray", meta)
            info = json.loads(meta.read_text())
            self.zero_fill = info.get("fill_value") == 0
            if info.get("compressor") and info["compressor"].get("id") == "blosc":
                from numcodecs import Blosc

                self.compressor = Blosc()
            if (
                info.get("zarr_format") != 2
                or (info.get("compressor") and self.compressor is None)
                or info.get("filters")
                or info.get("order") != "C"
                or info.get("dtype") != "|u1"
                or len(info.get("shape", [])) != 3
            ):
                raise ValueError(
                    "Remote input must be an uncompressed or Blosc Zarr v2 uint8 array. Use a local Zarr path for other encodings."
                )
            self.sep = info.get("dimension_separator", ".")
            if self.sep not in (".", "/"):
                raise ValueError("Unknown chunk separator")
            if len(info.get("chunks", [])) != 3 or any(
                type(q) is not int or q <= 0 or q > 2**31 - 1
                for q in [*info["shape"], *info["chunks"]]
            ):
                raise ValueError("Invalid Zarr shape or chunks")
            self.shape = np.array(info["shape"][::-1])
            self.size = np.array(info["chunks"][::-1])
        else:
            import zarr

            self.array = zarr.open_array(self.url, mode="r")
            if self.array.ndim != 3:
                raise ValueError(
                    "Pass an array inside a Zarr group, for example scan.zarr/0"
                )
            self.shape = np.array(self.array.shape[::-1])
            self.size = np.array(self.array.chunks[::-1])
        chunk_bytes = math.prod(map(int, self.size)) * (
            1 if self.array is None else self.array.dtype.itemsize
        )
        if chunk_bytes > 128 * 1024**2:
            raise ValueError("Chunks larger than 128 MiB are unsupported")
        self.tile = lru_cache(maxsize=max(4, min(64, (96 * 1024**2) // chunk_bytes)))(
            self._tile
        )

    def clear(self):
        self.tile.cache_clear()

    def _unpack(self, blob, expected):
        if self.compressor:
            if len(blob) < 16 or struct.unpack_from("<I", blob, 4)[0] != expected:
                raise OSError("Invalid Blosc chunk length")
            blob = self.compressor.decode(blob)
        if len(blob) != expected:
            raise OSError(f"Expected {expected} bytes, received {len(blob)}")
        return blob

    def _download(self, key, path, expected=None):
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
            self.local.s.trust_env = False
        limit = 2**20 if expected is None else expected + 2**20
        for attempt in range(4):
            try:
                with self.local.s.get(
                    self.url + "/" + key, timeout=(10, 45), stream=True
                ) as res:
                    if (
                        res.status_code == 404
                        and expected is not None
                        and self.zero_fill
                    ):
                        # Sparse Zarr v2 stores can omit chunks that are all fill.
                        # Report these explicitly. Never turn a timeout or a 403 into data.
                        with self._lock:
                            self.missing.add(path)
                        return
                    res.raise_for_status()
                    blob = bytearray()
                    for block in res.iter_content(131072):
                        blob.extend(block)
                        if len(blob) > limit:
                            raise OSError(f"Oversize response for {key}")
                if expected is not None:
                    self._unpack(blob, expected)
                else:
                    json.loads(blob)
                with tempfile.NamedTemporaryFile(dir=self.cache, delete=False) as f:
                    f.write(blob)
                Path(f.name).replace(path)
                with self._lock:
                    self.count += 1
                return
            except (
                OSError,
                requests.RequestException,
                ValueError,
                RuntimeError,
            ) as exc:
                response = getattr(exc, "response", None)
                if attempt == 3 or (
                    response is not None
                    and response.status_code in (400, 401, 403, 404)
                ):
                    raise
                time.sleep(0.4 * 2**attempt)

    def _path(self, c):
        name = "_".join(map(str, c))
        plain = self.cache / (name + ".raw")
        return (
            self.cache / (name + ".blosc")
            if self.compressor and not plain.exists()
            else plain
        )

    def _ensure(self, c):
        p = self._path(c)
        expected = int(self.size.prod())
        if p not in self.missing and (
            not p.exists() or (p.suffix == ".raw" and p.stat().st_size != expected)
        ):
            self._download(self.sep.join(map(str, c[::-1])), p, expected)

    def _tile(self, c):
        if self.array is None:
            self._ensure(c)
            p = self._path(c)
            if p in self.missing:
                return np.zeros(tuple(self.size), dtype="u1")
            if p.suffix == ".blosc":
                try:
                    decoded = self._unpack(p.read_bytes(), int(self.size.prod()))
                except (OSError, RuntimeError, ValueError) as exc:
                    raise OSError(
                        f"Corrupt cached chunk at {p}. Remove it and retry"
                    ) from exc
                a = np.frombuffer(decoded, "u1")
            else:
                a = np.fromfile(p, "u1")
            return a.reshape(tuple(self.size[::-1])).transpose(2, 1, 0)
        start = np.array(c) * self.size
        s = tuple(map(slice, start, start + self.size))
        return np.asarray(self.array[s[::-1]]).transpose(2, 1, 0)

    def bounds(self, lo, hi):
        if (lo < 0).any() or (hi >= self.shape).any():
            raise ValueError("Requested coordinates outside the CT volume")
        return itertools.product(
            *(range(a, b + 1) for a, b in zip(lo // self.size, hi // self.size))
        )

    def region(self, lo, hi):
        lo, hi = np.asarray(lo, dtype=int), np.asarray(hi, dtype=int)
        blocks = self.bounds(lo, hi)
        if (lo > hi).any() or math.prod(map(int, hi + 1 - lo)) > 192 * 1024**2:
            raise ValueError(
                "Invalid or too large sample block. Check mesh continuity and voxel units"
            )
        out = np.empty(
            hi + 1 - lo, np.uint8 if self.array is None else self.array.dtype
        )
        for c in blocks:
            p = np.array(c) * self.size
            a, b = np.maximum(lo, p), np.minimum(hi + 1, p + self.size)
            dst = tuple(map(slice, a - lo, b - lo))
            src = tuple(map(slice, a - p, b - p))
            out[dst] = self.tile(c)[src]
        return out

    def plans(self, p, n, steps, block=24, padding=0):
        cols = list(range(0, p.shape[1], block))
        for row_idx, i in enumerate(range(0, p.shape[0], block)):
            for j in (cols if row_idx % 2 == 0 else reversed(cols)):
                sl = np.s_[i : i + block, j : j + block]
                ends = (
                    p[sl][..., None, :]
                    + n[sl][..., None, :] * np.array([min(steps), max(steps)])[:, None]
                )
                lo = np.floor(ends.min(axis=(0, 1, 2)) - padding).astype(int)
                hi = np.ceil(ends.max(axis=(0, 1, 2)) + padding).astype(int)
                yield sl, lo, hi

    def prefetch(self, plans):
        if self.array is not None:
            return 0
        region = set()
        for _, lo, hi in plans:
            if math.prod(map(int, hi + 1 - lo)) > 192 * 1024**2:
                raise ValueError(
                    "Unexpected sampling span. Check mesh continuity and voxel units"
                )
            for c in self.bounds(lo, hi):
                region.add(c)
                if len(region) > 8192:
                    raise ValueError(
                        "Too many remote blocks. Choose a smaller gap or use a local array"
                    )
        todo = sorted(region)
        with ThreadPoolExecutor(self.jobs) as pool:
            list(pool.map(self._ensure, todo))
        return len(todo)

    def stack(self, p, n, steps, *, offsets=None, block=24, mask=None, out_dtype=np.float32):
        steps = np.array(steps, dtype=np.float32)
        pad = (
            max((np.abs(x).max() for x in offsets), default=0)
            if offsets is not None
            else 0
        )
        plans = list(self.plans(p, n, steps, block, pad))
        if mask is not None:
            plans = [item for item in plans if mask[item[0]].any()]
        self.prefetch(plans)
        dtype = np.dtype(out_dtype)
        result = np.zeros((*p.shape[:2], len(steps)), dtype=dtype)
        n_off = len(offsets) if offsets is not None else 1
        for sl, lo, hi in plans:
            data = self.region(lo, hi)
            rel = (p[sl] - lo).astype("f4")
            normal = n[sl].astype("f4")
            acc = np.zeros((*rel.shape[:2], len(steps)), dtype="f4")
            for delta in offsets if offsets is not None else [None]:
                center = rel + (delta[sl] if delta is not None else 0)
                coords = center[..., None, :] + normal[..., None, :] * steps[:, None]
                acc += ndi.map_coordinates(
                    data,
                    np.moveaxis(coords, -1, 0),
                    order=1,
                    mode="nearest",
                    output=np.float32,
                )
            if n_off > 1:
                acc /= n_off
            if dtype == np.uint8:
                if not np.isfinite(acc).all() or acc.min() < 0 or acc.max() > 255:
                    raise ValueError("Expected surface scores from 0 to 255")
                tile = np.rint(acc).astype("u1")
                if mask is not None:
                    tile[~mask[sl]] = 0
                result[sl] = tile
            else:
                if mask is not None:
                    acc[~mask[sl]] = 0
                result[sl] = acc
        return result
