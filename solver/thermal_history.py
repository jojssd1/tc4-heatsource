"""Chunked, cell-centered thermal history export for sequential FEA mapping."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


class ThermalHistoryWriter:
    def __init__(
        self,
        path: str | Path,
        shape: tuple[int, int, int],
        spacing_m: tuple[float, float, float],
        metadata: dict[str, Any],
    ):
        self.path = Path(path)
        self.shape = tuple(int(v) for v in shape)
        if len(self.shape) != 3 or any(v < 1 for v in self.shape):
            raise ValueError("shape must contain three positive cell counts")
        spacing_m = tuple(float(v) for v in spacing_m)
        if len(spacing_m) != 3 or any(not np.isfinite(v) or v <= 0.0 for v in spacing_m):
            raise ValueError("spacing_m must contain three finite positive values")
        self.last_time_s = -np.inf
        self.file = h5py.File(self.path, "x")
        self._closed = False
        nx, ny, nz = self.shape
        dx, dy, dz = spacing_m
        self.file.attrs["format"] = "eq_heat_meltpool_thermal_history_v1"
        # A history is only consumable by FEA after the producer marks it complete.
        # This prevents a solver failure after a few frames from being mistaken for
        # a valid thermal load.
        self.file.attrs["status"] = "in_progress"
        self.file.attrs["valid"] = False
        self.file.attrs["field_location"] = "cell_centered"
        self.file.attrs["axis_order"] = "time,x,y,z"
        self.file.attrs["length_unit"] = "m"
        self.file.attrs["temperature_unit"] = "K"
        self.file.attrs["time_unit"] = "s"
        self.file.attrs["grid_resolution_cells_xyz"] = self.shape
        self.file.attrs["cell_size_m_xyz"] = spacing_m
        self.file.attrs["grid_bounds_lo_m_xyz"] = (0.0, 0.0, 0.0)
        self.file.attrs["grid_bounds_hi_m_xyz"] = (nx * dx, ny * dy, nz * dz)
        self.file.attrs["y_domain"] = "symmetry_half_domain_y_ge_0"
        self.file.attrs["z_orientation"] = "index_0_bottom_to_index_nz_minus_1_top_surface"
        self.file.attrs["metadata_json"] = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
        self.file.create_dataset("x_cell_center_m", data=(np.arange(nx) + 0.5) * dx)
        self.file.create_dataset("y_cell_center_m", data=(np.arange(ny) + 0.5) * dy)
        self.file.create_dataset("z_cell_center_m", data=(np.arange(nz) + 0.5) * dz)
        self.times = self.file.create_dataset("time_s", shape=(0,), maxshape=(None,), dtype=np.float64)
        self.temperatures = self.file.create_dataset(
            "temperature_K",
            shape=(0, nx, ny, nz),
            maxshape=(None, nx, ny, nz),
            chunks=(1, nx, min(ny, 8), nz),
            dtype=np.float32,
            compression="gzip",
            compression_opts=1,
            shuffle=True,
        )

    def write_frame(self, time_s: float, temperature_K: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("thermal history writer is closed")
        field = np.asarray(temperature_K)
        if field.shape != self.shape:
            raise ValueError(f"temperature frame has shape {field.shape}, expected {self.shape}")
        if not np.isfinite(time_s) or time_s <= self.last_time_s:
            raise ValueError("thermal history timestamps must be finite and strictly increasing")
        if not np.all(np.isfinite(field)):
            raise ValueError("temperature frame contains non-finite values")
        index = self.times.shape[0]
        self.times.resize((index + 1,))
        self.temperatures.resize((index + 1, *self.shape))
        self.times[index] = time_s
        self.temperatures[index] = field.astype(np.float32, copy=False)
        self.last_time_s = float(time_s)

    def mark_complete(self) -> None:
        """Mark the stream as valid after the producer finishes successfully."""
        if self._closed:
            raise RuntimeError("cannot mark a closed thermal history complete")
        self.file.attrs["status"] = "complete"
        self.file.attrs["valid"] = True
        self.file.flush()

    def mark_aborted(self, reason: str) -> None:
        """Mark a partially written stream as invalid while preserving diagnostics."""
        if self._closed:
            return
        self.file.attrs["status"] = "aborted"
        self.file.attrs["valid"] = False
        self.file.attrs["abort_reason"] = str(reason)
        self.file.flush()

    def close(self) -> None:
        if not self._closed and self.file:
            self.file.flush()
            self.file.close()
            self._closed = True

    def __enter__(self) -> "ThermalHistoryWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # An explicit abort must remain aborted when the context exits
        # normally after the producer has handled its own failure.
        status = self.file.attrs.get("status", "in_progress") if not self._closed else "closed"
        if exc_type is None and status == "in_progress":
            self.mark_complete()
        elif exc_type is not None:
            self.mark_aborted(f"{exc_type.__name__}: {exc}")
        self.close()
