from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional
import pyarrow as pa
import pyarrow.parquet as pq
import uuid
import time
import os


@dataclass
class LoggerConfig:
    out_path: str
    sim_version: str


class ParquetLogger:
    def __init__(self, cfg: LoggerConfig) -> None:
        self.cfg = cfg
        self.episode_id: Optional[str] = None
        self._rows: list[Dict[str, Any]] = []
        os.makedirs(os.path.dirname(cfg.out_path), exist_ok=True)

    def start_episode(self, metadata: Dict[str, Any]) -> None:
        self.episode_id = uuid.uuid4().hex
        self.metadata = {"sim_version": self.cfg.sim_version, **metadata}

    def log_step(
        self,
        step: int,
        crop: str,
        room_id: str,
        timestamp: float,
        state_true: Dict[str, Any],
        state_meas: Dict[str, Any],
        action: Dict[str, Any],
        costs: Dict[str, Any],
        features: Dict[str, Any],
        rewards: Dict[str, Any],
        constraints: Dict[str, Any],
    ) -> None:
        assert self.episode_id is not None, "start_episode must be called first"
        self._rows.append(
            {
                "episode_id": self.episode_id,
                "step": step,
                "timestamp": timestamp,
                "crop": crop,
                "room_id": room_id,
                "state_true": state_true,
                "state_meas": state_meas,
                "action": action,
                "costs": costs,
                "features": features,
                "rewards": rewards,
                "constraints": constraints,
            }
        )

    def _flush(self) -> None:
        if not self._rows:
            return
        # Define schema with nested structs
        struct_fields = {
            "state_true": pa.struct({k: pa.float64() for k in self._rows[0]["state_true"].keys()}),
            "state_meas": pa.struct({k: pa.float64() for k in self._rows[0]["state_meas"].keys()}),
            "action": pa.struct({k: pa.float64() for k in self._rows[0]["action"].keys()}),
            "costs": pa.struct({k: pa.float64() for k in self._rows[0]["costs"].keys()}),
            "features": pa.struct({k: pa.float64() for k in self._rows[0]["features"].keys()}),
            "rewards": pa.struct({k: pa.float64() for k in self._rows[0]["rewards"].keys()}),
            "constraints": pa.struct({
                "violated": pa.bool_(),
                "count": pa.int32(),
            }),
        }

        arrays: Dict[str, Any] = {
            "episode_id": [row["episode_id"] for row in self._rows],
            "step": [row["step"] for row in self._rows],
            "timestamp": [row["timestamp"] for row in self._rows],
            "crop": [row["crop"] for row in self._rows],
            "room_id": [row["room_id"] for row in self._rows],
        }
        # Build nested structs
        for name in ["state_true", "state_meas", "action", "costs", "features", "rewards"]:
            content = [row[name] for row in self._rows]
            arrays[name] = pa.array(content, type=struct_fields[name])
        arrays["constraints"] = pa.array(
            [
                {"violated": r["constraints"].get("violated", False), "count": len(r["constraints"].get("which", []))}
                for r in self._rows
            ],
            type=struct_fields["constraints"],
        )

        table = pa.Table.from_pydict(arrays)
        # Append or write
        # Append or write new
        if os.path.exists(self.cfg.out_path):
            existing = pq.read_table(self.cfg.out_path)
            table = pa.concat_tables([existing, table])
        pq.write_table(table, self.cfg.out_path)
        self._rows.clear()

    def close_episode(self) -> None:
        self._flush()


