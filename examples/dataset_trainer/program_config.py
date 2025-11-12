from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ProgramContracts:
	require_citations: bool = False
	citations_per_paragraph: bool = False
	retrieval_policy: str = "sim:0.5,struct:0.5"
	retrieval_temp: float = 0.6


@dataclass(frozen=True)
class ProgramPaths:
	adapters_dir: Path
	out_dir: Path
	telemetry_path: Path
	program_state_path: Optional[Path] = None


@dataclass(frozen=True)
class ProgramConfig:
	program_id: str
	pg_backend: str
	paths: ProgramPaths
	contracts: ProgramContracts


def _detect_pg_backend(example_dir: Path) -> str:
	return "examples.scripts.dataset_graph:DatasetProgramGraph"


def load_program_config(root: str) -> ProgramConfig:
	root_path = Path(root).resolve()
	example_dir = Path(__file__).resolve().parent
	artifacts_root = example_dir / "artifacts" / "smoke_dataset_trainer"
	adapters_dir = artifacts_root
	out_dir = artifacts_root / "outputs"
	telemetry_path = out_dir / "structured_output.json"
	pg_backend = _detect_pg_backend(example_dir)
	program_id = root_path.name or "datasets"
	return ProgramConfig(
		program_id=program_id,
		pg_backend=pg_backend,
		paths=ProgramPaths(
			adapters_dir=adapters_dir,
			out_dir=out_dir,
			telemetry_path=telemetry_path,
			program_state_path=adapters_dir / ".program_state.json",
		),
		contracts=ProgramContracts(),
	)




