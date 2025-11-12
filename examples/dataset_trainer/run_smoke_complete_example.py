from __future__ import annotations

import sys
import os
import json
from pathlib import Path
from typing import List, Dict

import torch
from torch.utils.data import Dataset, DataLoader

ROOT = EX_DIR
PG_BACKEND = "examples.scripts.dataset_graph:DatasetProgramGraph"
try:
	from .program_config import load_program_config  # type: ignore  # noqa: E402
except Exception:
	from program_config import load_program_config  # type: ignore  # noqa: E402


def _run(cmd: List[str]) -> int:
	print("[run]", " ".join(cmd))
	return os.system(" ".join(cmd))


class SimpleLmDataset(Dataset):
	def __init__(self, tokenizer, texts: List[str], max_len: int = 128) -> None:
		self.tok = tokenizer
		self.max_len = int(max_len)
		self.samples: List[List[int]] = []
		for t in texts:
			ids = [int(i) for i in self.tok.encode(t)]
			self.samples.append(ids[: self.max_len])

	def __len__(self) -> int:
		return len(self.samples)

	def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
		ids = self.samples[idx]
		# pad left simple
		pad_id = int(getattr(self.tok, "pad_token_id", 0) or 0)
		seq = ids + [pad_id] * max(0, self.max_len - len(ids))
		input_ids = torch.tensor(seq[: self.max_len], dtype=torch.long)
		attn = (input_ids != pad_id).to(torch.long)
		return {"input_ids": input_ids, "attn_mask": attn}


def main() -> None:
	# Load the base config (for program id/backend), but use a separate artifacts dir
	_ = load_program_config(str(ROOT))
	example_dir = Path(__file__).resolve().parent
	artifacts_root = example_dir / "artifacts" / "complete_dataset_trainer"
	adapters_dir = artifacts_root
	out_dir = artifacts_root / "outputs"
	program_state_path = adapters_dir / ".program_state.json"
	adapters_dir.mkdir(parents=True, exist_ok=True)
	out_dir.mkdir(parents=True, exist_ok=True)

	if str(repo_root) not in sys.path:
		sys.path.insert(0, str(repo_root))
	py_path = os.environ.get("PYTHONPATH") or ""
	os.environ["PYTHONPATH"] = f"{str(repo_root)}{(':' + py_path) if py_path else ''}"

	# 1) Build ProgramGraph caches/adapters
	rc = _run([
		sys.executable,
		str(EX_DIR / "build.py"),
		"--sources", str(ROOT),
		"--model", "meta-llama/Llama-3.1-8B-Instruct",
		"--adapters-dir", str(adapters_dir),
		"--embed-dim", "256",
		"--include-text",
		"--text-max-bytes", "20000",
		"--pg-backend", PG_BACKEND,
		"--graph-prop-hops", "2",
		"--graph-prop-damp", "0.85",
		"--init-program-state",
		"--program-state-path", str(program_state_path),
		"--seed", "0",
		"--verbose",
	])
	if rc != 0:
		sys.exit(rc)

	# 2) Build a tokenized dataset: always use full MBPP train split when available
	from data.tokenizer import LocalLlamaTokenizer  # type: ignore
	# Use a local snapshot directory if available; otherwise fallback to a whitespace tokenizer
	snap_default = os.environ.get("LLAMA_SNAPSHOT_DIR", str(repo_root / "checkpoints" / "llama"))
	try:
		tok = LocalLlamaTokenizer(snap_default)
	except Exception:
		from data.tokenizer import WhitespaceTokenizer  # type: ignore
		tok = WhitespaceTokenizer()
	texts: List[str] = []
	total = 0
	try:
		from examples.scripts.mbpp_loader import load_mbpp_texts_all_splits  # type: ignore
		# Large cap to force "all" samples across all splits
		mbpp_texts, total = load_mbpp_texts_all_splits(max_n=1_000_000_000)
		if mbpp_texts:
			print(f"[mbpp] loaded {len(mbpp_texts)} / {total} samples (all splits)")
			texts = mbpp_texts
	except Exception as e:
		print(f"[mbpp] failed to load via HF datasets: {e}")
	if not texts:
		# Fallback tiny dataset
		texts = [
			"def add(x, y): return x + y",
			"class Foo:\n    def bar(self):\n        return 42",
			"for i in range(10): print(i)",
		]
	ds = SimpleLmDataset(tok, texts, max_len=128)

	# 3) Build a small model from our local stack and train for exactly one pass over ds
	from specs.config import ModelConfig  # type: ignore
	from model.factory import build_causal_lm  # type: ignore

	cfg_m = ModelConfig(
		d_model=256, n_heads=8, n_layers=2, d_ff=1024, vocab_size=int(getattr(tok, "vocab_size", 32000) or 32000),
		dtype="float32", kv_cache_paged=False, attn_impl="eager",
	)
	model = build_causal_lm(cfg_m, block="llama", compress=None)
	model.train()
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model = model.to(device)

	lr = float(os.getenv("LR", "1e-4"))
	opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
	# Ignore padding in loss
	pad_id = int(getattr(tok, "pad_token_id", 0) or 0)
	loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)

	# DataLoader epoch training
	batch_size = int(os.getenv("BATCH_SIZE", "8"))
	dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

	total_loss = 0.0
	steps = 0
	epochs = int(os.getenv("EPOCHS", "1"))
	print(f"[train] epochs={epochs}, dataset_size={len(ds)}, batch_size={batch_size}")
	for _ in range(epochs):
		for batch in dl:
			steps += 1
			opt.zero_grad(set_to_none=True)
			batch = {k: v.to(device) for k, v in batch.items()}
			out = model(input_ids=batch["input_ids"], attention_mask=batch["attn_mask"], return_dict=True)
			logits = out["logits"]  # [B, T, V]
			vocab = logits.size(-1)
			# Shift and mask labels
			logits_shifted = logits[..., :-1, :].contiguous()
			labels = batch["input_ids"][..., 1:].contiguous()
			labels = labels.masked_fill(labels == pad_id, -100)
			loss = loss_fn(
				logits_shifted.view(-1, vocab),
				labels.view(-1),
			)
			loss.backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
			opt.step()
			total_loss += float(loss.detach().item())
	avg_loss = total_loss / max(1, steps)

	# 4) Save a checkpoint under adapters_dir and emit a training report
	ckpt_dir = adapters_dir / "trained_ckpt"
	ckpt_dir.mkdir(parents=True, exist_ok=True)
	torch.save(model.state_dict(), ckpt_dir / "model.pt")
	report = {
		"avg_loss": avg_loss,
		"steps": steps,
		"device": str(device),
		"ckpt_path": str(ckpt_dir / "model.pt"),
	}
	out_path = out_dir / "DatasetTrainerReport.json"
	out_dir.mkdir(parents=True, exist_ok=True)
	with open(out_path, "w", encoding="utf-8") as fh:
		fh.write(json.dumps({"schema_version": 1, "DatasetTrainerReport": report}, indent=2))
	print(str(out_path))
	sys.exit(0)


if __name__ == "__main__":
	main()


