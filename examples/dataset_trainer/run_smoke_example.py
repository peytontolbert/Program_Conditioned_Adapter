from __future__ import annotations

import sys
import os
import json
from pathlib import Path
from typing import List, Dict, Any
import math
import random
import numpy as np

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
	cfg = load_program_config(str(ROOT))
	adapters_dir = cfg.paths.adapters_dir
	out_dir = cfg.paths.out_dir
	telemetry_json = cfg.paths.telemetry_path
	adapters_dir.mkdir(parents=True, exist_ok=True)
	out_dir.mkdir(parents=True, exist_ok=True)

	if str(repo_root) not in sys.path:
		sys.path.insert(0, str(repo_root))
	py_path = os.environ.get("PYTHONPATH") or ""
	os.environ["PYTHONPATH"] = f"{str(repo_root)}{(':' + py_path) if py_path else ''}"
	# Reproducibility
	seed = int(os.getenv("SEED", "0"))
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)

	# 1) Optional: Build ProgramGraph caches/adapters (kept for consistent manifest/state)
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
		"--program-state-path", str(cfg.paths.program_state_path),
		"--seed", "0",
		"--verbose",
	])
	if rc != 0:
		sys.exit(rc)

	# 2) Build a tokenized dataset: prefer MBPP if enabled, else synthetic
	from data.tokenizer import LocalLlamaTokenizer  # type: ignore
	# Use a local snapshot directory if available; otherwise fallback to a whitespace tokenizer
	snap_default = os.environ.get("LLAMA_SNAPSHOT_DIR", str(repo_root / "checkpoints" / "llama"))
	try:
		tok = LocalLlamaTokenizer(snap_default)
	except Exception:
		from data.tokenizer import WhitespaceTokenizer  # type: ignore
		tok = WhitespaceTokenizer()
	texts = []
	use_mbpp = os.getenv("USE_MBPP", "0") == "1"
	if use_mbpp:
		try:
			from examples.scripts.mbpp_loader import load_mbpp_texts  # type: ignore
			max_n = int(os.getenv("MBPP_MAX_N", "64"))
			mbpp_texts, total = load_mbpp_texts(max_n=max_n, split="train")
			if mbpp_texts:
				print(f"[mbpp] loaded {len(mbpp_texts)} / {total} samples")
				texts = mbpp_texts
		except Exception as e:
			print(f"[mbpp] failed to load via HF datasets: {e}")
	if not texts:
		texts = [
			"def add(x, y): return x + y",
			"class Foo:\n    def bar(self):\n        return 42",
			"for i in range(10): print(i)",
		]
	ds = SimpleLmDataset(tok, texts, max_len=128)

	# 3) Build a small model from our local stack and train for a few steps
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

	# DataLoader with batching and shuffling
	batch_size = int(os.getenv("BATCH_SIZE", "8"))
	dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

	steps = int(os.getenv("TRAIN_STEPS", "16"))
	grad_accum = int(os.getenv("GRAD_ACCUM_STEPS", "1"))
	warmup_ratio = float(os.getenv("WARMUP_RATIO", "0.1"))
	warmup_steps = int(os.getenv("WARMUP_STEPS", str(max(1, int(steps * warmup_ratio))))))
	min_lr_ratio = float(os.getenv("MIN_LR_RATIO", "0.1"))
	def _lr_lambda(current_step: int) -> float:
		if current_step < warmup_steps:
			return max(1e-6, float(current_step + 1) / float(max(1, warmup_steps)))
		progress = float(current_step - warmup_steps) / float(max(1, steps - warmup_steps))
		cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
		return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
	scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

	total_loss = 0.0
	print(f"[train] steps={steps}, dataset_size={len(ds)}, batch_size={batch_size}, grad_accum={grad_accum}, lr={lr}")
	def infinite_batches():
		while True:
			for batch in dl:
				yield {k: v.to(device) for k, v in batch.items()}
	batches = infinite_batches()
	for step in range(steps):
		opt.zero_grad(set_to_none=True)
		step_loss = 0.0
		for _ in range(max(1, grad_accum)):
			batch = next(batches)
			out = model(input_ids=batch["input_ids"], attention_mask=batch["attn_mask"], return_dict=True)
			logits = out["logits"]  # [B, T, V]
			vocab = logits.size(-1)
			# Shift logits and labels for next-token prediction
			logits_shifted = logits[..., :-1, :].contiguous()
			labels = batch["input_ids"][..., 1:].contiguous()
			# Mask pad tokens in labels
			labels = labels.masked_fill(labels == pad_id, -100)
			loss = loss_fn(
				logits_shifted.view(-1, vocab),
				labels.view(-1),
			) / float(max(1, grad_accum))
			loss.backward()
			step_loss += float(loss.detach().item())
		torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
		opt.step()
		scheduler.step()
		total_loss += step_loss
		if (step + 1) % max(1, int(os.getenv("LOG_EVERY", "50"))) == 0 or (step + 1) == steps:
			cur_lr = scheduler.get_last_lr()[0] if scheduler is not None else lr
			print(f"[train] step={step+1}/{steps} loss={step_loss:.4f} avg_loss={(total_loss/(step+1)):.4f} lr={cur_lr:.6g}")
	avg_loss = total_loss / max(1, steps)

	# 4) Save a checkpoint stub under adapters_dir and emit a training report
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



