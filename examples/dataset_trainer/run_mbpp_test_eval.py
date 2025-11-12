from __future__ import annotations

import sys
import os
import json
from pathlib import Path
from typing import List, Dict

import torch
from torch.utils.data import Dataset

ROOT = EX_DIR
try:
	from .program_config import load_program_config  # type: ignore  # noqa: E402
except Exception:
	from program_config import load_program_config  # type: ignore  # noqa: E402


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
		pad_id = int(getattr(self.tok, "pad_token_id", 0) or 0)
		seq = ids + [pad_id] * max(0, self.max_len - len(ids))
		input_ids = torch.tensor(seq[: self.max_len], dtype=torch.long)
		attn = (input_ids != pad_id).to(torch.long)
		return {"input_ids": input_ids.unsqueeze(0), "attn_mask": attn.unsqueeze(0)}


def main() -> None:
	# Prefer evaluating the "complete" run by default
	example_dir = Path(__file__).resolve().parent
	artifacts_root = example_dir / "artifacts" / "complete_dataset_trainer"
	if not artifacts_root.exists():
		# Fallback to smoke artifacts if complete doesn't exist
		artifacts_root = example_dir / "artifacts" / "smoke_dataset_trainer"
	adapters_dir = artifacts_root
	out_dir = artifacts_root / "outputs"
	ckpt_path = adapters_dir / "trained_ckpt" / "model.pt"
	out_dir.mkdir(parents=True, exist_ok=True)
	eval_random = os.getenv("EVAL_RANDOM", "0") == "1"
	eval_model = os.getenv("EVAL_MODEL", "local")  # "local" (toy LM) or "llama_hf"

	if str(repo_root) not in sys.path:
		sys.path.insert(0, str(repo_root))
	py_path = os.environ.get("PYTHONPATH") or ""
	os.environ["PYTHONPATH"] = f"{str(repo_root)}{(':' + py_path) if py_path else ''}"

	# Tokenizer(s)
	if eval_model == "llama_hf":
		# Hugging Face Llama tokenizer for baseline (no adapters)
		try:
			from transformers import AutoTokenizer  # type: ignore
			hf_tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
			# Ensure pad token is set for batching; use eos as pad
			if hf_tok.pad_token_id is None and hf_tok.eos_token_id is not None:
				hf_tok.pad_token = hf_tok.eos_token
		except Exception as e:
			print(f"[eval] Failed to load HF tokenizer: {e}")
			return
	else:
		from data.tokenizer import LocalLlamaTokenizer  # type: ignore
		try:
			snap_default = os.environ.get("LLAMA_SNAPSHOT_DIR", str(repo_root / "checkpoints" / "llama"))
			tok = LocalLlamaTokenizer(snap_default)
		except Exception:
			from data.tokenizer import WhitespaceTokenizer  # type: ignore
			tok = WhitespaceTokenizer()

	# Load MBPP test split
	texts: List[str] = []
	total = 0
	try:
		from examples.scripts.mbpp_loader import load_mbpp_texts  # type: ignore
		texts, total = load_mbpp_texts(max_n=1_000_000, split="test")
		print(f"[mbpp:test] loaded {len(texts)} / {total} samples")
	except Exception as e:
		print(f"[mbpp:test] failed to load via HF datasets: {e}")
	if not texts:
		print("[eval] No test texts available; exiting with empty report.")
		report = {
			"split": "test",
			"avg_loss": None,
			"ppl": None,
			"samples": 0,
			"device": "cpu",
			"ckpt_path": str(ckpt_path),
		}
		out_path = out_dir / "MBPPEvalTestReport.json"
		with open(out_path, "w", encoding="utf-8") as fh:
			fh.write(json.dumps({"schema_version": 1, "EvalReport": report}, indent=2))
		print(str(out_path))
		return

	# Build dataset or leave as raw texts depending on eval model
	if eval_model == "llama_hf":
		ds = None  # we will use hf_tok directly on texts per-sample
	else:
		ds = SimpleLmDataset(tok, texts, max_len=128)

	# Model selection
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	if eval_model == "llama_hf":
		try:
			from transformers import AutoModelForCausalLM  # type: ignore
			hf_model = AutoModelForCausalLM.from_pretrained(
				"meta-llama/Llama-3.1-8B-Instruct",
				device_map="auto" if torch.cuda.is_available() else None,
				torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
			)
			# Optional: load PEFT/LoRA adapter when provided
			adapter_path = os.getenv("ADAPTER_PATH", "").strip()
			if adapter_path:
				try:
					from peft import PeftModel  # type: ignore
					hf_model = PeftModel.from_pretrained(hf_model, adapter_path)
					print(f"[eval] loaded adapter from {adapter_path}")
				except Exception as e:
					print(f"[eval] Failed to load adapter at {adapter_path}: {e}")
			hf_model.eval()
		except Exception as e:
			print(f"[eval] Failed to load HF model: {e}")
			return
	else:
		# Local tiny LM (trained vs random)
		from specs.config import ModelConfig  # type: ignore
		from model.factory import build_causal_lm  # type: ignore
		cfg_m = ModelConfig(
			d_model=256, n_heads=8, n_layers=2, d_ff=1024, vocab_size=int(getattr(tok, "vocab_size", 32000) or 32000),
			dtype="float32", kv_cache_paged=False, attn_impl="eager",
		)
		model = build_causal_lm(cfg_m, block="llama", compress=None)
		model = model.to(device)
		if eval_random:
			print("[eval] EVAL_RANDOM=1 set, skipping checkpoint load (random-initialized model).")
		else:
			if ckpt_path.exists():
				state = torch.load(ckpt_path, map_location=device)
				model.load_state_dict(state, strict=False)
			else:
				print(f"[eval] Warning: checkpoint not found at {ckpt_path}, evaluating random-initialized model.")
		model.eval()

	# Evaluate
	# Use pad-aware loss
	if eval_model == "llama_hf":
		pad_id = int(getattr(hf_tok, "pad_token_id", 0) or 0)
	else:
		pad_id = int(getattr(tok, "pad_token_id", 0) or 0)
	loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
	total_loss = 0.0
	num = 0
	with torch.no_grad():
		if eval_model == "llama_hf":
			max_len = 128
			for t in texts:
				enc = hf_tok(t, return_tensors="pt", truncation=True, max_length=max_len, padding="max_length")
				input_ids = enc["input_ids"].to(device if torch.cuda.is_available() else "cpu")
				attn_mask = enc["attention_mask"].to(device if torch.cuda.is_available() else "cpu")
				out = hf_model(input_ids=input_ids, attention_mask=attn_mask, return_dict=True)
				logits = out["logits"]
				vocab = logits.size(-1)
				labels = input_ids[..., 1:].contiguous()
				labels = labels.masked_fill(labels == pad_id, -100)
				loss = loss_fn(
					logits[..., :-1, :].contiguous().view(-1, vocab),
					labels.view(-1),
				)
				total_loss += float(loss.detach().item())
				num += 1
		else:
			for i in range(len(ds)):
				batch = ds[i]
				batch = {k: v.to(device) for k, v in batch.items()}
				out = model(input_ids=batch["input_ids"], attention_mask=batch["attn_mask"], return_dict=True)
				logits = out["logits"]  # [B, T, V]
				vocab = logits.size(-1)
				labels = batch["input_ids"][..., 1:].contiguous()
				labels = labels.masked_fill(labels == pad_id, -100)
				loss = loss_fn(
					logits[..., :-1, :].contiguous().view(-1, vocab),
					labels.view(-1),
				)
				total_loss += float(loss.detach().item())
				num += 1
	avg_loss = total_loss / max(1, num)
	try:
		import math
		ppl = float(math.exp(avg_loss))
	except Exception:
		ppl = None

	report = {
		"split": "test",
		"avg_loss": avg_loss,
		"ppl": ppl,
		"samples": num,
		"device": str(device),
		"ckpt_path": str(ckpt_path),
	}
	if eval_model == "llama_hf":
		out_filename = "MBPPEvalTestReport.llama.json"
	else:
		out_filename = "MBPPEvalTestReport.random.json" if eval_random else "MBPPEvalTestReport.json"
	out_path = out_dir / out_filename
	with open(out_path, "w", encoding="utf-8") as fh:
		fh.write(json.dumps({"schema_version": 1, "EvalReport": report}, indent=2))
	print(str(out_path))


if __name__ == "__main__":
	main()


