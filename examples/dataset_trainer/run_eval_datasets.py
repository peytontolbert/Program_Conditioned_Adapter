from __future__ import annotations

import os
import sys
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


@dataclass
class EvalPaths:
	adapters_dir: Path
	out_dir: Path
	state_path: Path


def _ensure_dirs(paths: EvalPaths) -> None:
	paths.adapters_dir.mkdir(parents=True, exist_ok=True)
	paths.out_dir.mkdir(parents=True, exist_ok=True)


def main() -> None:
	example_dir = Path(__file__).resolve().parent
	artifacts_root = example_dir / "datasets" / "hf_lora_mbpp"
	paths = EvalPaths(
		adapters_dir=artifacts_root / "lora_adapter",
		out_dir=artifacts_root / "outputs",
		state_path=artifacts_root / ".program_state.json",
	)
	_ensure_dirs(paths)

	# If not specified, prefer GPUs 0,1
	if not os.getenv("CUDA_VISIBLE_DEVICES"):
		os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

	model_id = os.getenv("LLAMA_MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct")
	adapter_path = (os.getenv("ADAPTER_PATH") or str(paths.adapters_dir)).strip()
	context_len = int(os.getenv("MAX_LEN", "256"))
	per_device_batch = int(os.getenv("BATCH_SIZE", "1"))
	grad_accum = int(os.getenv("GRAD_ACCUM_STEPS", "8"))
	logging_steps = int(os.getenv("LOG_STEPS", "25"))
	seed = int(os.getenv("SEED", "0"))
	use_qlora = os.getenv("USE_QLORA", "1") == "1"

	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)

	from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling  # type: ignore
	try:
		from peft import get_peft_model, prepare_model_for_kbit_training, PeftModel  # type: ignore
	except Exception as e:
		print(f"[eval] PEFT not available: {e}")
		print("Install 'peft' if you want to evaluate LoRA adapters.")
		PeftModel = None  # type: ignore

	tok = AutoTokenizer.from_pretrained(model_id)
	if tok.pad_token_id is None and tok.eos_token is not None:
		tok.pad_token = tok.eos_token
	pad_id = int(tok.pad_token_id or 0)

	print(f"[eval] loading base model {model_id}")
	model_kwargs: Dict[str, Any] = {}
	visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
	num_visible = len([v for v in visible.split(",") if v.strip()]) if visible else torch.cuda.device_count()
	if use_qlora:
		try:
			from transformers import BitsAndBytesConfig  # type: ignore
			bnb_config = BitsAndBytesConfig(
				load_in_4bit=True,
				bnb_4bit_quant_type="nf4",
				bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
			)
			model_kwargs["quantization_config"] = bnb_config
			model_kwargs["device_map"] = "auto" if num_visible > 1 else None
		except Exception as e:
			print(f"[eval] BitsAndBytes not available, evaluating in full precision: {e}")
			model_kwargs["device_map"] = None
			model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
	else:
		model_kwargs["device_map"] = "auto" if num_visible > 1 else None
		model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	base_model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
	try:
		base_model.config.use_cache = False
	except Exception:
		pass
	device_map_used = model_kwargs.get("device_map", None) is not None
	if not device_map_used:
		base_model = base_model.to(device)
	if use_qlora:
		try:
			base_model = prepare_model_for_kbit_training(base_model)  # type: ignore
		except Exception:
			pass
	base_model.eval()

	@torch.no_grad()
	def evaluate_model(model: Any, tokenized_ds: Any, pad_token_id: int) -> Dict[str, float]:
		loader = DataLoader(tokenized_ds, batch_size=per_device_batch, shuffle=False)
		total_loss = 0.0
		num_batches = 0
		for batch in loader:
			labels = batch.get("labels", None)
			if labels is None:
				# create labels equal to input_ids to do next-token prediction
				labels = batch["input_ids"].clone()
				batch["labels"] = labels
			# Move to device only when not using a sharded device_map
			if not device_map_used:
				for k, v in list(batch.items()):
					if torch.is_tensor(v):
						batch[k] = v.to(device)
			inp = {k: v for k, v in batch.items() if k != "labels"}
			outputs = model(**inp)
			logits = outputs.get("logits")
			vocab = logits.size(-1)
			shift_logits = logits[..., :-1, :].contiguous()
			shift_labels = batch["labels"][..., 1:].contiguous().to(shift_logits.device)
			shift_labels = shift_labels.masked_fill(shift_labels == int(pad_token_id), -100)
			loss = F.cross_entropy(
				shift_logits.view(-1, vocab),
				shift_labels.view(-1),
				ignore_index=-100,
			)
			total_loss += float(loss.item())
			num_batches += 1
		avg_loss = total_loss / max(1, num_batches)
		try:
			ppl = float(torch.exp(torch.tensor(avg_loss)).item())
		except Exception:
			ppl = float("inf")
		return {"loss": avg_loss, "perplexity": ppl}

	# Data util
	from datasets import Dataset as HFDataset  # type: ignore
	def make_dataset(texts: List[str]) -> Any:
		raw = HFDataset.from_dict({"text": texts})
		def _tok_fn(row: Dict[str, Any]) -> Dict[str, Any]:
			out = tok(row["text"], truncation=True, max_length=context_len, padding="max_length")
			return out
		return raw.map(_tok_fn, batched=False, remove_columns=["text"])

	# Collator
	collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

	# Resolve datasets one-by-one (sequential, full by default)
	datasets_cfg = os.getenv("DATASETS_CONFIG", "")
	train_new_only = False  # eval should not skip previously seen
	iter_program_texts = None
	try:
		from examples.scripts.datasets_loader import iter_program_texts as _ipt  # type: ignore
		iter_program_texts = _ipt
	except Exception:
		try:
			import importlib.util as _imputil  # type: ignore
			_loader_path = (example_dir.parent / "scripts" / "datasets_loader.py").resolve()
			_spec = _imputil.spec_from_file_location("datasets_loader", str(_loader_path))
			if _spec and _spec.loader:
				_mod = _imputil.module_from_spec(_spec)
				_spec.loader.exec_module(_mod)  # type: ignore
				iter_program_texts = getattr(_mod, "iter_program_texts", None)  # type: ignore
		except Exception:
			iter_program_texts = None
	if iter_program_texts is None:
		print("[eval] could not resolve datasets loader")
		sys.exit(2)

	results: Dict[str, Dict[str, Any]] = {}

	# Evaluate baseline first
	for texts, src_name in iter_program_texts(
		example_dir=str(example_dir),
		config_path=datasets_cfg or None,
		train_new_only=train_new_only,
		state_path=str(paths.state_path),
	):
		if not texts:
			continue
		ds = make_dataset(texts)
		ds = ds.with_format("torch")
		print(f"[eval] baseline on {src_name} ({len(texts)} samples)")
		metrics = evaluate_model(base_model, ds, pad_id)
		results[src_name] = results.get(src_name, {})
		results[src_name]["baseline"] = {
			"loss": float(metrics.get("loss", 0.0)),
			"perplexity": float(metrics.get("perplexity", 0.0)),
		}

	# Attach LoRA and evaluate finetuned
	model_ft = base_model
	if PeftModel is not None and adapter_path and Path(adapter_path).exists():
		print(f"[eval] loading adapter from {adapter_path}")
		model_ft = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=False)  # type: ignore
	else:
		print(f"[eval] adapter not found or PEFT missing; skipping finetuned eval: {adapter_path}")
	model_ft.eval()
	for texts, src_name in iter_program_texts(
		example_dir=str(example_dir),
		config_path=datasets_cfg or None,
		train_new_only=train_new_only,
		state_path=str(paths.state_path),
	):
		if not texts:
			continue
		ds = make_dataset(texts)
		ds = ds.with_format("torch")
		print(f"[eval] finetuned on {src_name} ({len(texts)} samples)")
		metrics = evaluate_model(model_ft, ds, pad_id)
		results[src_name] = results.get(src_name, {})
		results[src_name]["finetuned"] = {
			"loss": float(metrics.get("loss", 0.0)),
			"perplexity": float(metrics.get("perplexity", 0.0)),
		}

	# Save combined report
	report = {
		"model_id": model_id,
		"adapter_path": str(adapter_path),
		"results": results,
	}
	with open(paths.out_dir / "EvalComparison.json", "w", encoding="utf-8") as fh:
		fh.write(json.dumps({"schema_version": 1, "EvalComparison": report}, indent=2))
	print(str(paths.out_dir / "EvalComparison.json"))


if __name__ == "__main__":
	main()


