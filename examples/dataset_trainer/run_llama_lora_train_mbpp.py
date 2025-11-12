from __future__ import annotations

import os
import sys
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

import torch
import torch.nn.functional as F

# Minimal dependencies: transformers + peft + datasets


@dataclass
class TrainPaths:
	adapters_dir: Path
	out_dir: Path


def _ensure_dirs(paths: TrainPaths) -> None:
	paths.adapters_dir.mkdir(parents=True, exist_ok=True)
	paths.out_dir.mkdir(parents=True, exist_ok=True)


def _load_mbpp_texts(max_n: int) -> List[str]:
	# Prefer direct HF datasets to avoid import path issues
	try:
		from datasets import load_dataset  # type: ignore
		ds = None
		for subset in ("sanitized", None):
			try:
				ds = load_dataset("mbpp", subset, split="train") if subset else load_dataset("mbpp", split="train")
				break
			except Exception:
				continue
		if ds is None:
			raise RuntimeError("mbpp dataset not available")
		texts: List[str] = []
		total = len(ds)
		for i in range(total):
			row = ds[i]
			prompt = str(row.get("prompt") or row.get("question") or row.get("text") or "").strip()
			code = str(row.get("code") or row.get("solution") or "").strip()
			combined = (prompt + "\n" + code).strip()
			if combined:
				texts.append(combined)
			if len(texts) >= int(max_n):
				break
		print(f"[mbpp] loaded {len(texts)} / {total} train samples")
		return texts
	except Exception as e:
		print(f"[mbpp] failed via datasets; using tiny fallback: {e}")
		return [
			"def add(x, y): return x + y",
			"class Foo:\n    def bar(self):\n        return 42",
			"for i in range(10): print(i)",
		]


def main() -> None:
	example_dir = Path(__file__).resolve()
	artifacts_root = example_dir / "datasets" / "hf_lora_mbpp"
	paths = TrainPaths(
		adapters_dir=artifacts_root / "lora_adapter",
		out_dir=artifacts_root / "outputs",
	)
	_ensure_dirs(paths)
	state_path = artifacts_root / ".program_state.json"

	# If not specified, prefer GPUs 0,1
	if not os.getenv("CUDA_VISIBLE_DEVICES"):
		os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

	model_id = os.getenv("LLAMA_MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct")
	max_n = int(os.getenv("MBPP_MAX_N", "120"))
	context_len = int(os.getenv("MAX_LEN", "256"))
	lr = float(os.getenv("LR", "5e-5"))
	num_epochs = float(os.getenv("EPOCHS", "1"))
	per_device_batch = int(os.getenv("BATCH_SIZE", "1"))
	grad_accum = int(os.getenv("GRAD_ACCUM_STEPS", "8"))
	warmup_ratio = float(os.getenv("WARMUP_RATIO", "0.1"))
	weight_decay = float(os.getenv("WEIGHT_DECAY", "0.01"))
	save_steps = int(os.getenv("SAVE_STEPS", "0"))
	logging_steps = int(os.getenv("LOG_STEPS", "25"))
	seed = int(os.getenv("SEED", "0"))
	use_qlora = os.getenv("USE_QLORA", "1") == "1"

	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)

	# Tokenizer/model
	from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments  # type: ignore
	try:
		from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel  # type: ignore
	except Exception as e:
		print(f"[lora] PEFT not available: {e}")
		print("Please install 'peft' to train adapters: pip install peft")
		sys.exit(2)

	tok = AutoTokenizer.from_pretrained(model_id)
	if tok.pad_token_id is None and tok.eos_token is not None:
		tok.pad_token = tok.eos_token
	pad_id = int(tok.pad_token_id or 0)

	print(f"[model] loading {model_id}")
	model_kwargs: Dict[str, Any] = {}
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
			# Prefer layer-wise sharding over DataParallel
			model_kwargs["device_map"] = "auto" if num_visible > 1 else None
		except Exception as e:
			print(f"[qlora] BitsAndBytes not available, falling back to full precision: {e}")
			model_kwargs["device_map"] = None
			model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
	else:
		# If multiple GPUs, shard with accelerate device_map
		model_kwargs["device_map"] = "auto" if num_visible > 1 else None
		model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

	model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
	# Disable cache when using gradient checkpointing
	try:
		model.config.use_cache = False
	except Exception:
		pass
	# Only move to single device when not using device_map auto
	if model_kwargs.get("device_map", None) is None:
		model = model.to(device)
	# Prepare for k-bit training (enables input grads, casts norms, etc.)
	if use_qlora:
		try:
			model = prepare_model_for_kbit_training(model)
		except Exception as e:
			print(f"[qlora] prepare_model_for_kbit_training failed: {e}")
	# Optional: gradient checkpointing for memory
	if hasattr(model, "gradient_checkpointing_enable"):
		try:
			model.gradient_checkpointing_enable()
		except Exception:
			pass

	# Attach LoRA to attention and MLP projections
	target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
	lora_r = int(os.getenv("LORA_R", "8"))
	lora_alpha = int(os.getenv("LORA_ALPHA", "16"))
	lora_dropout = float(os.getenv("LORA_DROPOUT", "0.05"))
	resume = os.getenv("RESUME", "0") == "1"
	adapter_override = os.getenv("ADAPTER_PATH", "").strip()
	loaded_adapter_path = None
	if adapter_override:
		loaded_adapter_path = adapter_override
	elif state_path.exists():
		try:
			prev_state = json.loads(state_path.read_text())
			loaded_adapter_path = str(prev_state.get("last_adapter_path") or "").strip() or None
		except Exception:
			loaded_adapter_path = None
	# If resume is requested but no adapter path is available, fall back to creating a new LoRA
	if resume and not loaded_adapter_path:
		resume = False
	if resume and loaded_adapter_path:
		try:
			model = PeftModel.from_pretrained(model, loaded_adapter_path, is_trainable=True)
			print(f"[resume] loaded adapter from {loaded_adapter_path}")
		except Exception as e:
			print(f"[resume] failed to load adapter at {loaded_adapter_path}: {e}")
			resume = False
	if not resume:
		lora_cfg = LoraConfig(
			r=lora_r,
			lora_alpha=lora_alpha,
			target_modules=target_modules,
			lora_dropout=lora_dropout,
			bias="none",
			task_type="CAUSAL_LM",
		)
		model = get_peft_model(model, lora_cfg)
	# Print trainable parameter summary without relying on PEFT helper
	try:
		trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
		total = sum(p.numel() for p in model.parameters())
		ratio = (float(trainable) / float(max(1, total))) * 100.0
		print(f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {ratio:.4f}")
	except Exception:
		pass

	# Trainer with custom loss that avoids passing labels to model forward
	from transformers import Trainer, TrainingArguments  # type: ignore
	class LossTrainer(Trainer):
		def __init__(self, pad_id: int, *args, **kwargs) -> None:
			super().__init__(*args, **kwargs)
			self._pad_id = int(pad_id)
		def compute_loss(self, model, inputs, return_outputs: bool = False, num_items_in_batch=None):
			labels = inputs.get("labels", None)
			if labels is None:
				return super().compute_loss(model, inputs, return_outputs=return_outputs)
			inp = {k: v for k, v in inputs.items() if k != "labels"}
			outputs = model(**inp)
			logits = outputs.get("logits")
			vocab = logits.size(-1)
			shift_logits = logits[..., :-1, :].contiguous()
			shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)
			shift_labels = shift_labels.masked_fill(shift_labels == int(self._pad_id), -100)
			loss = F.cross_entropy(
				shift_logits.view(-1, vocab),
				shift_labels.view(-1),
				ignore_index=-100,
			)
			return (loss, outputs) if return_outputs else loss

	# Build dataset(s) via configurable loader (local-first, then HF)
	datasets_cfg = os.getenv("DATASETS_CONFIG", "")
	sequential = os.getenv("SEQUENTIAL_TRAIN", "1") == "1"
	# In sequential mode, default to skipping datasets we've already trained
	train_new_only = os.getenv("TRAIN_NEW_ONLY", "1" if sequential else "0") == "1"
	loaded_names: List[str] = []
	total_samples = 0
	from datasets import Dataset as HFDataset  # type: ignore
	if sequential:
		iter_program_texts = None
		try:
			from examples.scripts.datasets_loader import iter_program_texts as _ipt  # type: ignore
			iter_program_texts = _ipt
		except Exception:
			# Fallback: import from file path to avoid relying on PYTHONPATH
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
		if iter_program_texts is not None:
			source_iter = iter_program_texts(
				example_dir=str(example_dir),
				config_path=datasets_cfg or None,
				train_new_only=train_new_only,
				state_path=str(state_path),
			)
			saw_any = False
			for ds_texts, src_name in source_iter:
				if not ds_texts:
					continue
				saw_any = True
				raw = HFDataset.from_dict({"text": ds_texts})
				def _tok_fn(row: Dict[str, Any]) -> Dict[str, Any]:
					out = tok(row["text"], truncation=True, max_length=context_len, padding="max_length")
					return out
				tokenized = raw.map(_tok_fn, batched=False, remove_columns=["text"])
				# LM data collator will create labels, and default ignore_index=-100
				collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)
				train_args = TrainingArguments(
					output_dir=str(paths.out_dir / "trainer"),
					per_device_train_batch_size=per_device_batch,
					gradient_accumulation_steps=grad_accum,
					learning_rate=lr,
					weight_decay=weight_decay,
					num_train_epochs=num_epochs,
					warmup_ratio=warmup_ratio,
					logging_steps=logging_steps,
					save_steps=save_steps,
					save_total_limit=1,
					report_to=[],
					seed=seed,
					bf16=torch.cuda.is_available(),
					fp16=False if torch.cuda.is_available() else False,
				)
				trainer = LossTrainer(
					pad_id=pad_id,
					model=model,
					args=train_args,
					train_dataset=tokenized,
					data_collator=collator,
				)
				print(f"[train] starting on {src_name} ({len(ds_texts)} samples)")
				_ = trainer.train()
				print(f"[train] done {src_name}")
				# Save LoRA adapter incrementally and update state
				paths.adapters_dir.mkdir(parents=True, exist_ok=True)
				model.save_pretrained(str(paths.adapters_dir))
				try:
					state = {}
					if state_path.exists():
						state = json.loads(state_path.read_text())
					state["last_adapter_path"] = str(paths.adapters_dir)
					seen = set(state.get("datasets_seen", []))
					seen.add(src_name)
					state["datasets_seen"] = sorted(list(seen))
					state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
				except Exception:
					pass
				loaded_names.append(src_name)
				total_samples += len(ds_texts)
			if not saw_any:
				# Fallback to MBPP when nothing configured/available
				ds_texts = _load_mbpp_texts(max_n=max_n)
				raw = HFDataset.from_dict({"text": ds_texts})
				def _tok_fn(row: Dict[str, Any]) -> Dict[str, Any]:
					out = tok(row["text"], truncation=True, max_length=context_len, padding="max_length")
					return out
				tokenized = raw.map(_tok_fn, batched=False, remove_columns=["text"])
		else:
			# Fall through to non-sequential path on missing iterator
			sequential = False
	if not sequential:
		try:
			from examples.scripts.datasets_loader import load_program_texts  # type: ignore
		except Exception:
			# Fallback: load loader directly from file path without altering sys.path
			import importlib.util as _imputil  # type: ignore
			_loader_path = (example_dir.parent / "scripts" / "datasets_loader.py").resolve()
			_spec = _imputil.spec_from_file_location("datasets_loader", str(_loader_path))
			if _spec and _spec.loader:
				_mod = _imputil.module_from_spec(_spec)
				_spec.loader.exec_module(_mod)  # type: ignore
				load_program_texts = getattr(_mod, "load_program_texts")  # type: ignore
			else:
				raise
		texts, loaded_names = load_program_texts(
			example_dir=str(example_dir),
			config_path=datasets_cfg or None,
			train_new_only=train_new_only,
			state_path=str(state_path),
		)
		if not texts:
			# Fallback to MBPP train only if config produced nothing
			texts = _load_mbpp_texts(max_n=max_n)
			loaded_names = ["mbpp:train"]
		raw = HFDataset.from_dict({"text": texts})
		def _tok_fn(row: Dict[str, Any]) -> Dict[str, Any]:
			out = tok(row["text"], truncation=True, max_length=context_len, padding="max_length")
			return out
		tokenized = raw.map(_tok_fn, batched=False, remove_columns=["text"])
		total_samples = len(texts)

	def _tok_fn(row: Dict[str, Any]) -> Dict[str, Any]:
		out = tok(row["text"], truncation=True, max_length=context_len, padding="max_length")
		return out

	if not sequential:
		# LM data collator will create labels, and default ignore_index=-100
		collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)
		# Training config
		train_args = TrainingArguments(
			output_dir=str(paths.out_dir / "trainer"),
			per_device_train_batch_size=per_device_batch,
			gradient_accumulation_steps=grad_accum,
			learning_rate=lr,
			weight_decay=weight_decay,
			num_train_epochs=num_epochs,
			warmup_ratio=warmup_ratio,
			logging_steps=logging_steps,
			save_steps=save_steps,
			save_total_limit=1,
			report_to=[],
			seed=seed,
			bf16=torch.cuda.is_available(),
			fp16=False if torch.cuda.is_available() else False,
		)
	
	if not sequential:
		trainer = LossTrainer(
			pad_id=pad_id,
			model=model,
			args=train_args,
			train_dataset=tokenized,
			data_collator=collator,
		)
		print("[train] starting")
		train_out = trainer.train()
		print("[train] done")
	else:
		train_out = type("obj", (), {"metrics": {}})()  # minimal placeholder

	# Save LoRA adapter
	paths.adapters_dir.mkdir(parents=True, exist_ok=True)
	model.save_pretrained(str(paths.adapters_dir))
	# Update program state for continuous training
	try:
		state = {}
		if state_path.exists():
			state = json.loads(state_path.read_text())
		state["last_adapter_path"] = str(paths.adapters_dir)
		seen = set(state.get("datasets_seen", []))
		seen.update(loaded_names or [])
		state["datasets_seen"] = sorted(list(seen))
		state["last_training"] = {
			"samples": total_samples,
			"epochs": num_epochs,
			"batch_size": per_device_batch,
			"grad_accum": grad_accum,
			"lr": lr,
			"max_len": context_len,
		}
		state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
		print(f"[state] updated {state_path}")
	except Exception as e:
		print(f"[state] failed to update program state: {e}")
	# Save report
	metrics = train_out.metrics if hasattr(train_out, "metrics") else {}
	report = {
		"model_id": model_id,
		"num_samples": total_samples,
		"epochs": num_epochs,
		"batch_size": per_device_batch,
		"grad_accum": grad_accum,
		"lr": lr,
		"warmup_ratio": warmup_ratio,
		"weight_decay": weight_decay,
		"lora": {
			"r": lora_r,
			"alpha": lora_alpha,
			"dropout": lora_dropout,
			"targets": target_modules,
		},
		"metrics": metrics,
		"adapter_path": str(paths.adapters_dir),
	}
	with open(paths.out_dir / "LoraTrainingReport.json", "w", encoding="utf-8") as fh:
		fh.write(json.dumps({"schema_version": 1, "LoraTrainingReport": report}, indent=2))
	print(str(paths.out_dir / "LoraTrainingReport.json"))


if __name__ == "__main__":
	main()


