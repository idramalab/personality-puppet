"""
Usage:
	
	$ python vector_steering.py --vector_file_path "vectors/vectors_llama31-8B_Big5/llama31-8B_extraversion.safetensors" --model "llama31-8B" --input_file "input_files/sample_trait_bench.json" --model_layer_index 11 --coeff 1 --num_responses 1 --output_dir "output_steered" --device "cuda"

	Output: {output_dir}/{input file name}___steered___{timestamp}.{same ext} and {input file name}___steered-metadata___{timestamp}.json
"""


import os
import json
from pathlib import Path
import time

import click
import yaml
import numpy as np
import pandas as pd
from tqdm import trange

import torch
from activation_steer import ActivationSteerer
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

################################
# Model & Vector info
################################
MODEL_CONFIG = Path(__file__).resolve().parent / "model_config.yaml"
VECTOR_KEY = "layerwise_activations"

###############################################
# Generate steered responses (Core function)
###############################################
def generate_steered_response(model, tokenizer, prompts, vector, model_layer_index, coeff, batch_size, steering_type="response", generate_kwargs=None):
	
	tokenizer.padding_side = "left"
	if tokenizer.pad_token is None:
		tokenizer.pad_token = tokenizer.eos_token
		tokenizer.pad_token_id = tokenizer.eos_token_id
	
	outputs = []
	for i in trange(0, len(prompts), batch_size):
		batch = prompts[i:i+batch_size]
		tokenized_batch = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False)
		tokenized_batch = {k: v.to(model.device) for k, v in tokenized_batch.items()}
		
		# Call to steering hook
		with ActivationSteerer(model, vector[model_layer_index], coeff=coeff, layer_idx=model_layer_index, positions=steering_type):
			with torch.no_grad():
				output = model.generate(**tokenized_batch, use_cache=True, **(generate_kwargs or {}))

		prompt_len = tokenized_batch["input_ids"].shape[1]
		output = [tokenizer.decode(o[prompt_len:], skip_special_tokens=True) for o in output]
		outputs.extend(output)

	return outputs

###############################################
# Load and build prompts
###############################################
def duplicate_rows(df, n):
	"""Repeat each row `n` times (copies stay next to each other)."""
	if n <= 0:
		raise ValueError("The duplication factor must be a positive integer.")
	return df.loc[df.index.repeat(n)].reset_index(drop=True)

def load_prompts(input_file, prompt_column):
	"""Read prompts from a .json, .jsonl, .csv or .parquet file; returns a df with `user_prompt` (+ `system_prompt`, `user_prompt_id` if the file has them)."""
	path = Path(input_file)
	readers = {
		".json": pd.read_json,
		".jsonl": lambda f: pd.read_json(f, lines=True),
		".csv": pd.read_csv,
		".parquet": pd.read_parquet,
	}
	if path.suffix not in readers:
		raise ValueError(f"Unsupported input file type '{path.suffix}', use one of {list(readers)}")

	df = readers[path.suffix](path)
	if prompt_column not in df.columns:
		raise ValueError(f"Column '{prompt_column}' not found in {path}, available columns: {list(df.columns)}")

	out = pd.DataFrame({"user_prompt": df[prompt_column].tolist()})
	for col in ["system_prompt", "user_prompt_id"]:
		if col in df.columns:
			print(f"Using `{col}` column from {path}")
			out[col] = df[col].tolist()
	return out

def build_templated_prompts(tokenizer, user_prompt, system_prompt=None, chat_template_kwargs=None):
	"""Apply the chat template; adds a system turn only when system_prompt is a non-empty string."""
	messages = []
	if isinstance(system_prompt, str) and system_prompt:
		messages.append({"role": "system", "content": system_prompt})
	messages.append({"role": "user", "content": user_prompt})
	return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **(chat_template_kwargs or {}))

###############################################
# Load model config & vector
###############################################
def load_model_config(model):
	"""Read model_config.yaml and return the config dict of `model` (must be a key in the file)."""
	config = yaml.safe_load(MODEL_CONFIG.read_text(encoding="utf-8"))
	if model not in config:
		raise ValueError(f"--model '{model}' not found in {MODEL_CONFIG}, available: {list(config)}")
	return config[model]

def load_vector(vector_file_path, model):
	"""Load a .safetensors or .npy vector from get_vectors.py; for .safetensors, stop if its metadata `model` is not --model."""
	if vector_file_path.endswith(".npy"):
		print("Warning: .npy has no metadata, vector / model check skipped")
		return np.load(vector_file_path)
	with safe_open(vector_file_path, framework="numpy") as f:
		vector_model = f.metadata()["model"]
		if vector_model != model:
			raise ValueError(f"Vector was made for model '{vector_model}', but --model is '{model}'")
		return f.get_tensor(VECTOR_KEY)

def save_steered(df, input_file, output_dir, timestamp):
	"""Save df as `{input file name}___steered___{timestamp}` (same extension and format as the input file) in output_dir."""
	# Column order: these first (system_prompt only if present), then the rest
	first = ["system_prompt", "user_prompt", "templated_prompt", "model_layer_index", "coeff", "model", "model_response"]
	df = df[[c for c in first if c in df.columns] + [c for c in df.columns if c not in first]]

	path = Path(input_file)
	out_path = Path(output_dir) / f"{path.stem}___steered___{timestamp}{path.suffix}"
	writers = {
		".json": lambda f: df.to_json(f, orient="records"),
		".jsonl": lambda f: df.to_json(f, orient="records", lines=True),
		".csv": lambda f: df.to_csv(f, index=False),
		".parquet": lambda f: df.to_parquet(f, index=False),
	}
	writers[path.suffix](out_path)
	return out_path

######################
# Main
######################
@click.command()
@click.option('--vector_file_path', required=True, help='Vector file from get_vectors.py, e.g. vectors/vectors_llama31-8B_Big5/llama31-8B_agreeableness.safetensors')
@click.option('--input_file', required=True, help='Input file with the prompts (.json, .jsonl, .csv, .parquet).')
@click.option('--prompt_column', default="user_prompt", help='Column in --input_file that holds the user prompts.')
@click.option('--model', required=True, help='Model short name, same as the key in model_config.yaml and the vector file name, e.g. llama31-8B or qwen35-9B.')
@click.option('--num_responses', default=10, type=int, help='Number of responses to generate')
@click.option('--batch_size', default=64, type=int, help='Batch size for transformer generation')
@click.option('--device', default="cuda", help='Device')
@click.option('--coeff', default="", help='Steering coefficient.')
@click.option('--model_layer_index', default="", help='Transformer block index (0-indexed, row of the vector) to steer.')
@click.option('--output_dir', default="", help='Output directory for the steered file and its metadata.')
def main(vector_file_path, input_file, prompt_column, model, num_responses, batch_size, device, coeff, model_layer_index, output_dir):
	
	
	"""
	# Steps:
		1. Validate CLI arguments
		2. Input data-file and build prompt
		3. Load vector
		4. Load model
		5. Steer, generate and save responses
		6. Save metadata
	"""

	# Validate arguments
	if output_dir == "":
		raise ValueError("Provide output directory path, where to save results?")
	if coeff == "":
		raise ValueError("Pass a coefficient to steer with, e.g. --coeff 1")
	if model_layer_index == "":
		raise ValueError("Pass a layer index to steer, e.g. --model_layer_index 11")
	coeff = float(coeff)
	model_layer_index = int(model_layer_index)
	os.makedirs(output_dir, exist_ok=True)
	timestamp = int(time.time())  # UTC Unix timestamp (seconds)

	# Input file and build prompt
	model_config = load_model_config(model)
	hf_model_name = model_config["huggingface"]
	tokenizer = AutoTokenizer.from_pretrained(hf_model_name, device=device)
	pd_df = load_prompts(input_file, prompt_column)
	system_prompts = pd_df["system_prompt"] if "system_prompt" in pd_df.columns else [None] * len(pd_df)
	pd_df["templated_prompt"] = [build_templated_prompts(tokenizer, u, s, model_config["chat_template_kwargs"]) for u, s in zip(pd_df["user_prompt"], system_prompts)]

	# Sample responses: If more than one sample needs to be generated, then duplicate rows
	if num_responses > 1:
		pd_df = duplicate_rows(pd_df, n=num_responses)

	# Load steering vector
	svec = load_vector(vector_file_path, model)
	print(f"Loaded vector from {vector_file_path}, shape {svec.shape}")

	# Initialize models
	hf_model = AutoModelForCausalLM.from_pretrained(hf_model_name, device_map=device, dtype="auto")
	
	# Sampling params from model_config.yaml (skips any the installed transformers does not support)
	gen_config = GenerationConfig()
	generate_kwargs = {k: v for k, v in model_config["generate_kwargs"].items() if hasattr(gen_config, k)}
	skipped = set(model_config["generate_kwargs"]) - set(generate_kwargs)
	if skipped:
		print(f"Warning: skipped generate_kwargs not supported by this transformers version: {sorted(skipped)}")

	# Generate steered responses
	print(f"Steering model_layer_index {model_layer_index} with coeff {coeff}")
	pd_df["model_response"] = generate_steered_response(hf_model, tokenizer,
				pd_df["templated_prompt"].values.tolist(), vector=svec,
				model_layer_index=model_layer_index, coeff=coeff, batch_size=batch_size,
				steering_type="response", generate_kwargs=generate_kwargs)
	pd_df["model_layer_index"] = model_layer_index
	pd_df["coeff"] = coeff
	pd_df["model"] = model
	save_steered(pd_df, input_file, output_dir, timestamp)

	# Save metadata
	args = {
		"timestamp": timestamp,
		"vector_file_path": vector_file_path,
		"model": model,
		"hf_model_name": hf_model_name,
		"num_responses": num_responses,
		"batch_size": batch_size,
		"coeff": coeff,
		"model_layer_index": model_layer_index,
		"output_dir": output_dir,
	}
	args.update(generate_kwargs)
	args["chat_template_kwargs"] = model_config["chat_template_kwargs"]
	output_file = os.path.join(output_dir, f"{Path(input_file).stem}___steered-metadata___{timestamp}.json")
	with open(output_file, "w", encoding='utf-8') as f:
		json.dump(args, f, ensure_ascii=False)


if __name__ == '__main__':
	main()
