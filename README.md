# Personality-Puppet

Code for the paper **Revealing Personality-trait based AI Companions to be Puppets of Alignment** (Patel, Zheng, Dekker, Boubin, Chen, Doyle, Kang, Tulk Jesso, Yang, Zhang, Blackburn; Binghamton University). The paper is included in this repo: [`puppet_paper.pdf`](puppet_paper.pdf).

We study whether LLMs can express and suppress personality traits from two psychological frameworks, the Big 5 and the Dark Triad, and how steering with a prompt compares to steering with an extracted trait vector.

- **Hugging Face (dataset and vectors):** Coming soon
- **Code (this repo):** https://github.com/idramalab/personality-puppet

This repo lets you:

1. download the trait vectors (`get_vectors.py`),
2. download the dataset of default, prompt-steered and vector-steered responses (`get_dataset.py`),
3. steer a model with a trait vector and generate responses for your own prompts (`vector_steering.py`).

## Models and traits

| Short name | Hugging Face model |
|---|---|
| `llama31-8B` | `meta-llama/Llama-3.1-8B-Instruct` |
| `qwen35-9B` | `Qwen/Qwen3.5-9B` |

| Family | Traits |
|---|---|
| `Big5` | agreeableness, conscientiousness, extraversion, neuroticism, openness |
| `DT` (Dark Triad) | machiavellianism, narcissism, psychopathy |

## Setup

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the release (torch, transformers, accelerate, huggingface-hub, safetensors, numpy, pandas, pyarrow, fastparquet, click, pyyaml, tqdm). Steering loads the full model, so a GPU is expected (`--device cuda` is the default).

**Llama is a gated model.** To use `meta-llama/Llama-3.1-8B-Instruct`, first request access on its [Hugging Face page](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), then set your token in the shell:

```bash
export HF_TOKEN=<your_hf_token_here>
```

`Qwen/Qwen3.5-9B` is not gated and needs no token. The scripts do not read a `.env` file themselves.

## 1. Download the trait vectors

> **Note:** The trait vectors are coming soon on Hugging Face. This script will work once they are released.

```bash
python get_vectors.py                                   # all vectors
python get_vectors.py --model llama31-8B --family Big5  # one model and family
python get_vectors.py --to_npy                          # also save each vector as .npy
```

Files are saved as `vectors/vectors_{model}_{family}/{model}_{trait}.safetensors`.

Each file holds one float32 array named `layerwise_activations` with shape `(num_layers, hidden_size)`. Row `i` is the output of `model.layers[i]`, so for Llama 3.1 8B (32 layers) index 0 is the first transformer block. The safetensors metadata records which model the vector was made for.

## 2. Download the dataset

> **Note:** The dataset is coming soon on Hugging Face. This script will work once it is released.

```bash
python get_dataset.py                                                        # all configs
python get_dataset.py --condition default --model llama31-8B --family Big5   # one config
python get_dataset.py --condition vector-steered --split test
```

A config is `{condition}_{model}_{family}`, where the condition is `default`, `prompt-steered` or `vector-steered`. Each config is merged into one file, `puppet_dataset/{condition}_{model}_{family}.parquet`. The default split is `test`. The script downloads the original shards into `puppet_dataset/staging/` and deletes them after every merge succeeds.

## 3. Steer a model with a trait vector

```bash
python vector_steering.py \
    --vector_file_path "vectors/vectors_llama31-8B_Big5/llama31-8B_extraversion.safetensors" \
    --model "llama31-8B" \
    --input_file "input_files/sample_trait_bench.json" \
    --model_layer_index 11 \
    --coeff 1 \
    --num_responses 1 \
    --output_dir "output_steered" \
    --device "cuda"
```

The script adds `coeff` times the vector row `model_layer_index` to that transformer block's output while the model generates, using `ActivationSteerer` in `activation_steer.py`.

| Option | Meaning |
|---|---|
| `--vector_file_path` | A vector from `get_vectors.py` (`.safetensors`, or `.npy` with no model check). |
| `--model` | Short name, a key in `model_config.yaml`. For `.safetensors` vectors it must match the model in the file metadata. |
| `--input_file` | Prompts as `.json`, `.jsonl`, `.csv` or `.parquet`. |
| `--prompt_column` | Column with the user prompts (default `user_prompt`). |
| `--model_layer_index` | Block to steer, 0-indexed (required). |
| `--coeff` | Steering coefficient (required). |
| `--num_responses` | Responses per prompt (default 10). |
| `--batch_size` | Generation batch size (default 64). |
| `--output_dir` | Where to save the results (required). |

If the input file has `system_prompt` or `user_prompt_id` columns, they are used and kept in the output. `input_files/sample_trait_bench.json` shows the format (`family`, `split`, `trait`, `system_prompt`, `user_prompt`, `user_prompt_id`).

**Output.** Two files are written to `--output_dir`, where `{ts}` is a Unix timestamp:

- `{input name}___steered___{ts}.{ext}` with the same format as the input. Columns: `system_prompt` (if present), `user_prompt`, `templated_prompt`, `model_layer_index`, `coeff`, `model`, `model_response`, then any other input columns.
- `{input name}___steered-metadata___{ts}.json` with the run arguments and the sampling settings used.

**Sampling settings** come from `model_config.yaml` (temperature, top-p and so on, plus chat-template options such as Qwen's `enable_thinking: false`). There are no sampling flags on the command line. Settings that the installed transformers version does not support are skipped with a warning.

## Repository layout

```
get_vectors.py        download trait vectors from the Hub
get_dataset.py        download and merge dataset configs from the Hub
vector_steering.py    steer a model with a vector and generate responses
activation_steer.py   the steering hook (ActivationSteerer)
model_config.yaml     per-model HF id, sampling and chat-template settings
input_files/          sample prompts
requirements.txt      pinned dependencies
puppet_paper.pdf      the paper
```

The folders `vectors/`, `puppet_dataset/` and `output_steered/` are filled by the scripts and are git-ignored.

## Citation

If you use this code, the dataset or the vectors, please cite:

```bibtex
@misc{patel_personality_puppet,
  title  = {Revealing Personality-trait based AI Companions to be Puppets of Alignment},
  author = {Patel, Jay and Zheng, Evan Yi and Dekker, Claire and Boubin, Jayson and Chen, Yu and Doyle, Casey and Kang, Suk-Young and Tulk Jesso, Stephanie and Yang, Kai-Cheng and Zhang, Shiqi and Blackburn, Jeremy},
  url    = {https://github.com/idramalab/personality-puppet}
}
```

## Acknowledgements

`activation_steer.py` is adapted from the activation steerer in the Persona Vectors paper (https://arxiv.org/abs/2507.21509). We changed the layer indexing and kept a minimal tested version.

`input_files/sample_trait_bench.json` contains sample prompts from the [TRAIT benchmark](https://huggingface.co/datasets/mirlab/TRAIT), whose annotations are licensed under CC-BY-4.0.

## Licensing

This project is free to use under the terms of the non-commercial license [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.en).
