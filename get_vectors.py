"""
Download the personality trait vectors from the Hugging Face.
[Dataset card]: https://huggingface.co/datasets/iDRAMALab/personality-puppet

	Output: vectors/vectors_{model}_{family}/{model}_{trait}.safetensors
	Type: float32 array "layerwise_activations" of shape (num_layers, hidden_size)
	
	Available:
		- model: llama31-8B (meta-llama/Llama-3.1-8B-Instruct), qwen35-9B (Qwen/Qwen3.5-9B)
		- family: Big5 (agreeableness, conscientiousness, extraversion, neuroticism, openness), DT (machiavellianism, narcissism, psychopathy)

	Notes:
		- row `i` in the vector is the output of model.layers[i].
		- For example, Llama 3.1 8B has 32 layers. So, index 0 becomes the 1st block of transformer.

Usage:
	python get_vectors.py # all vectors
	python get_vectors.py --to_npy # also save each vector as .npy
	python get_vectors.py --model llama31-8B --family Big5
	python get_vectors.py --model qwen35-9B --family DT
"""
import logging
from pathlib import Path

import click
import numpy as np
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.numpy import load_file

################
# Vector info
################
REPO_ID = "iDRAMALab/personality-puppet"
VECTOR_KEY = "layerwise_activations"
OUT_DIR = Path(__file__).resolve().parent / "vectors"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger("get_vectors")

# Convert to Numpy array
def convert_to_npy(files):
	"""Save each safetensors vector as a .npy file next to it (same name, same values)."""
	for path in files:
		np.save(path.with_suffix(".npy"), load_file(str(path))[VECTOR_KEY], allow_pickle=False)
	log.info("Saved %d vector files as npy", len(files))


@click.command()
@click.option('--model', default="*", help='Model short name: llama31-8B or qwen35-9B (default: all).')
@click.option('--family', default="*", help='Trait family: Big5 (5 traits) or DT (3 traits) (default: all).')
@click.option('--to_npy', is_flag=True, default=False, help='Also save each vector as .npy next to the safetensors file.')
def main(model, family, to_npy):
	
	# Download from HF
	pattern = f"vectors_{model}_{family}/*.safetensors"
	log.info("Downloading %s from %s", pattern, REPO_ID)
	snapshot_download(repo_id=REPO_ID, repo_type="dataset", allow_patterns=pattern, local_dir=OUT_DIR)

	# Check the number of files and log it
	files = sorted(OUT_DIR.glob(pattern))
	log.info("Downloaded %d vector files to %s", len(files), OUT_DIR)

	# Opening one vector file
	if files:
		with safe_open(str(files[0]), framework="numpy") as f:
			log.info("Sample check (read %s) | keys: %s | shape: %s", files[0].relative_to(OUT_DIR), list(f.keys()), f.get_slice(VECTOR_KEY).get_shape())

		# Convert to Numpy
		if to_npy:
			convert_to_npy(files)

if __name__ == "__main__":
	main()
