"""
Download configs of the Personality-Puppet dataset from the Hugging Face.
[Dataset card]: https://huggingface.co/datasets/iDRAMALab/personality-puppet

	Output: puppet_dataset/{condition}_{model}_{family}.parquet (one file per config)

	Available:
		- condition: default, prompt-steered, vector-steered
		- model: llama31-8B (meta-llama/Llama-3.1-8B-Instruct), qwen35-9B (Qwen/Qwen3.5-9B)
		- family: Big5 (agreeableness, conscientiousness, extraversion, neuroticism, openness), DT (machiavellianism, narcissism, psychopathy)

	Notes:
		- Each config on the Hub is "{condition}_{model}_{family}" and can have several parquet files (shards).
		- The original HF files are downloaded into puppet_dataset/staging/ and deleted after a successful merge.

Usage:
	python get_dataset.py # all configs
	python get_dataset.py --condition default --model llama31-8B --family Big5
	python get_dataset.py --condition vector-steered --split test
"""
import logging
import shutil
from pathlib import Path

import click
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

################
# Dataset info
################
REPO_ID = "iDRAMALab/personality-puppet"
CONDITIONS = ["default", "prompt-steered", "vector-steered"]
MODELS = ["llama31-8B", "qwen35-9B"]
FAMILIES = ["Big5", "DT"]
OUT_DIR = Path(__file__).resolve().parent / "puppet_dataset"
STAGING_DIR = OUT_DIR / "staging"  # original HF files; deleted after a successful merge

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger("get_dataset")


@click.command()
@click.option('--condition', default=None, type=click.Choice(CONDITIONS), help='Dataset condition: default, prompt-steered or vector-steered (default: all).')
@click.option('--model', default=None, type=click.Choice(MODELS), help='Model short name: llama31-8B or qwen35-9B (default: all).')
@click.option('--family', default=None, type=click.Choice(FAMILIES), help='Trait family: Big5 or DT (default: all).')
@click.option('--split', default="test", help='Dataset split (default: test).')
def main(condition, model, family, split):

	configs = [
		f"{c}_{m}_{f}"
		for c in ([condition] if condition else CONDITIONS)
		for m in ([model] if model else MODELS)
		for f in ([family] if family else FAMILIES)
	]

	# Step 1: download the original files from HF into staging
	log.info("[1/3] Downloading %d configs (%s split) from %s into %s", len(configs), split, REPO_ID, STAGING_DIR)
	snapshot_download(repo_id=REPO_ID, repo_type="dataset", allow_patterns=[f"{c}/{split}-*.parquet" for c in configs], local_dir=STAGING_DIR)
	log.info("[1/3] Download complete: %d parquet files", len(list(STAGING_DIR.glob(f"*/{split}-*.parquet"))))

	# Step 2: merge each config into one file
	log.info("[2/3] Merge started")
	for config in configs:
		files = sorted(STAGING_DIR.glob(f"{config}/{split}-*.parquet"))
		if not files:
			log.warning("[2/3] %s: no %s files, skipped", config, split)
			continue
		merged = pa.concat_tables([pq.read_table(f) for f in files])
		out_path = OUT_DIR / f"{config}.parquet"
		pq.write_table(merged, out_path, compression="zstd")
		log.info("[2/3] %s: merged %d parquet files, %d rows x %d columns into %s", config, len(files), merged.num_rows, merged.num_columns, out_path)
	log.info("[2/3] Merge complete")

	# Step 3: delete the original files (when every merge is successful)
	shutil.rmtree(STAGING_DIR)
	log.info("[3/3] Deleted original files in %s", STAGING_DIR)

if __name__ == "__main__":
	main()
