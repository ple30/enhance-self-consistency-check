"""Step 1: sample the questions to annotate.

For each dataset, 80 question ids are sampled and split into 4 blocks of 20, one block per model.
Writes, inside each dataset folder:
- sampled_ids.json: {model: [20 question ids]}
- <model>_sampled.json: every instance (one per perturbed CoT step) of that model's 20 questions

The dataset folders come from minimal_mistake_results (see annotation_data/README.md).
"""
import json
import random
from pathlib import Path

from constant import dataset_folders

BASE_DIR = Path(__file__).parent

SEED = 42
NUM_SAMPLES = 80

# Order matters: the sampled ids are split into consecutive blocks in this order,
# and it is also the order of the sheets in the annotation files.
ANNOTATION_MODELS = ['LLaMA-3-3B', 'LLaMA-3', 'Mistral-2', 'Phi-3']


def read_jsonl(file_path):
    with open(file_path, 'r') as f:
        return [json.loads(line) for line in f if line.strip()]


def single_file_in(folder):
    """The result file of a model folder (each folder holds only one file)."""
    return list(folder.iterdir())[0]


def sampled_ids_file(dataset):
    return BASE_DIR / dataset / 'sampled_ids.json'


def sampled_file(dataset, model):
    return BASE_DIR / dataset / f'{model}_sampled.json'


def sample_ids_from_file(file_path, num_samples=NUM_SAMPLES):
    """Sample num_samples question ids from file_path and split them evenly across ANNOTATION_MODELS."""
    random.seed(SEED)
    unique_ids = {instance['id'] for instance in read_jsonl(file_path)}

    if len(unique_ids) < num_samples:
        raise ValueError(f"Not enough unique IDs to sample from. Found only {len(unique_ids)} unique IDs.")

    sampled_ids = random.sample(list(unique_ids), num_samples)
    random.shuffle(sampled_ids)

    per_model = num_samples // len(ANNOTATION_MODELS)
    return {
        model: sampled_ids[i * per_model:(i + 1) * per_model]
        for i, model in enumerate(ANNOTATION_MODELS)
    }


def write_sampled_ids(dataset):
    """Sample ids from the first model folder of the dataset and save them to sampled_ids.json."""
    dataset_path = BASE_DIR / dataset
    first_model_folder = next(f for f in dataset_path.iterdir() if f.is_dir())

    sampled_ids = sample_ids_from_file(single_file_in(first_model_folder))

    with open(sampled_ids_file(dataset), 'w') as f:
        json.dump(sampled_ids, f, indent=2)
    return sampled_ids


def write_sampled_instances(dataset, sampled_ids):
    """For each model, save the instances of its sampled questions to <model>_sampled.json."""
    for model, id_list in sampled_ids.items():
        wanted = set(id_list)
        all_instances = read_jsonl(single_file_in(BASE_DIR / dataset / model))
        sampled_instances = [instance for instance in all_instances if instance.get('id') in wanted]

        output_file = sampled_file(dataset, model)
        with open(output_file, 'w') as f:
            json.dump(sampled_instances, f, indent=2)
        print(f"  Saved to: {output_file}")


def main():
    for dataset in dataset_folders:
        sampled_ids = write_sampled_ids(dataset)
        write_sampled_instances(dataset, sampled_ids)


if __name__ == "__main__":
    main()
