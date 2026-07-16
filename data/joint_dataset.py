
import copy
import os
import random
import torch
import numpy as np
from collections import defaultdict
from torch.utils.data import Dataset
from PIL import Image, ImageFile, UnidentifiedImageError
ImageFile.LOAD_TRUNCATED_IMAGES = True

from .bft import BFT
from .darklabel_bird import DarkLabelBird


class _NestedDict(dict):
    """A picklable defaultdict substitute: missing keys auto-create nested dicts."""
    def __missing__(self, key):
        value = self[key] = _NestedDict()
        return value


dataset_classes = {
    "BFT": BFT,
    "BIRD_DARKLABEL": DarkLabelBird,
}


def resolve_dataset_class(data_root: str, dataset: str):
    if dataset in dataset_classes:
        return dataset_classes[dataset]
    dataset_dir = os.path.join(data_root, dataset)
    seqmap_path = os.path.join(dataset_dir, "train_seqmap.txt")
    action_path = os.path.join(dataset_dir, "sequence_actions.json")
    if os.path.isdir(dataset_dir) and os.path.exists(seqmap_path):
        if os.path.exists(action_path):
            return DarkLabelBird
    raise AttributeError(f"Dataset {dataset} is not supported.")


class JointDataset(Dataset):
    def __init__(
            self,
            data_root: str,
            datasets: list,
            splits: list,
            transforms=None,
            **kwargs,
    ):
        """
        Args:
            data_root: The root directory of datasets.
            datasets: The list of dataset names, e.g., ["BFT"].
            splits: The list of (dataset) split names, e.g., ["train", "train"].
        """
        super().__init__()
        assert len(datasets) == len(splits), "The number of datasets and splits should be the same."
        self.transforms = transforms

        # Handle the parameters **kwargs:
        self.size_divisibility = kwargs.get("size_divisibility", 0)

        # Load the datasets into "sequence_infos", "image_paths", and "annotations",
        # each of which is a dictionary with the dataset name and split as the key.
        # e.g., sequence_infos["BFT"]["train"]["sequence_name"] = {}.
        self.sequence_infos = _NestedDict()
        self.image_paths = _NestedDict()
        self.annotations = _NestedDict()
        for dataset, split in zip(datasets, splits):
            try:
                dataset_class = resolve_dataset_class(data_root, dataset)(
                    data_root=data_root,
                    sub_dir=dataset,
                    split=split,
                    load_annotation=True,
                )
                self.sequence_infos[dataset][split] = dataset_class.get_sequence_infos()
                self.image_paths[dataset][split] = dataset_class.get_image_paths()
                self.annotations[dataset][split] = dataset_class.get_annotations()
            except KeyError:
                raise AttributeError(f"Dataset {dataset} is not supported.")
        # Load action labels from the already-loaded dataset instance
        self.action_labels = _NestedDict()
        # Use action_labels from the first instance directly — no need to create a second one
        if hasattr(dataset_class, 'action_labels'):
            self.action_labels[dataset][split] = dataset_class.action_labels

        # Decouple the 'is_legal' attribute from the annotations
        self.ann_is_legals = self._decouple_is_legal()

        # Init the sampling details
        self.sample_begins: list | None = None      # a tuple: (dataset, split, sequence_name, begin_index)
        self.bad_sequences: set[tuple[str, str, str]] = set()
        return

    def _decouple_is_legal(self):
        decoupled_is_legal = _NestedDict()
        for dataset in self.annotations:
            for split in self.annotations[dataset]:
                for sequence_name in self.annotations[dataset][split]:
                    for frame_id, annotation in enumerate(self.annotations[dataset][split][sequence_name]):
                        if sequence_name not in decoupled_is_legal[dataset][split]:
                            decoupled_is_legal[dataset][split][sequence_name] = []
                        decoupled_is_legal[dataset][split][sequence_name].append(annotation["is_legal"])
        # Reformat the 'is_legal' attribute from a list to a tensor,
        # which is more convenient for the sampling process (calculation-friendly).
        decoupled_is_legal_in_tensor = _NestedDict()
        for dataset in decoupled_is_legal:
            for split in decoupled_is_legal[dataset]:
                for sequence_name in decoupled_is_legal[dataset][split]:
                    decoupled_is_legal_in_tensor[dataset][split][sequence_name] = torch.tensor(
                        decoupled_is_legal[dataset][split][sequence_name], dtype=torch.bool
                    )
        return decoupled_is_legal_in_tensor

    def set_sample_details(
            self,
            sample_length: int,
            sample_interval: int,
            sample_mode: str = "random_interval",
    ):
        """
        Set the details for sampling.
        Now we only have "self.sample_begins" to store the beginning of each legal sample.
        NOTE: You should call this function at the start of each epoch.
        Args:
            sample_length: The length of each sample.
            sample_interval: The interval between two adjacent samples, currently not used.
            sample_mode: The mode of sampling, e.g., "random_interval", "fixed_interval".
        """
        assert sample_mode in ["random_interval"], f"Sample mode '{sample_mode}' is not supported."
        self.sample_begins = list()
        for dataset in self.annotations:
            for split in self.annotations[dataset]:
                for sequence_name in self.annotations[dataset][split]:
                    for frame_id in range(self.sequence_infos[dataset][split][sequence_name]["length"]):
                        if self.sequence_infos[dataset][split][sequence_name]["is_static"] is True:     # static image
                            self.sample_begins.append((dataset, split, sequence_name, frame_id))
                        else:   # real-world video
                            if frame_id + sample_length <= self.sequence_infos[dataset][split][sequence_name]["length"]:
                                if self.ann_is_legals[dataset][split][sequence_name][frame_id: frame_id + sample_length].all():
                                    self.sample_begins.append((dataset, split, sequence_name, frame_id))
        return

    def __len__(self):
        assert self.sample_begins is not None, "Please use 'self.set_sample_details()' at the start of each epoch."
        return len(self.sample_begins)

    def __getitem__(self, info):
        max_attempts = 20
        curr_info = info
        for _ in range(max_attempts):
            dataset = curr_info["dataset"]
            split = curr_info["split"]
            sequence = curr_info["sequence"]
            frame_idxs = curr_info["frame_idxs"]
            seq_key = (dataset, split, sequence)
            try:
                image_paths = [
                    self.image_paths[dataset][split][sequence][frame_idx] for frame_idx in frame_idxs
                ]
                images = [
                    self._load_image_fast(image_path) for image_path in image_paths
                ]
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                if seq_key not in self.bad_sequences:
                    self.bad_sequences.add(seq_key)
                    print(f"[WARNING] Skip bad sequence during training: {seq_key}, reason: {exc}")
                curr_info = self._resample_info(curr_info)
                continue

            annotations = [
                self.annotations[dataset][split][sequence][frame_idx] for frame_idx in frame_idxs
            ]
            _action_label = -1
            if dataset in self.action_labels and split in self.action_labels[dataset]:
                _action_label = self.action_labels[dataset][split].get(sequence, -1)

            metas = [
                {
                    "dataset": dataset,
                    "split": split,
                    "sequence": sequence,
                    "frame_idx": frame_idx,
                    "is_static": self.sequence_infos[dataset][split][sequence]["is_static"],
                    "is_begin": False,
                    "size_divisibility": self.size_divisibility,
                    "action_label": _action_label,
                } for frame_idx in frame_idxs
            ]
            metas[0]["is_begin"] = True
            annotations = [copy.deepcopy(annotation) for annotation in annotations]
            metas = [copy.deepcopy(meta) for meta in metas]

            if self.transforms is not None:
                images, annotations, metas = self.transforms(images, annotations, metas)
            return images, annotations, metas

        raise RuntimeError(f"Failed to fetch a valid sample after {max_attempts} attempts. bad_sequences={len(self.bad_sequences)}")

    def _resample_info(self, fallback_info: dict):
        length = len(fallback_info["frame_idxs"])
        valid_sequences = []
        for dataset in self.annotations:
            for split in self.annotations[dataset]:
                for sequence in self.annotations[dataset][split]:
                    if (dataset, split, sequence) in self.bad_sequences:
                        continue
                    valid_sequences.append((dataset, split, sequence))
        if not valid_sequences:
            return fallback_info

        for _ in range(100):
            dataset, split, sequence = random.choice(valid_sequences)
            seq_info = self.sequence_infos[dataset][split][sequence]
            if seq_info["is_static"] is True:
                frame_idxs = [0] * length
                return {
                    "dataset": dataset,
                    "split": split,
                    "sequence": sequence,
                    "frame_idxs": frame_idxs,
                }

            seq_len = seq_info["length"]
            if seq_len < length:
                continue
            max_begin = seq_len - length
            begin_index = random.randint(0, max_begin)
            frame_idxs = list(range(begin_index, begin_index + length))
            frame_tensor = torch.tensor(frame_idxs, dtype=torch.int64)
            if self.ann_is_legals[dataset][split][sequence][frame_tensor].all():
                return {
                    "dataset": dataset,
                    "split": split,
                    "sequence": sequence,
                    "frame_idxs": frame_idxs,
                }
        return fallback_info

    @staticmethod
    def _load_image_fast(path):
        """Load image. NPY caching disabled on USB HDD (larger files = slower USB transfer)."""
        return Image.open(path).convert("RGB")

    def statistics(self):
        statistics = list()
        for dataset in self.sequence_infos:
            for split in self.sequence_infos[dataset]:
                num_sequences = len(self.sequence_infos[dataset][split])
                num_frames = sum([info["length"] for info in self.sequence_infos[dataset][split].values()])
                statistics.append(f"{dataset}.{split}, {num_sequences} sequences, {num_frames} frames.")
        return statistics
