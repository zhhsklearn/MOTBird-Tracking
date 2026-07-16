import json
import os
import cv2
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from .one_dataset import OneDataset


class DarkLabelBird(OneDataset):
    CACHE_VERSION = 4

    def __init__(
            self,
            data_root: str = "./datasets/",
            sub_dir: str = "BIRD_DARKLABEL",
            split: str = "train",
            load_annotation: bool = True,
    ):
        super(DarkLabelBird, self).__init__(
            data_root=data_root,
            sub_dir=sub_dir,
            split=split,
            load_annotation=load_annotation,
        )
        self.sequence_infos = self._get_sequence_infos()
        self.image_paths = self._get_image_paths()
        self.action_classes = self._get_action_classes()
        self.action_labels = self._get_action_labels()
        self.bird_action_labels = self._get_bird_action_labels()
        if self.load_annotation:
            self.annotations = self._get_annotations()

    def _load_cache(self, cache_name):
        cache_path = os.path.join(self.data_dir, f".cache_{cache_name}_{self.split}.json")
        if not os.path.exists(cache_path):
            return None
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cache = json.load(f)
            if cache.get("_version") != self.CACHE_VERSION:
                return None
            seqmap_path = os.path.join(self.data_dir, f"{self.split}_seqmap.txt")
            seqmap_mtime = os.path.getmtime(seqmap_path) if os.path.exists(seqmap_path) else 0
            if cache.get("_mtime", 0) < seqmap_mtime:
                return None
            if cache.get("_seq_names") != self._get_sequence_names():
                return None
            return cache.get("data")
        except (OSError, KeyError, json.JSONDecodeError):
            return None

    def _save_cache(self, cache_name, data):
        cache_path = os.path.join(self.data_dir, f".cache_{cache_name}_{self.split}.json")
        try:
            seqmap_path = os.path.join(self.data_dir, f"{self.split}_seqmap.txt")
            mtime = os.path.getmtime(seqmap_path) if os.path.exists(seqmap_path) else 0
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({
                    "_version": self.CACHE_VERSION,
                    "_mtime": mtime,
                    "_seq_names": self._get_sequence_names(),
                    "data": data,
                }, f, ensure_ascii=False)
        except OSError as e:
            print(f"[WARNING] Failed to save cache {cache_path}: {e}")

    def _get_sequence_names(self):
        seqmap_path = os.path.join(self.data_dir, f"{self.split}_seqmap.txt")
        if not os.path.exists(seqmap_path):
            raise FileNotFoundError(f"Sequence map file not found at {seqmap_path}")
        with open(seqmap_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f.readlines() if line.strip()]

    @staticmethod
    def _get_sequence_dir(data_dir, split, sequence_name):
        standard_path = os.path.join(data_dir, split, sequence_name)
        if os.path.isdir(standard_path):
            return standard_path
        fallback_path = os.path.join(data_dir, sequence_name)
        if os.path.isdir(fallback_path):
            return fallback_path
        return standard_path

    @staticmethod
    def _get_image_path(sequence_dir, frame_idx):
        return os.path.join(sequence_dir, "img1", f"{frame_idx + 1:06d}.jpg")

    def _get_sequence_infos(self):
        cached = self._load_cache("sequence_infos")
        if cached is not None:
            return cached
        sequence_infos = {}
        skipped = []
        for sequence_name in self._get_sequence_names():
            sequence_dir = self._get_sequence_dir(self.data_dir, self.split, sequence_name)
            img1_dir = os.path.join(sequence_dir, "img1")
            if not os.path.isdir(img1_dir):
                skipped.append(sequence_name)
                continue
            img_names = [name for name in os.listdir(img1_dir) if name.lower().endswith(".jpg")]
            if not img_names:
                skipped.append(sequence_name)
                continue
            img_names.sort()
            sample_image_path = os.path.join(img1_dir, img_names[0])
            sample_image = cv2.imread(sample_image_path)
            if sample_image is None:
                skipped.append(sequence_name)
                print(f"[WARNING] Skip unreadable sequence '{sequence_name}', bad first frame: {sample_image_path}")
                continue
            height, width = sample_image.shape[:2]
            seq_len = len(img_names)
            sequence_infos[sequence_name] = {
                "width": width,
                "height": height,
                "length": seq_len,
                "is_static": False,
            }
        if skipped:
            print(f"[WARNING] Skipped {len(skipped)} sequences with missing/empty img1: {skipped[:5]}...")
        self._save_cache("sequence_infos", sequence_infos)
        return sequence_infos

    def _get_image_paths(self):
        image_paths = {}
        for sequence_name, info in self.sequence_infos.items():
            sequence_dir = self._get_sequence_dir(self.data_dir, self.split, sequence_name)
            image_paths[sequence_name] = [
                self._get_image_path(sequence_dir, frame_idx) for frame_idx in range(info["length"])
            ]
        return image_paths

    def _get_action_classes(self):
        path = os.path.join(self.data_dir, "action_classes.json")
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            classes = json.load(f)
        if not isinstance(classes, list):
            raise ValueError(f"Expected a list in {path}")
        return classes

    def _get_action_labels(self):
        path = os.path.join(self.data_dir, "sequence_actions.json")
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        class_to_idx = {name: idx for idx, name in enumerate(self.action_classes)}
        action_labels = {}
        for seq_name, action_name in raw.items():
            if action_name in class_to_idx:
                action_labels[seq_name] = class_to_idx[action_name]
        return action_labels

    def _get_bird_action_labels(self):
        path = os.path.join(self.data_dir, "bird_actions.json")
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        class_to_idx = {name: idx for idx, name in enumerate(self.action_classes)}
        bird_action_labels = {}
        for seq_name, bird_map in raw.items():
            parsed = {}
            for bird_id, action_name in bird_map.items():
                if action_name in class_to_idx:
                    parsed[int(bird_id)] = class_to_idx[action_name]
            if parsed:
                bird_action_labels[seq_name] = parsed
        return bird_action_labels

    def _get_annotations(self):
        from .util import load_mot_annotations
        annotations = {}
        for sequence_name in self.sequence_infos.keys():
            gt_path = os.path.join(self.data_dir, self.split, sequence_name, "gt", "gt.txt")
            if not os.path.exists(gt_path):
                gt_path = os.path.join(self.data_dir, sequence_name, "gt", "gt.txt")
            if not os.path.exists(gt_path):
                raise FileNotFoundError(f"Ground truth file not found at {gt_path}")
            annotations[sequence_name] = load_mot_annotations(
                gt_path,
                self.sequence_infos[sequence_name]["length"],
                image_width=self.sequence_infos[sequence_name]["width"],
                image_height=self.sequence_infos[sequence_name]["height"],
                bird_action_labels=self.bird_action_labels.get(sequence_name, {}),
            )
        return annotations
