import json
import os
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from .one_dataset import OneDataset


class BFT(OneDataset):
    CACHE_VERSION = 2

    # Action class definitions
    ACTION_CLASSES = ['Feeding', 'Preening', 'Resting', 'Swimming', 'Vigilance', 'Walking']
    ACTION_CLASS_TO_IDX = {name: idx for idx, name in enumerate(ACTION_CLASSES)}

    # Mapping from darklabel class_id → action class index
    # Derived from analyzing BFT_raw darklabel annotations:
    #   class 8  → Preening (only in Preening videos)
    #   class 9  → Feeding  (only in Feeding videos)
    #   class 10 → Walking  (in Feeding + Walking videos)
    #   class 11 → Resting  (appears across many videos as non-active state)
    #   class 12 → Swimming (in Feeding + Swimming + Vigilance + Walking videos)
    #   class 13 → Vigilance (in Vigilance + Walking videos)
    DARKLABEL_CLASS_MAP = {
        8: 1,   # Preening
        9: 0,   # Feeding
        10: 5,  # Walking
        11: 2,  # Resting
        12: 3,  # Swimming
        13: 4,  # Vigilance
    }

    def __init__(
            self,
            data_root: str = "./datasets/",
            sub_dir: str = "BFT",
            split: str = "train",
            load_annotation: bool = True,
    ):
        super(BFT, self).__init__(
            data_root=data_root,
            sub_dir=sub_dir,
            split=split,
            load_annotation=load_annotation,
        )
        # Load data:
        self.sequence_infos = self._get_sequence_infos()
        self.image_paths = self._get_image_paths()
        # Action labels: map sequence_name -> action class index (0-5)
        self.action_labels = self._get_action_labels()
        # Per-bird action labels: map (sequence_name, bird_id) -> action class index
        self.bird_action_labels = self._get_bird_action_labels()
        if self.load_annotation:
            self.annotations = self._get_annotations()
        return


    def _load_cache(self, cache_name):
        """Load cached data from JSON file. Returns None if cache is stale or missing."""
        cache_path = os.path.join(self.data_dir, f".cache_{cache_name}_{self.split}.json")
        if not os.path.exists(cache_path):
            return None
        try:
            with open(cache_path, "r") as f:
                cache = json.load(f)
            if cache.get("_version") != self.CACHE_VERSION:
                return None
            seq_names = self._get_sequence_names()
            if cache.get("_seq_names") != seq_names:
                return None
            # Check freshness: compare against seqmap mtime.
            seqmap_path = os.path.join(self.data_dir, f"{self.split}_seqmap.txt")
            if os.path.exists(seqmap_path):
                seqmap_mtime = os.path.getmtime(seqmap_path)
                if cache.get("_mtime", 0) < seqmap_mtime:
                    return None
            return cache.get("data")
        except (json.JSONDecodeError, KeyError, OSError):
            return None

    def _save_cache(self, cache_name, data):
        """Save data to JSON cache file."""
        cache_path = os.path.join(self.data_dir, f".cache_{cache_name}_{self.split}.json")
        try:
            seqmap_path = os.path.join(self.data_dir, f"{self.split}_seqmap.txt")
            mtime = os.path.getmtime(seqmap_path) if os.path.exists(seqmap_path) else 0
            with open(cache_path, "w") as f:
                json.dump({
                    "_version": self.CACHE_VERSION,
                    "_mtime": mtime,
                    "_seq_names": self._get_sequence_names(),
                    "data": data,
                }, f)
        except OSError as e:
            print(f"[WARNING] Failed to save cache {cache_path}: {e}")

    def _get_action_labels(self):
        """Map each sequence name to its action class index based on directory location."""
        # Try cache first
        cached = self._load_cache("action_labels")
        if cached is not None:
            return cached
        action_labels = {}
        data_dir = self.data_dir
        for action_name in self.ACTION_CLASSES:
            action_dir = os.path.join(data_dir, action_name)
            if os.path.isdir(action_dir):
                for seq_name in os.listdir(action_dir):
                    seq_path = os.path.join(action_dir, seq_name)
                    if os.path.isdir(seq_path):
                        action_labels[seq_name] = self.ACTION_CLASS_TO_IDX[action_name]
        # Also check split subdir (train/test/<seq_name>)
        split_dir = os.path.join(data_dir, self.split)
        if os.path.isdir(split_dir):
            for seq_name in os.listdir(split_dir):
                if seq_name not in action_labels:
                    for action_name in self.ACTION_CLASSES:
                        action_seq_dir = os.path.join(data_dir, action_name, seq_name)
                        if os.path.isdir(action_seq_dir):
                            action_labels[seq_name] = self.ACTION_CLASS_TO_IDX[action_name]
                            break
        self._save_cache("action_labels", action_labels)
        return action_labels

    def _get_bird_action_labels(self):
        """Load per-bird action labels from BFT_raw darklabel annotations.
        
        Returns dict: {seq_name: {bird_id: action_class_idx}}
        """
        # Try cache first
        cached = self._load_cache("bird_action_labels")
        if cached is not None:
            # Convert string keys back to int (JSON serializes int keys as strings)
            result = {}
            for seq_name, bird_map in cached.items():
                result[seq_name] = {int(bird_id): action_idx for bird_id, action_idx in bird_map.items()}
            return result
        bird_actions = {}
        # Look for BFT_raw directory
        bft_raw_dir = os.path.join(os.path.dirname(self.data_dir), "BFT_raw")
        if not os.path.isdir(bft_raw_dir):
            print(f"[WARNING] BFT_raw not found at {bft_raw_dir}, per-bird action labels unavailable")
            return bird_actions

        for action_name in self.ACTION_CLASSES:
            action_dir = os.path.join(bft_raw_dir, action_name)
            if not os.path.isdir(action_dir):
                continue
            for seq_name in os.listdir(action_dir):
                seq_path = os.path.join(action_dir, seq_name)
                if not os.path.isdir(seq_path):
                    continue
                gt_dir = os.path.join(seq_path, "gt")
                if not os.path.isdir(gt_dir):
                    continue
                # Find the darklabel txt file
                # In BFT_raw, the txt is named after the action class (e.g., Feeding.txt),
                # not the sequence name (e.g., Feeding1.txt)
                txt_path = os.path.join(gt_dir, f"{seq_name}.txt")
                if not os.path.exists(txt_path):
                    # Fallback: try action_name.txt
                    txt_path = os.path.join(gt_dir, f"{action_name}.txt")
                if not os.path.exists(txt_path):
                    # Fallback: try any .txt in gt/
                    txt_files = [f for f in os.listdir(gt_dir) if f.endswith('.txt')]
                    if txt_files:
                        txt_path = os.path.join(gt_dir, txt_files[0])
                    else:
                        continue
                # Parse darklabel annotations: frame, id, x, y, w, h, class_id, -1, frame2
                bird_class_ids = {}  # {bird_id: most_common_class_id}
                bird_class_counts = {}  # {bird_id: {class_id: count}}
                try:
                    with open(txt_path, "r") as f:
                        for line in f:
                            parts = line.strip().split(",")
                            if len(parts) < 7:
                                continue
                            try:
                                bird_id = int(parts[1])
                                class_id = int(parts[6])
                            except ValueError:
                                continue
                            if bird_id not in bird_class_counts:
                                bird_class_counts[bird_id] = {}
                            bird_class_counts[bird_id][class_id] = bird_class_counts[bird_id].get(class_id, 0) + 1
                except Exception as e:
                    print(f"[WARNING] Failed to read {txt_path}: {e}")
                    continue
                # Map each bird's most frequent class_id to action class
                seq_bird_actions = {}
                for bird_id, class_counts in bird_class_counts.items():
                    # Use the most frequent class_id for this bird
                    most_freq_class_id = max(class_counts, key=class_counts.get)
                    if most_freq_class_id in self.DARKLABEL_CLASS_MAP:
                        seq_bird_actions[bird_id] = self.DARKLABEL_CLASS_MAP[most_freq_class_id]
                if seq_bird_actions:
                    bird_actions[seq_name] = seq_bird_actions

        # Save cache (convert int keys to string for JSON)
        cache_data = {seq_name: {str(bird_id): action_idx for bird_id, action_idx in bird_map.items()} for seq_name, bird_map in bird_actions.items()}
        self._save_cache("bird_action_labels", cache_data)
        return bird_actions

    def _get_sequence_names(self):
        seqmap_path = os.path.join(self.data_dir, f"{self.split}_seqmap.txt")
        if not os.path.exists(seqmap_path):
            raise FileNotFoundError(f"Sequence map file not found at {seqmap_path}")
        with open(seqmap_path, "r") as f:
            sequence_names = [line.strip() for line in f.readlines() if line.strip()]
        return sequence_names

    @staticmethod
    def _get_sequence_dir(data_dir, split, sequence_name):
        # First try standard MOT structure: data_dir/split/sequence_name
        standard_path = os.path.join(data_dir, split, sequence_name)
        if os.path.isdir(standard_path):
            return standard_path
        # Fallback: try directly in data_dir (BFT dataset structure)
        fallback_path = os.path.join(data_dir, sequence_name)
        if os.path.isdir(fallback_path):
            return fallback_path
        # Return standard path even if it doesn't exist (will be checked later)
        return standard_path

    @staticmethod
    def _get_image_path(sequence_dir, frame_idx):
        return os.path.join(sequence_dir, "img1", f"{frame_idx + 1:06d}.jpg")

    def _get_sequence_infos(self):
        # Try cache first
        cached = self._load_cache("sequence_infos")
        if cached is not None:
            return cached
        sequence_names = self._get_sequence_names()
        sequence_infos = dict()
        skipped = []
        for sequence_name in sequence_names:
            sequence_dir = self._get_sequence_dir(self.data_dir, self.split, sequence_name)
            img1_dir = os.path.join(sequence_dir, "img1")
            if not os.path.isdir(img1_dir):
                skipped.append(sequence_name)
                continue
            img_names = [name for name in os.listdir(img1_dir) if name.lower().endswith(".jpg")]
            if len(img_names) == 0:
                skipped.append(sequence_name)
                continue
            # Get the length of the sequence:
            seq_len = len(img_names)
            # Get the width and height of the sequence:
            an_image = Image.open(os.path.join(sequence_dir, "img1", img_names[0]))
            width, height = an_image.size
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
        sequence_names = list(self.sequence_infos.keys())
        image_paths = dict()
        for sequence_name in sequence_names:
            sequence_dir = self._get_sequence_dir(self.data_dir, self.split, sequence_name)
            seq_len = self.sequence_infos[sequence_name]["length"]
            image_paths[sequence_name] = [
                self._get_image_path(sequence_dir, frame_idx) for frame_idx in range(seq_len)
            ]
        return image_paths

    def _get_annotations(self):
        from .util import load_mot_annotations
        sequence_names = list(self.sequence_infos.keys())
        annotations = dict()
        for sequence_name in sequence_names:
            # First try standard MOT structure
            gt_path = os.path.join(self.data_dir, self.split, sequence_name, "gt", "gt.txt")
            if not os.path.exists(gt_path):
                # Fallback: try BFT structure (directly in data_dir)
                gt_path = os.path.join(self.data_dir, sequence_name, "gt", "gt.txt")
            if not os.path.exists(gt_path):
                raise FileNotFoundError(f"Ground truth file not found at {gt_path}")
            annotations[sequence_name] = load_mot_annotations(
                gt_path,
                self.sequence_infos[sequence_name]["length"],
                image_width=self.sequence_infos[sequence_name]["width"],
                image_height=self.sequence_infos[sequence_name]["height"],
                bird_action_labels=self.bird_action_labels.get(sequence_name, {}),
                darklabel_class_map=self.DARKLABEL_CLASS_MAP,
            )
        return annotations
