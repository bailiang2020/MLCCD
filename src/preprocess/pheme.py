import argparse
import csv
import json
import os
import pickle
from collections import Counter
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageFile

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


ImageFile.LOAD_TRUNCATED_IMAGES = False


class PhemeDataProcessor:
    def __init__(self, pheme_root: str, output_dir: str):
        self.pheme_root = pheme_root
        self.output_dir = output_dir
        self.images_dir = os.path.join(pheme_root, "pheme_image", "pheme_images_jpg")
        self.dev_path = os.path.join(pheme_root, "pheme.dev")
        self.test_path = os.path.join(pheme_root, "pheme.test")
        self.train_path = os.path.join(pheme_root, "pheme.train")
        self.content_csv_path = os.path.join(pheme_root, "content.csv")
        self.mid_to_image_id = self._load_content_map()
        self.invalid_image_names = self._scan_invalid_images()

    def _load_content_map(self) -> Dict[str, str]:
        """Load content.csv and map mid -> image id."""
        if not os.path.exists(self.content_csv_path):
            raise FileNotFoundError(f"Missing content.csv: {self.content_csv_path}")

        mid_to_image_id: Dict[str, str] = {}
        with open(self.content_csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                # Expected: idx, mid, text, label (text may contain commas)
                if len(row) < 2:
                    continue
                image_id = str(row[0]).strip()
                mid = str(row[1]).strip()
                if mid:
                    mid_to_image_id[mid] = image_id
        return mid_to_image_id

    def _inspect_image_file(self, file_path: str):
        try:
            if os.path.getsize(file_path) <= 0:
                return False, None, "empty_file"
            with Image.open(file_path) as img:
                img.load()
                rgb_img = img.convert("RGB")
                width, height = rgb_img.size
                if width <= 1 or height <= 1:
                    return False, (width, height, len(rgb_img.getbands())), "too_small"
                return True, (width, height, len(rgb_img.getbands())), None
        except Exception as exc:
            return False, None, f"{type(exc).__name__}: {exc}"

    def _scan_invalid_images(self) -> Dict[str, str]:
        """Return invalid image filename -> reason."""
        invalid: Dict[str, str] = {}
        if not os.path.exists(self.images_dir):
            return invalid

        all_files = []
        for root, _, files in os.walk(self.images_dir):
            for filename in files:
                all_files.append(os.path.join(root, filename))

        for file_path in tqdm(all_files, desc="Scanning pheme images", unit="file"):
            filename = os.path.basename(file_path)
            is_valid, info, reason = self._inspect_image_file(file_path)
            if not is_valid:
                invalid[filename] = reason or "invalid"
                print(f"[Pheme preprocess] bad image filtered: {file_path} | reason={reason} | info={info}")
        return invalid

    def _load_split_lines(self, path: str) -> List[Tuple[str, str, str]]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing split file: {path}")

        samples = []
        allowed_labels = {"false", "true", "non-rumor", "rumor"}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                mid, text, label_str = parts[0].strip(), parts[1].strip(), parts[2].strip()
                assert label_str in allowed_labels, f"Unexpected label in {path}: {label_str}"
                samples.append((mid, text, label_str))
        return samples

    def _resolve_image_name(self, mid: str) -> Optional[str]:
        image_id = self.mid_to_image_id.get(mid)
        if image_id is None:
            return None
        candidate = f"{image_id}.jpg"
        candidate_path = os.path.join(self.images_dir, candidate)
        if os.path.exists(candidate_path) and candidate not in self.invalid_image_names:
            return candidate
        return None

    @staticmethod
    def _map_label(label_text: str) -> int:
        normalized = label_text.strip().lower()
        if normalized == "false":
            return 1
        return 0

    def _get_text_stats(self, samples: List[Tuple[str, str, str]]):
        max_len = 0
        max_mid = None
        max_text = ""
        for mid, text, _ in samples:
            text_len = len(str(text))
            if text_len > max_len:
                max_len = text_len
                max_mid = mid
                max_text = str(text)
        return max_len, max_mid, max_text

    def _filter_and_build_records(self, samples: List[Tuple[str, str, str]], split: str):
        records = []
        filtered_count = 0
        missing_map_count = 0
        missing_image_count = 0
        invalid_image_count = 0

        for mid, text, label_str in tqdm(samples, desc=f"Filtering {split}", unit="sample"):
            image_name = self._resolve_image_name(mid)
            if not image_name:
                missing_map_count += 1
                filtered_count += 1
                continue

            if image_name in self.invalid_image_names:
                invalid_image_count += 1
                filtered_count += 1
                continue

            image_path = os.path.join(self.images_dir, image_name)
            if not os.path.exists(image_path):
                missing_image_count += 1
                filtered_count += 1
                continue

            is_valid, info, reason = self._inspect_image_file(image_path)
            if not is_valid:
                invalid_image_count += 1
                filtered_count += 1
                print(f"[Pheme preprocess] sample filtered by bad image: mid={mid}, image={image_name}, reason={reason}, info={info}")
                continue

            records.append(
                {
                    "id": mid,
                    "text": text,
                    "label": self._map_label(label_str),
                    "image_path": image_path,
                    "image_name": image_name,
                    "dataset_name": "pheme",
                }
            )

        return records, {
            "filtered_count": filtered_count,
            "missing_map_count": missing_map_count,
            "missing_image_count": missing_image_count,
            "invalid_image_count": invalid_image_count,
        }

    def build_pkl(self, split: str) -> None:
        split_file = {
            "train": self.train_path,
            "dev": self.dev_path,
            "test": self.test_path,
            "val": self.dev_path,
        }.get(split)
        if split_file is None:
            raise ValueError(f"Unsupported split: {split}")

        samples = self._load_split_lines(split_file)
        original_count = len(samples)
        max_len, max_mid, max_text = self._get_text_stats(samples)
        print(f"[Pheme preprocess] split={split} longest_text_len={max_len} mid={max_mid}")
        if max_text:
            print(f"[Pheme preprocess] split={split} longest_text_preview={max_text[:200].replace(chr(10), ' ')}")

        records, stats = self._filter_and_build_records(samples, split)

        print(f"[Pheme preprocess] split={split} example_records:")
        for record in records[:3]:
            preview = str(record["text"])[:120].replace(chr(10), ' ')
            print(
                f"  id={record['id']} label={record['label']} image_name={record['image_name']} "
                f"text_preview={preview}"
            )

        data = {
            "id": [],
            "image_name": [],
            "text": [],
            "label": [],
            "image_path": [],
        }
        for record in records:
            data["id"].append(record["id"])
            data["image_name"].append(record["image_name"])
            data["text"].append(record["text"])
            data["label"].append(record["label"])
            data["image_path"].append(record["image_path"])

        os.makedirs(self.output_dir, exist_ok=True)
        output_path = os.path.join(self.output_dir, f"{split}.pkl")
        with open(output_path, "wb") as f:
            pickle.dump(data, f)

        print(
            f"[Pheme preprocess] Saved {split} pkl to {output_path} with {len(data['id'])} samples. "
            f"Filtered out {stats['filtered_count']} samples from {original_count}. "
            f"missing_map={stats['missing_map_count']} missing_image={stats['missing_image_count']} bad_image={stats['invalid_image_count']}"
        )


def get_args():
    parser = argparse.ArgumentParser(description="Prepare Pheme dataset pkl files")
    parser.add_argument("--pheme_root", type=str, required=True, help="包含 pheme_images_jpg、pheme.train/dev/test、content.csv 的目录")
    parser.add_argument("--output_dir", type=str, required=True, help="输出 pkl 的目录")
    return parser.parse_args()


def main():
    args = get_args()
    processor = PhemeDataProcessor(
        pheme_root=args.pheme_root,
        output_dir=args.output_dir,
    )

    for split in ["train", "val", "test"]:
        processor.build_pkl(split)


if __name__ == "__main__":
    main()

# 示例:
# python src/preprocess/pheme.py --pheme_root data/raw/pheme --output_dir data/processed/pheme/raw
