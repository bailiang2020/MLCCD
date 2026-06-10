import argparse
import json
import os
import pickle
from typing import Dict, List, Optional, Set, Tuple

from PIL import Image, ImageFile

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


IMAGE_EXTENSIONS = {
    '.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp', '.tif', '.tiff', '.heic', '.heif'
}

ImageFile.LOAD_TRUNCATED_IMAGES = False


class AMGDataProcessor:
    def __init__(self, images_dir: str, json_dir: str, output_dir: str):
        self.images_dir = images_dir
        self.json_dir = json_dir
        self.output_dir = output_dir
        self.invalid_image_names = self._scan_invalid_images()
        self.image_name_map = self._build_image_name_map()

    def _inspect_image_file(self, file_path: str):
        """Check whether a file is a readable image and return diagnostics."""
        try:
            if os.path.getsize(file_path) <= 0:
                return False, None, "empty_file"
            with Image.open(file_path) as img:
                img.load()
                rgb_img = img.convert('RGB')
                width, height = rgb_img.size
                if width <= 1 or height <= 1:
                    return False, (width, height, len(rgb_img.getbands())), "too_small"
                return True, (width, height, len(rgb_img.getbands())), None
        except Exception as exc:
            return False, None, f"{type(exc).__name__}: {exc}"

    def _scan_invalid_images(self) -> Set[str]:
        """Scan image directory and record files that are not image formats or are corrupted."""
        invalid = set()
        if not os.path.exists(self.images_dir):
            return invalid

        all_files = []
        for root, _, files in os.walk(self.images_dir):
            for filename in files:
                all_files.append(os.path.join(root, filename))

        for file_path in tqdm(all_files, desc="Scanning images", unit="file"):
            filename = os.path.basename(file_path)
            ext = os.path.splitext(filename)[1].lower()
            if ext and ext not in IMAGE_EXTENSIONS:
                invalid.add(filename)
                print(f"[AMG preprocess] non-image file filtered: {file_path}")
                continue
            if ext in IMAGE_EXTENSIONS:
                is_valid, info, reason = self._inspect_image_file(file_path)
                if not is_valid:
                    invalid.add(filename)
                    print(f"[AMG preprocess] bad image filtered: {file_path} | reason={reason} | info={info}")
        return invalid

    def _build_image_name_map(self) -> Dict[str, str]:
        """Map sample Id to the actual valid image filename in the image directory."""
        image_map = {}
        if not os.path.exists(self.images_dir):
            return image_map

        for root, _, files in os.walk(self.images_dir):
            for filename in files:
                base_name, ext = os.path.splitext(filename)
                if ext.lower() not in IMAGE_EXTENSIONS:
                    continue
                if filename in self.invalid_image_names:
                    continue
                file_path = os.path.join(root, filename)
                is_valid, info, reason = self._inspect_image_file(file_path)
                if not is_valid:
                    self.invalid_image_names.add(filename)
                    print(f"[AMG preprocess] bad image rechecked and filtered: {file_path} | reason={reason} | info={info}")
                    continue
                if base_name not in image_map:
                    image_map[base_name] = filename
        return image_map

    def _load_json(self, split: str) -> List[dict]:
        json_path = os.path.join(self.json_dir, f"{split}.json")
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Missing split json file: {json_path}")

        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _get_text_stats(self, samples: List[dict]):
        max_len = 0
        max_sample_id = None
        max_text = ""
        for sample in samples:
            text = str(sample.get('content', '') or '')
            text_len = len(text)
            if text_len > max_len:
                max_len = text_len
                max_sample_id = sample.get('Id')
                max_text = text
        return max_len, max_sample_id, max_text

    def _resolve_image_path(self, filename: str) -> Optional[str]:
        for root, _, files in os.walk(self.images_dir):
            if filename in files:
                return os.path.join(root, filename)
        return None

    def _get_max_image_resolution(self):
        max_pixels = 0
        max_file = None
        max_size = None
        for file_name in self.image_name_map.values():
            file_path = self._resolve_image_path(file_name)
            if not file_path or not os.path.exists(file_path):
                continue
            try:
                with Image.open(file_path) as img:
                    img.load()
                    width, height = img.size
                pixels = width * height
                if pixels > max_pixels:
                    max_pixels = pixels
                    max_file = file_name
                    max_size = (width, height)
            except Exception:
                continue
        return max_file, max_size, max_pixels

    def _resolve_image_name(self, sample_id: str) -> Optional[str]:
        return self.image_name_map.get(sample_id)

    def _filter_invalid_samples(self, samples: List[dict]) -> Tuple[List[dict], int]:
        filtered = []
        filtered_count = 0
        invalid_suffixes = list(IMAGE_EXTENSIONS) + ['.mp4']

        for sample in tqdm(samples, desc="Filtering samples", unit="sample"):
            sample_id = str(sample.get('Id', '')).strip()
            if not sample_id:
                filtered_count += 1
                continue

            invalid_candidates = [f"{sample_id}{ext}" for ext in invalid_suffixes]
            matched_invalid = next((candidate for candidate in invalid_candidates if candidate in self.invalid_image_names), None)
            if matched_invalid is not None:
                filtered_count += 1
                print(f"[AMG preprocess] sample filtered by invalid image: Id={sample_id}, matched_file={matched_invalid}")
                continue

            image_name = self._resolve_image_name(sample_id)
            if not image_name:
                filtered_count += 1
                continue

            sample['image_name'] = image_name
            filtered.append(sample)

        return filtered, filtered_count

    def build_pkl(self, split: str) -> None:
        samples = self._load_json(split)
        original_count = len(samples)

        max_len, max_text_id, max_text = self._get_text_stats(samples)
        max_file, max_size, max_pixels = self._get_max_image_resolution()
        print(
            f"[AMG preprocess] split={split} longest_text_len={max_len} "
            f"sample_id={max_text_id}"
        )
        if max_text:
            preview = max_text[:200].replace('\n', ' ')
            print(f"[AMG preprocess] split={split} longest_text_preview={preview}")
        if max_file and max_size:
            print(
                f"[AMG preprocess] split={split} max_image_file={max_file} "
                f"resolution={max_size[0]}x{max_size[1]} pixels={max_pixels}"
            )

        samples, filtered_count = self._filter_invalid_samples(samples)

        data = {
            'Id': [],
            'image_name': [],
            'content': [],
            'label': [],
            'create_time': [],
        }

        for sample in samples:
            data['Id'].append(sample.get('Id'))
            data['image_name'].append(sample.get('image_name'))
            data['content'].append(sample.get('content'))
            data['label'].append(sample.get('label'))
            data['create_time'].append(sample.get('create_time'))

        os.makedirs(self.output_dir, exist_ok=True)
        output_path = os.path.join(self.output_dir, f"{split}.pkl")
        with open(output_path, 'wb') as f:
            pickle.dump(data, f)

        print(
            f"Saved {split} pkl to {output_path} with {len(data['Id'])} samples. "
            f"Filtered out {filtered_count} samples from {original_count}."
        )


def get_args():
    parser = argparse.ArgumentParser(description='Prepare AMG dataset pkl files')
    parser.add_argument('--images_dir', type=str, required=True, help='图片所在目录')
    parser.add_argument('--json_dir', type=str, required=True, help='包含 train/val/test.json 的总目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出 pkl 的目录')
    return parser.parse_args()


def main():
    args = get_args()
    processor = AMGDataProcessor(
        images_dir=args.images_dir,
        json_dir=args.json_dir,
        output_dir=args.output_dir,
    )

    for split in ['train', 'val', 'test']:
        processor.build_pkl(split)


if __name__ == '__main__':
    main()

#  python ./src/preprocess/amg.py --images_dir data/raw/amg/images --json_dir data/raw/amg/ --output_dir data/processed/amg/raw/