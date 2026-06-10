import copy
import os
import pickle
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import random
from random import random as rand
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm
from torchvision import transforms
import re
from torchvision.transforms.functional import hflip, resize

try:
    import albumentations as A
except ImportError:
    A = None

try:
    import cv2
except ImportError:
    cv2 = None

CanonicalRecord = Dict[str, Any]
RelayExample = Dict[str, Any]


# =========================
# Shared utilities
# =========================

def load_pickle(path: str) -> Any:
    with open(path, "rb") as file:
        try:
            return pickle.load(file)
        except UnicodeDecodeError:
            file.seek(0)
            return pickle.load(file, encoding="latin1")


def normalize_name(name: str) -> str:
    return str(name).strip().lower()


def validate_required_path(path: str, field_name: str) -> None:
    if not path:
        raise ValueError(f"{field_name} must not be empty")


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# =========================
# n -> 1: dataset -> canonical
# =========================

def _load_weibo_to_canonical(data_path: str, image_path: str) -> List[CanonicalRecord]:
    data = load_pickle(data_path)

    required_keys = {"post_id", "image_name", "text", "label"}
    missing_keys = required_keys - set(data.keys())
    if missing_keys:
        raise KeyError(f"Missing keys in processed weibo data: {sorted(missing_keys)}")

    post_ids = data["post_id"]
    image_names = data["image_name"]
    texts = data["text"]
    labels = data["label"]

    total = len(post_ids)
    records: List[CanonicalRecord] = []

    for index in range(total):
        records.append(
            {
                "id": post_ids[index],
                "text": texts[index],
                "label": _safe_int(labels[index]),
                "image_path": os.path.join(image_path, image_names[index]),
                "dataset_name": "weibo",
            }
        )

    return records


def _load_amg_to_canonical(data_path: str, image_path: str) -> List[CanonicalRecord]:
    data = load_pickle(data_path)

    required_keys = {"Id", "image_name", "content", "label"}
    missing_keys = required_keys - set(data.keys())
    if missing_keys:
        raise KeyError(f"Missing keys in processed amg data: {sorted(missing_keys)}")

    ids = data["Id"]
    image_names = data["image_name"]
    contents = data["content"]
    labels = data["label"]

    total = len(ids)
    if not (len(image_names) == len(contents) == len(labels) == total):
        raise ValueError(
            "Processed amg data fields must share the same length: "
            f"id={len(ids)}, image={len(image_names)}, text={len(contents)}, label={len(labels)}"
        )

    records: List[CanonicalRecord] = []
    for index in range(total):
        raw_image_name = str(image_names[index]).strip()
        resolved_image_path = (
            raw_image_name
            if os.path.isabs(raw_image_name)
            else os.path.join(image_path, raw_image_name)
        )
        label = _safe_int(labels[index])
        label = 0 if label == 0 else 1
        records.append(
            {
                "id": ids[index],
                "text": " ".join(str(contents[index]).split()[:1024]),
                "label": label,
                "image_path": resolved_image_path,
                "dataset_name": "amg",
            }
        )

    return records


def _load_pheme_to_canonical(data_path: str, image_path: str) -> List[CanonicalRecord]:
    data = load_pickle(data_path)

    required_keys = {"id", "image_name", "text", "label"}
    missing_keys = required_keys - set(data.keys())
    if missing_keys:
        raise KeyError(f"Missing keys in processed pheme data: {sorted(missing_keys)}")

    ids = data["id"]
    image_names = data["image_name"]
    texts = data["text"]
    labels = data["label"]

    total = len(ids)
    if not (len(image_names) == len(texts) == len(labels) == total):
        raise ValueError(
            "Processed pheme data fields must share the same length: "
            f"id={len(ids)}, image={len(image_names)}, text={len(texts)}, label={len(labels)}"
        )

    records: List[CanonicalRecord] = []
    for index in range(total):
        raw_image_name = str(image_names[index]).strip()
        resolved_image_path = (
            raw_image_name
            if os.path.isabs(raw_image_name)
            else os.path.join(image_path, raw_image_name)
        )
        records.append(
            {
                "id": ids[index],
                "text": texts[index],
                "label": _safe_int(labels[index]),
                "image_path": resolved_image_path,
                "dataset_name": "pheme",
            }
        )

    return records


def _load_twitter_to_canonical(data_path: str, image_path: str) -> List[CanonicalRecord]:
    data = load_pickle(data_path)

    texts = data.get("text")
    if texts is None:
        texts = data.get("tweet")

    labels = data.get("label")

    image_names = data.get("image_name")
    if image_names is None:
        image_names = data.get("image_path")
    if image_names is None:
        image_names = data.get("images")

    post_ids = data.get("id")
    if post_ids is None:
        post_ids = data.get("post_id")
    if post_ids is None and texts is not None:
        post_ids = list(range(len(texts)))

    missing_keys = []
    if post_ids is None:
        missing_keys.append("id|post_id")
    if image_names is None:
        missing_keys.append("image_name|image_path|images")
    if texts is None:
        missing_keys.append("text|tweet")
    if labels is None:
        missing_keys.append("label")
    if missing_keys:
        raise KeyError(f"Missing keys in processed twitter data: {missing_keys}")

    total = len(post_ids)
    if len(image_names) != total or len(texts) != total or len(labels) != total:
        raise ValueError(
            "Processed twitter data fields must share the same length: "
            f"id={len(post_ids)}, image={len(image_names)}, text={len(texts)}, label={len(labels)}"
        )

    records: List[CanonicalRecord] = []
    for index in range(total):
        raw_image_name = str(image_names[index]).strip().split("|")[0].strip()
        resolved_image_path = (
            raw_image_name
            if os.path.isabs(raw_image_name)
            else os.path.join(image_path, raw_image_name)
        )

        records.append(
            {
                "id": post_ids[index],
                "text": texts[index],
                "label": _safe_int(labels[index]),
                "image_path": resolved_image_path,
                "dataset_name": "twitter",
            }
        )

    return records


def _resolve_dataset_loader_name(dataset_name: str) -> str:
    normalized = normalize_name(dataset_name)
    return normalized


CANONICAL_DATASET_LOADERS: Dict[str, Callable[[str, str], List[CanonicalRecord]]] = {
    "weibo": _load_weibo_to_canonical,
    "twitter": _load_twitter_to_canonical,
    "amg": _load_amg_to_canonical,
    "pheme": _load_pheme_to_canonical,
}


def ensure_canonical_records(records: List[CanonicalRecord]) -> None:
    required_fields = {"id", "text", "label", "image_path", "dataset_name"}
    for index, record in enumerate(records):
        missing_fields = required_fields - set(record.keys())
        if missing_fields:
            raise KeyError(
                f"Canonical record at index {index} is missing fields: {sorted(missing_fields)}"
            )


def load_canonical_dataset(
        data_path: str,
        image_path: str,
        dataset_name: str,
) -> List[CanonicalRecord]:
    validate_required_path(data_path, "data_path")
    validate_required_path(image_path, "image_path")
    validate_required_path(dataset_name, "dataset_name")

    normalized_dataset_name = normalize_name(dataset_name)
    loader_name = _resolve_dataset_loader_name(normalized_dataset_name)
    loader = CANONICAL_DATASET_LOADERS.get(loader_name)
    if loader is None:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    records = loader(data_path=data_path, image_path=image_path)
    ensure_canonical_records(records)

    return records


# =========================
# 1 -> m: canonical -> baseline payload
# =========================

class MIMoEDataProcessor:
    class _MIMoEDataOutputType(Dataset):

        def __init__(self, *columns):
            if not columns:
                raise ValueError("MIMoE output dataset requires at least one column")

            lengths = {len(column) for column in columns}
            if len(lengths) != 1:
                raise ValueError(f"MIMoE output columns must share the same length, got {sorted(lengths)}")

            self.columns = columns
            self.length = lengths.pop()

            labels = columns[3]
            if isinstance(labels, torch.Tensor):
                labels_np = labels.detach().cpu().numpy()
            else:
                labels_np = np.asarray(labels)
            fake_news_num = int(np.sum(labels_np))
            total = max(1, len(labels_np))
            self.thresh = (total - fake_news_num) / total
            self.pos_weight = torch.tensor((total - fake_news_num) / max(1, fake_news_num), dtype=torch.float32)

        def __len__(self):
            return self.length

        def __getitem__(self, idx):
            return tuple(column[idx] for column in self.columns)

    def __init__(
            self,
            dataset_name: str = "weibo",
            image_size: int = 224,
    ):
        self.dataset_name = normalize_name(dataset_name)
        self.image_size = int(image_size)
        self.resize_and_to_tensor = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

        self.transform_just_resize = A.Compose(
            [A.Resize(always_apply=True, height=image_size, width=image_size)]
        )
        self.transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.ElasticTransform(p=0.5),
                A.OneOf(
                    [
                        A.RGBShift(always_apply=False, p=0.25),
                    ]
                ),
                A.OneOf(
                    [
                        A.GaussNoise(always_apply=False, p=0.2),
                        A.ISONoise(always_apply=False, p=0.2),
                    ]
                ),
                A.Resize(always_apply=True, height=image_size, width=image_size),
            ]
        )

    def build_mimoe_examples(self, canonical_records):
        examples = []
        for record in canonical_records:
            examples.append(
                {
                    **record,
                    "category": 0,
                }
            )
        return examples

    def load_mimoe_examples(self, data_path: str, image_path: str, dataset_name: str):
        canonical_records = load_canonical_dataset(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_mimoe_examples(canonical_records)

    def load_mimoe_dataset(self, data_path, image_path, dataset_name):
        examples = self.load_mimoe_examples(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_mimoe_dataset(examples=examples)

    def get_mimoe_dataset(
            self,
            data_path,
            image_path,
            dataset_name,
            clip_model_name=None,
            word_token_length=197,
            clip_max_length=77,
    ):
        dataset, gt_paths = self.load_mimoe_dataset(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        collator = self.build_collator(
            dataset_name=dataset_name,
            tokenizer_name=clip_model_name,
            clip_model_name=clip_model_name,
            word_token_length=word_token_length,
            clip_max_length=clip_max_length,
        )
        return dataset, gt_paths, collator

    def build_collator(
            self,
            dataset_name,
            tokenizer_name=None,
            clip_model_name=None,
            word_token_length=197,
            clip_max_length=77,
    ):
        normalized_dataset_name = normalize_name(dataset_name)
        token_max_len = int(word_token_length)
        clip_max_len = int(clip_max_length)

        from transformers import AutoProcessor, AutoTokenizer

        if not tokenizer_name:
            tokenizer_name = "bert-base-chinese" if normalized_dataset_name.startswith("weibo") else "bert-base-uncased"

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        clip_processor = None
        if clip_model_name:
            clip_processor = AutoProcessor.from_pretrained(clip_model_name)
        elif normalized_dataset_name.startswith("weibo"):
            from transformers import ChineseCLIPImageProcessor
            clip_processor = ChineseCLIPImageProcessor(do_rescale=False, do_resize=False)
        else:
            clip_processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch16")

        def collate_fn(data):
            sents = [item[0] for item in data]
            image = [item[1] for item in data]
            image_aug = [item[2] for item in data]
            labels = [item[3] for item in data]
            category = [item[4] for item in data]
            gt_paths = [item[5] if len(item) > 5 else "" for item in data]

            token_data = tokenizer.batch_encode_plus(
                batch_text_or_text_pairs=sents,
                truncation=True,
                padding="max_length",
                max_length=token_max_len,
                return_tensors="pt",
                return_length=True,
            )

            input_ids = token_data["input_ids"]
            attention_mask = token_data["attention_mask"]
            token_type_ids = token_data.get("token_type_ids")
            if token_type_ids is None:
                token_type_ids = torch.zeros_like(input_ids)

            image = torch.stack(image)
            image_aug = torch.stack(image_aug)
            labels = torch.LongTensor(labels)
            category = torch.LongTensor(category)

            clip_inputs = {}
            if clip_processor is not None:
                if normalized_dataset_name.startswith("weibo"):
                    if hasattr(clip_processor, "preprocess"):
                        clip_inputs = clip_processor.preprocess(images=image, return_tensors="pt")
                    elif hasattr(clip_processor, "image_processor") and hasattr(clip_processor.image_processor,
                                                                                "preprocess"):
                        clip_inputs = clip_processor.image_processor.preprocess(images=image, return_tensors="pt")
                    else:
                        clip_inputs = clip_processor(images=image, return_tensors="pt")
                else:
                    clip_inputs = clip_processor(
                        text=sents,
                        images=image,
                        truncation=True,
                        padding="max_length",
                        max_length=clip_max_len,
                        return_tensors="pt",
                        return_length=True,
                    )

            return (
                (input_ids, attention_mask, token_type_ids),
                (image, image_aug, labels, category, sents),
                clip_inputs,
                gt_paths,
            )

        return collate_fn

    def build_mimoe_dataset(self, examples):
        if self.dataset_name.startswith("weibo"):
            return self._build_chinese_mimoe_dataset(examples)
        return self._build_english_mimoe_dataset(examples)

    def _build_chinese_mimoe_dataset(self, examples):
        content = [example["text"] for example in examples]
        label = [example["label"] for example in examples]
        gt_paths = [example["image_path"] for example in examples]
        img_gts = []
        img_gt_augments = []
        for example in tqdm(examples, desc=f"Building MIMoE dataset ({self.dataset_name})"):
            gt_path = example["image_path"]
            img_gt = cv2.imread(gt_path, cv2.IMREAD_COLOR) if cv2 is not None else None
            if img_gt is None:
                with Image.open(gt_path) as pil_image:
                    # Keep cv2 branch semantics (BGR HWC uint8) for downstream processing.
                    img_gt = np.array(pil_image.convert("RGB"))[:, :, ::-1]
            if img_gt.ndim == 2:
                img_gt = np.expand_dims(img_gt, axis=2)
            # some images have 4 channels
            if img_gt.shape[2] > 3:
                img_gt = img_gt[:, :, :3]

            img_gt = self.channel_convert(
                img_gt.shape[2], "RGB", [img_gt]
            )[0]

            try:
                img_gt_augment = self.transform_just_resize(image=copy.deepcopy(img_gt))[
                    "image"
                ]
            except TypeError:
                img_gt_augment = copy.deepcopy(img_gt)

            img_gt = self.transform_just_resize(image=copy.deepcopy(img_gt))["image"]
            img_gt = img_gt.astype(np.float32) / 255.0
            img_gt_augment = img_gt_augment.astype(np.float32) / 255.0

            # BGR to RGB, HWC to CHW, numpy to tensor
            if img_gt.shape[2] == 3:
                img_gt = img_gt[:, :, [2, 1, 0]]
            if img_gt_augment.shape[2] == 3:
                img_gt_augment = img_gt_augment[:, :, [2, 1, 0]]

            img_gt = torch.from_numpy(
                np.ascontiguousarray(np.transpose(img_gt, (2, 0, 1)))
            ).float()
            img_gt_augment = torch.from_numpy(
                np.ascontiguousarray(np.transpose(img_gt_augment, (2, 0, 1)))
            ).float()
            img_gts.append(img_gt)
            img_gt_augments.append(img_gt_augment)

        categories = [example.get("category", 0) for example in examples]
        return self._MIMoEDataOutputType(content, img_gts, img_gt_augments, label, categories, gt_paths), gt_paths

    def _build_english_mimoe_dataset(self, examples):
        content = [example["text"] for example in examples]
        label = [example["label"] for example in examples]
        gt_paths = [example["image_path"] for example in examples]
        img_gts = []
        gt_size = self.image_size
        for example in tqdm(examples, desc=f"Building MIMoE dataset ({self.dataset_name})"):
            gt_path = example["image_path"]
            img_gt = cv2.imread(gt_path, cv2.IMREAD_COLOR) if cv2 is not None else None
            if img_gt is None:
                img_gt = Image.open(gt_path)
                img_gt = self.resize_and_to_tensor(img_gt).float()
                if img_gt.shape[0] == 1:
                    img_gt = img_gt.expand(3, -1, -1)
                elif img_gt.shape[0] == 4:
                    img_gt = img_gt[:3, :, :]
            else:
                img_gt = img_gt.astype(np.float32) / 255.0
                if img_gt.ndim == 2:
                    img_gt = np.expand_dims(img_gt, axis=2)
                if img_gt.shape[2] > 3:
                    img_gt = img_gt[:, :, :3]
                img_gt = self.channel_convert(img_gt.shape[2], "RGB", [img_gt])[0]
                img_gt = cv2.resize(
                    np.copy(img_gt),
                    (gt_size, gt_size),
                    interpolation=cv2.INTER_LINEAR,
                )
                if img_gt.shape[2] == 3:
                    img_gt = img_gt[:, :, [2, 1, 0]]

                img_gt = torch.from_numpy(
                    np.ascontiguousarray(np.transpose(img_gt, (2, 0, 1)))
                ).float()
            img_gts.append(img_gt)
        categories = [example.get("category", 0) for example in examples]
        return self._MIMoEDataOutputType(content, img_gts, img_gts, label, categories, gt_paths), gt_paths

    def bgr2ycbcr(self, img, only_y=True):
        '''bgr version of rgb2ycbcr
        only_y: only return Y channel
        Input:
            uint8, [0, 255]
            float, [0, 1]
        '''
        in_img_type = img.dtype
        img.astype(np.float32)
        if in_img_type != np.uint8:
            img *= 255.
        # convert
        if only_y:
            rlt = np.dot(img, [24.966, 128.553, 65.481]) / 255.0 + 16.0
        else:
            rlt = np.matmul(img, [[24.966, 112.0, -18.214], [128.553, -74.203, -93.786],
                                  [65.481, -37.797, 112.0]]) / 255.0 + [16, 128, 128]
        if in_img_type == np.uint8:
            rlt = rlt.round()
        else:
            rlt /= 255.
        return rlt.astype(in_img_type)

    def channel_convert(self, in_c, tar_type, img_list):
        # conversion among BGR, gray and y
        if in_c == 3 and tar_type == 'gray':  # BGR to gray
            gray_list = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in img_list]
            return [np.expand_dims(img, axis=2) for img in gray_list]
        elif in_c == 3 and tar_type == 'y':  # BGR to y
            y_list = [self.bgr2ycbcr(img, only_y=True) for img in img_list]
            return [np.expand_dims(img, axis=2) for img in y_list]
        elif in_c == 1 and tar_type == 'RGB':  # gray/y to BGR
            return [cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) for img in img_list]
        else:
            return img_list

    @staticmethod
    def move_clip_inputs_to_device(clip_inputs, device):
        if clip_inputs is None:
            return clip_inputs
        if isinstance(clip_inputs, dict):
            moved = {}
            for key, value in clip_inputs.items():
                moved[key] = value.to(device) if torch.is_tensor(value) else value
            return moved
        if hasattr(clip_inputs, "to"):
            return clip_inputs.to(device)
        return clip_inputs


class MTSDataProcessor:
    class _MTSDataOutputType(Dataset):

        def __init__(self, *columns):
            if not columns:
                raise ValueError("MTS output dataset requires at least one column")

            lengths = {len(column) for column in columns}
            if len(lengths) != 1:
                raise ValueError(f"MTS output columns must share the same length, got {sorted(lengths)}")

            self.columns = columns
            self.length = lengths.pop()

        def __len__(self):
            return self.length

        def __getitem__(self, idx):
            return tuple(column[idx] for column in self.columns)

    def __init__(self, dataset_name: str = "weibo", image_size: int = 224):
        self.dataset_name = normalize_name(dataset_name)
        self.image_size = int(image_size)
        self.image_transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def build_mts_examples(self, canonical_records):
        examples = []
        for record in canonical_records:
            examples.append(
                {
                    **record,
                }
            )
        return examples

    def load_mts_examples(self, data_path: str, image_path: str, dataset_name: str):
        canonical_records = load_canonical_dataset(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_mts_examples(canonical_records)

    def load_mts_dataset(self, data_path: str, image_path: str, dataset_name: str):
        examples = self.load_mts_examples(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_mts_dataset(examples=examples), examples

    def build_mts_dataset(self, examples):
        texts = []
        images = []
        labels = []

        for example in tqdm(examples, desc=f"Building MTS dataset ({self.dataset_name})"):
            texts.append(self.resolve_text(example))
            images.append(self._load_image_tensor(example["image_path"]))
            labels.append(_safe_int(example["label"]))

        return self._MTSDataOutputType(
            texts,
            torch.stack(images),
            torch.tensor(labels, dtype=torch.long),
        )

    def resolve_text(self, example):
        return str(example.get("text", ""))

    def _load_image_tensor(self, image_path: str):
        resolved_image_path = os.path.abspath(os.fspath(image_path))
        if not os.path.exists(resolved_image_path):
            raise FileNotFoundError(f"MTS image does not exist: {resolved_image_path}")

        with Image.open(resolved_image_path) as image_file:
            return self.image_transform(image_file.convert("RGB"))


class FAKDataProcessor:
    class _FAKDataOutputType(Dataset):

        def __init__(self, *columns):
            if not columns:
                raise ValueError("FAK output dataset requires at least one column")

            lengths = {len(column) for column in columns}
            if len(lengths) != 1:
                raise ValueError(f"FAK output columns must share the same length, got {sorted(lengths)}")

            self.columns = columns
            self.length = lengths.pop()

        def __len__(self):
            return self.length

        def __getitem__(self, idx):
            return tuple(column[idx] for column in self.columns)

        def collate(self, instances):
            images = []
            texts = []
            class_names = []
            masks = []
            captions = []
            fake_image_boxs = []
            fake_text_pos_list = []

            for instance in instances:
                images.append(instance[0])
                texts.append(instance[1])
                class_names.append(instance[2])
                masks.append(instance[8])
                captions.append(instance[3])
                fake_image_boxs.append(instance[4])
                fake_text_pos_list.append(instance[5])

            return dict(
                images=images,
                texts=texts,
                class_names=class_names,
                masks=masks,
                captions=captions,
                fake_image_boxs=fake_image_boxs,
                fake_text_pos_list=fake_text_pos_list,
            )

    def __init__(self, config, transform, is_train):
        self.dataset_name = normalize_name(config["dataset_name"])
        self.image_size = int(config["image_size"])
        self.image_transform = transform
        self.max_words = int(config["max_words"])
        self.image_res = int(config["image_res"])
        self.is_train = is_train
        self.describe_temple = "The following are multiple choice questions about fake news detection. \n\nThe caption of news is: "
        self.describe_ques_latter = ". The identity and emotion of the face, and the semantic and sentiment of the text should not be manipulated. Question: Is there any fake face or fake words in the news?\nA. Yes\nB. No\nThe answer is:"
        self.describles_answ = {0: "B. No.", 1: "A. Yes."}

    def build_fak_examples(self, canonical_records):
        examples = []
        for record in canonical_records:
            examples.append(
                {
                    **record,
                    "fake_image_box": torch.tensor([0, 0, 0, 0], dtype=torch.float),
                    "fake_text_pos": []
                }
            )
        return examples

    def load_fak_examples(self, data_path: str, image_path: str, dataset_name: str):
        canonical_records = load_canonical_dataset(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_fak_examples(canonical_records)

    def load_fak_dataset(self, data_path: str, image_path: str, dataset_name: str):
        examples = self.load_fak_examples(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_fak_dataset(examples=examples)

    def build_fak_dataset(self, examples):
        conversations = []
        images = []
        labels = []
        captions = []
        fake_image_boxs = []
        fake_text_pos_lists = []
        Ws = []
        Hs = []
        masks = []
        mask = np.zeros((self.image_res, self.image_res, 1))
        mask = torch.tensor(mask[None, ..., 0]).float()

        for example in tqdm(examples, desc=f"Building FAK dataset ({self.dataset_name})"):
            caption = self.resolve_text(example)
            label = example["label"]
            image_path = example["image_path"]
            fake_image_box = example["fake_image_box"]
            fake_text_pos = example.get("fake_text_pos", [])

            conversation = []
            conversation.append(
                {"from": "human", "value": self.describe_temple + caption + self.describe_ques_latter})
            conversation.append({"from": "gpt", "value": self.describles_answ[label]})

            fake_text_pos_list = torch.zeros(self.max_words)
            for i in fake_text_pos:
                if i < self.max_words:
                    fake_text_pos_list[i] = 1

            image, W, H = self._load_image_tensor(image_path)

            images.append(image)
            conversations.append(conversation)
            labels.append(_safe_int(label))
            captions.append(caption)
            fake_image_boxs.append(fake_image_box)
            fake_text_pos_lists.append(fake_text_pos_list)
            Ws.append(W)
            Hs.append(H)
            masks.append(mask)

        return self._FAKDataOutputType(
            images,
            conversations,
            labels,
            captions,
            fake_image_boxs,
            fake_text_pos_lists,
            Ws,
            Hs,
            masks,
        )

    def resolve_text(self, example):
        caption = example["text"]
        caption = re.sub(
            r"([,.'!?\"()*#:;~])",
            '',
            caption.lower(),
        ).replace('-', ' ').replace('/', ' ').replace('<person>', 'person')

        caption = re.sub(
            r"\s{2,}",
            ' ',
            caption,
        )
        caption = caption.rstrip('\n')
        caption = caption.strip(' ')

        # truncate caption
        caption_words = caption.split(' ')
        if len(caption_words) > self.max_words:
            caption = ' '.join(caption_words[:self.max_words])
        return caption

    def _load_image_tensor(self, image_path: str):
        from PIL import ImageFile
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        Image.MAX_IMAGE_PIXELS = None
        resolved_image_path = os.path.abspath(os.fspath(image_path))
        if not os.path.exists(resolved_image_path):
            raise FileNotFoundError(f"FAK image does not exist: {resolved_image_path}")

        with Image.open(resolved_image_path) as image_file:
            image_file = image_file.convert("RGB")
            W, H = image_file.size
            if self.is_train:
                if rand() < 0.5:
                    image_file = hflip(image_file)
            image_file = resize(image_file, [self.image_res, self.image_res], interpolation=Image.BICUBIC)
            return self.image_transform(image_file), W, H


class QwenDataProcessor:
    class _QwenDataOutputType(Dataset):

        def __init__(self, is_cn, processor, *columns):
            if not columns:
                raise ValueError("Qwen output dataset requires at least one column")

            lengths = {len(column) for column in columns}
            if len(lengths) != 1:
                raise ValueError(f"Qwen output columns must share the same length, got {sorted(lengths)}")

            self.columns = columns
            self.length = lengths.pop()
            self.is_cn = is_cn
            self.processor = processor
            if self.is_cn:
                # 中文的真和假
                self.true_id = self.processor.tokenizer("真", add_special_tokens=False).input_ids[0]
                self.false_id = self.processor.tokenizer("假", add_special_tokens=False).input_ids[0]
            else:
                # 英文的 true 和 false
                self.true_id = self.processor.tokenizer("Real", add_special_tokens=False).input_ids[0]
                self.false_id = self.processor.tokenizer("Fake", add_special_tokens=False).input_ids[0]

        def __len__(self):
            return self.length

        def __getitem__(self, idx):
            return tuple(column[idx] for column in self.columns)

        def collate_fn(self, instances):
            data, labels = zip(*instances)
            texts = [ex["prompt"] for ex in data]
            imgs = [ex["multi_modal_data"]["image"] for ex in data]
            encodings = self.processor(
                text=texts,
                images=imgs,
                return_tensors="pt",
                padding=True,
            )
            prompt_input_ids = encodings.input_ids  # [B, L1]

            # 构造单-token 的 label_ids [B, 1]
            label_ids = torch.tensor(
                [[self.true_id] if l == 0 else [self.false_id] for l in labels],
                dtype=torch.long
            )
            # 构造 labels: prompt 部分为 -100 忽略，label 部分为真实 id
            prompt_labels = torch.full_like(prompt_input_ids, -100)[:, 1:]  # [B, L1-1]
            label_ids_tensor = torch.cat([prompt_labels, label_ids], dim=1)  # [B, L1]

            return encodings, labels, label_ids_tensor

    def __init__(self, dataset_name, image_size, model_path):
        self.dataset_name = normalize_name(dataset_name)
        # self.image_size = image_size
        self.model_path = model_path
        self.min_pixels = 4 * 32 * 32
        self.max_pixels = 256 * 32 * 32
        self.is_cn = self.dataset_name.startswith("weibo")
        model_name = model_path.split("/")[-1]
        if model_name.startswith("Qwen3.5"):
            self.model_type = "Qwen3.5"
        else:
            self.model_type = "Qwen3_VL"
        if self.is_cn:
            self.prompt_template = """作为一位顶尖新闻专家，请基于所提供的图片和文本，判定给定新闻是否为虚假新闻。
文字: {text}

请回复：真/假。
"""
        else:
            self.prompt_template = """As a top-tier news expert, please determine whether the given news is fake based on the provided image and text.
Text: {text}

Please reply with: Real/Fake.
"""
        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path, padding_side="left",
                                                       use_fast=True,
                                                       min_pixels=self.min_pixels,
                                                       max_pixels=self.max_pixels, )

    def build_qwen_examples(self, canonical_records):
        examples = []
        for record in canonical_records:
            examples.append(
                {
                    **record,
                }
            )
        return examples

    def load_qwen_examples(self, data_path: str, image_path: str, dataset_name: str):
        canonical_records = load_canonical_dataset(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_qwen_examples(canonical_records)

    def load_qwen_dataset(self, data_path: str, image_path: str, dataset_name: str):
        examples = self.load_qwen_examples(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_qwen_dataset(examples=examples)

    def build_qwen_dataset(self, examples):
        data_items = []
        labels = []
        for example in tqdm(examples, desc=f"Building Qwen dataset ({self.dataset_name})"):
            text = example["text"]
            image_path = example["image_path"]

            prompt = self.prompt_template.format(text=text)
            image = self._load_image_tensor(image_path)
            message = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": image,
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            if self.model_type == "Qwen3_5":
                message = self.processor.apply_chat_template([message], tokenize=False, add_generation_prompt=True,
                                                             enable_thinking=False)
            else:
                message = self.processor.apply_chat_template([message], tokenize=False, add_generation_prompt=True)
            data_item = {
                "prompt": message[0],
                "multi_modal_data": {"image": image},
            }
            label = example["label"]
            data_items.append(data_item)
            labels.append(label)
        return self._QwenDataOutputType(
            self.is_cn,
            self.processor,
            data_items,
            torch.tensor(labels, dtype=torch.long),
        )

    def resolve_text(self, example):
        return example["text"]

    def _load_image_tensor(self, image_path: str):
        resolved_image_path = os.path.abspath(os.fspath(image_path))
        if not os.path.exists(resolved_image_path):
            raise FileNotFoundError(f"Qwen image does not exist: {resolved_image_path}")

        with Image.open(resolved_image_path) as image_file:
            return image_file.convert("RGB")


class GemmaDataProcessor:
    class _GemmaDataOutputType(Dataset):

        def __init__(self, is_cn, processor, *columns):
            if not columns:
                raise ValueError("Qwen output dataset requires at least one column")

            lengths = {len(column) for column in columns}
            if len(lengths) != 1:
                raise ValueError(f"Qwen output columns must share the same length, got {sorted(lengths)}")

            self.columns = columns
            self.length = lengths.pop()
            self.is_cn = is_cn
            self.processor = processor
            if self.is_cn:
                # 中文的真和假
                self.true_id = self.processor.tokenizer("真", add_special_tokens=False).input_ids[0]
                self.false_id = self.processor.tokenizer("假", add_special_tokens=False).input_ids[0]
            else:
                # 英文的 true 和 false
                self.true_id = self.processor.tokenizer("Real", add_special_tokens=False).input_ids[0]
                self.false_id = self.processor.tokenizer("Fake", add_special_tokens=False).input_ids[0]

        def __len__(self):
            return self.length

        def __getitem__(self, idx):
            return tuple(column[idx] for column in self.columns)

        def collate_fn(self, instances):
            prompts, labels = zip(*instances)
            batch_inputs = self.processor.apply_chat_template(prompts, tokenize=True, return_dict=True,
                                                           return_tensors="pt", add_generation_prompt=True,
                                                           enable_thinking=False)
            prompt_input_ids = batch_inputs["input_ids"]  # [B, L]

            # 构造单-token 的 label_ids [B, 1]
            label_ids = torch.tensor(
                [[self.true_id] if l == 0 else [self.false_id] for l in labels],
                dtype=torch.long,
                device=prompt_input_ids.device,
            )
            # 构造 labels: prompt 部分为 -100 忽略，label 部分为真实 id
            prompt_labels = torch.full_like(prompt_input_ids, -100)[:, 1:]  # [B, L-1]
            label_ids_tensor = torch.cat([prompt_labels, label_ids], dim=1)  # [B, L]

            return batch_inputs, torch.tensor(labels, dtype=torch.long), label_ids_tensor

    def __init__(self, dataset_name, image_size, model_path):
        self.dataset_name = normalize_name(dataset_name)
        # self.image_size = image_size
        self.model_path = model_path
        self.is_cn = self.dataset_name.startswith("weibo")
        if self.is_cn:
            self.prompt_template = """作为一位顶尖新闻专家，请基于所提供的图片和文本，判定给定新闻是否为虚假新闻。
文字: {text}

请回复：真/假。
"""
        else:
            self.prompt_template = """As a top-tier news expert, please determine whether the given news is fake based on the provided image and text.
Text: {text}

Please reply with: Real/Fake.
"""
        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path, padding_side="left",
                                                       use_fast=True, max_soft_tokens=280)

    def build_gemma_examples(self, canonical_records):
        examples = []
        for record in canonical_records:
            examples.append(
                {
                    **record,
                }
            )
        return examples

    def load_gemma_examples(self, data_path: str, image_path: str, dataset_name: str):
        canonical_records = load_canonical_dataset(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_gemma_examples(canonical_records)

    def load_gemma_dataset(self, data_path: str, image_path: str, dataset_name: str):
        examples = self.load_gemma_examples(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_gemma_dataset(examples=examples)

    def build_gemma_dataset(self, examples):
        messages = []
        labels = []
        for example in tqdm(examples, desc=f"Building Gemma dataset ({self.dataset_name})"):
            text = example["text"]
            image_path = example["image_path"]

            prompt = self.prompt_template.format(text=text)
            image = self._load_image_tensor(image_path)
            message = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": image,
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            label = example["label"]
            messages.append(message)
            labels.append(label)
        return self._GemmaDataOutputType(
            self.is_cn,
            self.processor,
            messages,
            torch.tensor(labels, dtype=torch.long),
        )

    def resolve_text(self, example):
        return example["text"]

    def _load_image_tensor(self, image_path: str):
        resolved_image_path = os.path.abspath(os.fspath(image_path))
        if not os.path.exists(resolved_image_path):
            raise FileNotFoundError(f"Gemma image does not exist: {resolved_image_path}")

        with Image.open(resolved_image_path) as image_file:
            return image_file.convert("RGB")


class CFFNDataProcessor:
    class _CFFNDataOutputType(Dataset):

        def __init__(self, *columns):
            if not columns:
                raise ValueError("CFFN output dataset requires at least one column")

            lengths = {len(column) for column in columns}
            if len(lengths) != 1:
                raise ValueError(f"CFFN output columns must share the same length, got {sorted(lengths)}")

            self.columns = columns
            self.length = lengths.pop()

        def __len__(self):
            return self.length

        def __getitem__(self, idx):
            return tuple(column[idx] for column in self.columns)

    def __init__(self, args, dataset_name: str = "weibo", image_size: int = 224):
        self.dataset_name = normalize_name(dataset_name)
        self.image_size = int(image_size)
        self.is_cn = self.dataset_name.startswith("weibo")
        self.max_words = args.max_words
        from transformers import BertTokenizer
        self.tokenizer = BertTokenizer.from_pretrained(args.bert_path)
        if self.is_cn:
            self.image_transform = transforms.Compose([
                transforms.Resize(self.image_size),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            self.image_transform = transforms.Compose([
                transforms.Resize(self.image_size + 32),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize([0.454, 0.440, 0.423], [0.282, 0.278, 0.278])
            ])

    def build_cffn_examples(self, canonical_records):
        examples = []
        for record in canonical_records:
            examples.append(
                {
                    **record,
                }
            )
        return examples

    def load_cffn_examples(self, data_path: str, image_path: str, dataset_name: str):
        canonical_records = load_canonical_dataset(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_cffn_examples(canonical_records)

    def load_cffn_dataset(self, data_path: str, image_path: str, dataset_name: str):
        examples = self.load_cffn_examples(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_cffn_dataset(examples=examples)

    def build_cffn_dataset(self, examples):
        input_ids = []
        attention_mask = []
        token_type_ids = []
        images = []
        labels = []
        path_tensors = []

        for example in tqdm(examples, desc=f"Building CFFN dataset ({self.dataset_name})"):
            encodings = self.resolve_text(example)
            label = _safe_int(example["label"])
            path_tensor = torch.tensor([1.0, 0.0]) if label == 0 else torch.tensor([0.0, 1.0])

            path_tensors.append(path_tensor)
            input_ids.append(encodings.input_ids.flatten().clone().detach().type(torch.LongTensor))
            attention_mask.append(encodings.attention_mask.flatten().clone().detach().type(torch.LongTensor))
            token_type_ids.append(encodings.token_type_ids.flatten().clone().detach().type(torch.LongTensor))
            labels.append(torch.tensor(label))
            images.append(self._load_image_tensor(example["image_path"]))

        return self._CFFNDataOutputType(
            input_ids,
            attention_mask,
            token_type_ids,
            images,
            labels,
            path_tensors,
        )

    def resolve_text(self, example):
        text = example["text"]
        resolve_text = self.tokenizer.encode_plus(text, add_special_tokens=True, padding='max_length', truncation=True,
                                                  max_length=self.max_words, return_tensors='pt')
        return resolve_text

    def _load_image_tensor(self, image_path: str):
        resolved_image_path = os.path.abspath(os.fspath(image_path))
        if not os.path.exists(resolved_image_path):
            raise FileNotFoundError(f"CFFN image does not exist: {resolved_image_path}")

        with Image.open(resolved_image_path) as image_file:
            return self.image_transform(image_file.convert("RGB"))


class TestIterationDataProcessor:
    class _TestIterationDataOutputType(Dataset):

        def __init__(self, *columns):
            if len(columns) != 3:
                raise ValueError("TestIteration output dataset requires features, labels, and metadata columns")

            lengths = {len(column) for column in columns}
            if len(lengths) != 1:
                raise ValueError(f"TestIteration output columns must share the same length, got {sorted(lengths)}")

            features, labels, metadata = columns
            if not torch.is_tensor(features):
                features = torch.tensor(features, dtype=torch.float32)
            if not torch.is_tensor(labels):
                labels = torch.tensor(labels, dtype=torch.long)
            if features.ndim != 2:
                raise ValueError(f"TestIteration features must be 2D, got shape={tuple(features.shape)}")

            self.columns = (features.float(), labels.long().view(-1), metadata)
            self.length = lengths.pop()
            self.feature_dim = int(features.shape[1])

        def __len__(self):
            return self.length

        def __getitem__(self, idx):
            return tuple(column[idx] for column in self.columns)

        def collate_fn(self, instances):
            features, labels, metadata = zip(*instances)
            return {
                "features": torch.stack(features).float(),
                "labels": torch.stack(labels).long(),
                "metadata": list(metadata),
            }

    def __init__(
            self,
            dataset_name: str = "weibo",
            image_size: int = 224,
            allow_missing_image: bool = False,
    ):
        self.dataset_name = normalize_name(dataset_name)
        self.image_size = int(image_size)
        self.allow_missing_image = bool(allow_missing_image)
        self.text_feature_dim = 18
        self.image_feature_dim = 14
        self.feature_dim = self.text_feature_dim + self.image_feature_dim

    def build_test_iteration_examples(self, canonical_records):
        examples = []
        for record in canonical_records:
            examples.append({**record})
        return examples

    def load_test_iteration_examples(self, data_path: str, image_path: str, dataset_name: str):
        canonical_records = load_canonical_dataset(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_test_iteration_examples(canonical_records)

    def load_test_iteration_dataset(self, data_path: str, image_path: str, dataset_name: str):
        examples = self.load_test_iteration_examples(
            data_path=data_path,
            image_path=image_path,
            dataset_name=dataset_name,
        )
        return self.build_test_iteration_dataset(examples=examples)

    def build_test_iteration_dataset(self, examples):
        feature_rows = []
        labels = []
        metadata = []

        for example in tqdm(examples, desc=f"Building TestIteration dataset ({self.dataset_name})"):
            text = self.resolve_text(example)
            normalized_text = " ".join(text.split())
            lower_text = normalized_text.lower()
            tokens = normalized_text.split()
            token_count = len(tokens)
            char_count = max(1, len(normalized_text))
            alpha_count = sum(1 for char in normalized_text if char.isalpha())
            digit_count = sum(1 for char in normalized_text if char.isdigit())
            upper_count = sum(1 for char in normalized_text if char.isupper())
            cn_count = sum(1 for char in normalized_text if "\u4e00" <= char <= "\u9fff")
            whitespace_count = sum(1 for char in normalized_text if char.isspace())
            punctuation_count = sum(1 for char in normalized_text if not char.isalnum() and not char.isspace())
            avg_token_len = sum(len(token) for token in tokens) / max(1, token_count)

            text_features = [
                min(len(normalized_text) / 512.0, 1.0),
                min(token_count / 128.0, 1.0),
                min(avg_token_len / 20.0, 1.0),
                len(set(token.lower() for token in tokens)) / max(1, token_count),
                digit_count / char_count,
                alpha_count / char_count,
                upper_count / max(1, alpha_count),
                punctuation_count / char_count,
                min(lower_text.count("http") / 5.0, 1.0),
                min(normalized_text.count("#") / 10.0, 1.0),
                min(normalized_text.count("@") / 10.0, 1.0),
                min(normalized_text.count("!") / 10.0, 1.0),
                min(normalized_text.count("?") / 10.0, 1.0),
                cn_count / char_count,
                whitespace_count / char_count,
                min(len(set(normalized_text)) / 128.0, 1.0),
                1.0 if lower_text.startswith("rt ") else 0.0,
                min(lower_text.count("fake") + lower_text.count("rumor") + lower_text.count("rumour"), 5) / 5.0,
            ]

            text_tensor = torch.tensor(text_features, dtype=torch.float32)
            feature_rows.append(torch.cat([text_tensor, self._load_image_tensor(example["image_path"])]))
            labels.append(0 if _safe_int(example["label"]) == 0 else 1)
            metadata.append(
                {
                    "id": example.get("id"),
                    "dataset_name": example.get("dataset_name", self.dataset_name),
                    "image_path": example.get("image_path", ""),
                    "text": text,
                }
            )

        if feature_rows:
            features = torch.stack(feature_rows).float()
        else:
            features = torch.empty((0, self.feature_dim), dtype=torch.float32)

        return self._TestIterationDataOutputType(
            features,
            torch.tensor(labels, dtype=torch.long),
            metadata,
        )

    def resolve_text(self, example):
        return str(example.get("text", ""))

    def _load_image_tensor(self, image_path: str):
        resolved_image_path = os.path.abspath(os.fspath(image_path))
        if not os.path.exists(resolved_image_path):
            if self.allow_missing_image:
                return torch.zeros(self.image_feature_dim, dtype=torch.float32)
            raise FileNotFoundError(f"TestIteration image does not exist: {resolved_image_path}")

        with Image.open(resolved_image_path) as image_file:
            image = image_file.convert("RGB")
            width, height = image.size
            if self.image_size > 0:
                image = image.resize((self.image_size, self.image_size))
            image_array = np.asarray(image, dtype=np.float32) / 255.0

        channel_mean = image_array.mean(axis=(0, 1))
        channel_std = image_array.std(axis=(0, 1))
        channel_min = image_array.min(axis=(0, 1))
        channel_max = image_array.max(axis=(0, 1))
        aspect_ratio = min(float(width) / max(1.0, float(height)) / 4.0, 1.0)
        log_area = min(float(np.log1p(width * height)) / float(np.log1p(4096 * 4096)), 1.0)

        features = (
                channel_mean.tolist()
                + channel_std.tolist()
                + channel_min.tolist()
                + channel_max.tolist()
                + [aspect_ratio, log_area]
        )
        if len(features) != self.image_feature_dim:
            raise ValueError(f"Expected {self.image_feature_dim} image features, got {len(features)}")
        return torch.tensor(features, dtype=torch.float32)
