"""
RGBT-3M 火情检测数据集模块。

本文件是本项目的数据入口：它按照同一个样本编号同时读取 RGB 图像、
热红外图像和 YOLO 标签，保证两种模态经过相同的几何增强，并根据
``resolution_ratio`` 控制红外分辨率。最终输出 6 通道图像：
红外 3 通道 + RGB 3 通道，供双流检测模型使用。
"""

# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import json
import os
from copy import deepcopy
from collections import defaultdict
from itertools import repeat
from multiprocessing.pool import ThreadPool
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset

from ultralytics.utils import LOCAL_RANK, NUM_THREADS, TQDM, colorstr
from ultralytics.utils.ops import resample_segments
from ultralytics.utils.torch_utils import TORCHVISION_0_18

from .augment import (
    Compose,
    Format,
    Instances,
    LetterBox,
    Mosaic,
    RandomLoadText,
    classify_augmentations,
    classify_transforms,
    v8_transforms,
)
from .base import BaseDataset
from .utils import (
    HELP_URL,
    LOGGER,
    get_hash,
    img2label_paths,
    load_dataset_cache_file,
    save_dataset_cache_file,
    verify_image,
    verify_image_label,
)

# Ultralytics dataset *.cache version, >= 1.0.0 for YOLOv8
DATASET_CACHE_VERSION = "1.0.3"


class YOLODataset(BaseDataset):
    """
    Dataset class for loading object detection and/or segmentation labels in YOLO format.

    Args:
        data (dict, optional): A dataset YAML dictionary. Defaults to None.
        task (str): An explicit arg to point current task, Defaults to 'detect'.

    Returns:
        (torch.utils.data.Dataset): A PyTorch dataset object that can be used for training an object detection model.
    """

    def __init__(self, *args, data=None, task="detect", **kwargs):
        """Initializes the YOLODataset with optional configurations for segments and keypoints."""
        self.use_segments = task == "segment"
        self.use_keypoints = task == "pose"
        self.use_obb = task == "obb"
        self.data = data
        assert not (self.use_segments and self.use_keypoints), "Can not use both segments and keypoints."
        super().__init__(*args, **kwargs)

    def cache_labels(self, path=Path("./labels.cache")):
        """
        Cache dataset labels, check images and read shapes.

        Args:
            path (Path): Path where to save the cache file. Default is Path("./labels.cache").

        Returns:
            (dict): labels.
        """
        x = {"labels": []}
        nm, nf, ne, nc, msgs = 0, 0, 0, 0, []  # number missing, found, empty, corrupt, messages
        desc = f"{self.prefix}Scanning {path.parent / path.stem}..."
        total = len(self.im_files)
        nkpt, ndim = self.data.get("kpt_shape", (0, 0))
        if self.use_keypoints and (nkpt <= 0 or ndim not in {2, 3}):
            raise ValueError(
                "'kpt_shape' in data.yaml missing or incorrect. Should be a list with [number of "
                "keypoints, number of dims (2 for x,y or 3 for x,y,visible)], i.e. 'kpt_shape: [17, 3]'"
            )
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(
                func=verify_image_label,
                iterable=zip(
                    self.im_files,
                    self.label_files,
                    repeat(self.prefix),
                    repeat(self.use_keypoints),
                    repeat(len(self.data["names"])),
                    repeat(nkpt),
                    repeat(ndim),
                ),
            )
            pbar = TQDM(results, desc=desc, total=total)
            for im_file, lb, shape, segments, keypoint, nm_f, nf_f, ne_f, nc_f, msg in pbar:
                nm += nm_f
                nf += nf_f
                ne += ne_f
                nc += nc_f
                if im_file:
                    x["labels"].append(
                        {
                            "im_file": im_file,
                            "shape": shape,
                            "cls": lb[:, 0:1],  # n, 1
                            "bboxes": lb[:, 1:],  # n, 4
                            "segments": segments,
                            "keypoints": keypoint,
                            "normalized": True,
                            "bbox_format": "xywh",
                        }
                    )
                if msg:
                    msgs.append(msg)
                pbar.desc = f"{desc} {nf} images, {nm + ne} backgrounds, {nc} corrupt"
            pbar.close()

        if msgs:
            LOGGER.info("\n".join(msgs))
        if nf == 0:
            LOGGER.warning(f"{self.prefix}WARNING ⚠️ No labels found in {path}. {HELP_URL}")
        x["hash"] = get_hash(self.label_files + self.im_files)
        x["results"] = nf, nm, ne, nc, len(self.im_files)
        x["msgs"] = msgs  # warnings
        save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)
        return x

    def get_labels(self):
        """Returns dictionary of labels for YOLO training."""
        self.label_files = img2label_paths(self.im_files)
        cache_path = Path(self.label_files[0]).parent.with_suffix(".cache")
        try:
            cache, exists = load_dataset_cache_file(cache_path), True  # attempt to load a *.cache file
            assert cache["version"] == DATASET_CACHE_VERSION  # matches current version
            assert cache["hash"] == get_hash(self.label_files + self.im_files)  # identical hash
        except (FileNotFoundError, AssertionError, AttributeError):
            cache, exists = self.cache_labels(cache_path), False  # run cache ops

        # Display cache
        nf, nm, ne, nc, n = cache.pop("results")  # found, missing, empty, corrupt, total
        if exists and LOCAL_RANK in {-1, 0}:
            d = f"Scanning {cache_path}... {nf} images, {nm + ne} backgrounds, {nc} corrupt"
            TQDM(None, desc=self.prefix + d, total=n, initial=n)  # display results
            if cache["msgs"]:
                LOGGER.info("\n".join(cache["msgs"]))  # display warnings

        # Read cache
        [cache.pop(k) for k in ("hash", "version", "msgs")]  # remove items
        labels = cache["labels"]
        if not labels:
            LOGGER.warning(f"WARNING ⚠️ No images found in {cache_path}, training may not work correctly. {HELP_URL}")
        self.im_files = [lb["im_file"] for lb in labels]  # update im_files

        # Check if the dataset is all boxes or all segments
        lengths = ((len(lb["cls"]), len(lb["bboxes"]), len(lb["segments"])) for lb in labels)
        len_cls, len_boxes, len_segments = (sum(x) for x in zip(*lengths))
        if len_segments and len_boxes != len_segments:
            LOGGER.warning(
                f"WARNING ⚠️ Box and segment counts should be equal, but got len(segments) = {len_segments}, "
                f"len(boxes) = {len_boxes}. To resolve this only boxes will be used and all segments will be removed. "
                "To avoid this please supply either a detect or segment dataset, not a detect-segment mixed dataset."
            )
            for lb in labels:
                lb["segments"] = []
        if len_cls == 0:
            LOGGER.warning(f"WARNING ⚠️ No labels found in {cache_path}, training may not work correctly. {HELP_URL}")
        return labels

    def build_transforms(self, hyp=None):
        """Builds and appends transforms to the list."""
        if self.augment:
            hyp.mosaic = hyp.mosaic if self.augment and not self.rect else 0.0
            hyp.mixup = hyp.mixup if self.augment and not self.rect else 0.0
            transforms = v8_transforms(self, self.imgsz, hyp)
        else:
            transforms = Compose([LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=False)])
        transforms.append(
            Format(
                bbox_format="xywh",
                normalize=True,
                return_mask=self.use_segments,
                return_keypoint=self.use_keypoints,
                return_obb=self.use_obb,
                batch_idx=True,
                mask_ratio=hyp.mask_ratio,
                mask_overlap=hyp.overlap_mask,
                bgr=hyp.bgr if self.augment else 0.0,  # only affect training.
            )
        )
        return transforms

    def update_labels_info(self, label):
        """
        Custom your label format here.

        Note:
            cls is not with bboxes now, classification and semantic segmentation need an independent cls label
            Can also support classification and semantic segmentation by adding or removing dict keys there.
        """
        bboxes = label.pop("bboxes")
        segments = label.pop("segments", [])
        keypoints = label.pop("keypoints", None)
        bbox_format = label.pop("bbox_format")
        normalized = label.pop("normalized")

        # NOTE: do NOT resample oriented boxes
        segment_resamples = 100 if self.use_obb else 1000
        if len(segments) > 0:
            # make sure segments interpolate correctly if original length is greater than segment_resamples
            max_len = max(len(s) for s in segments)
            segment_resamples = (max_len + 1) if segment_resamples < max_len else segment_resamples
            # list[np.array(segment_resamples, 2)] * num_samples
            segments = np.stack(resample_segments(segments, n=segment_resamples), axis=0)
        else:
            segments = np.zeros((0, segment_resamples, 2), dtype=np.float32)
        label["instances"] = Instances(bboxes, segments, keypoints, bbox_format=bbox_format, normalized=normalized)
        return label

    @staticmethod
    def collate_fn(batch):
        """Collates data samples into batches."""
        new_batch = {}
        keys = batch[0].keys()
        values = list(zip(*[list(b.values()) for b in batch]))
        for i, k in enumerate(keys):
            value = values[i]
            if k == "img":
                value = torch.stack(value, 0)
            if k in {"masks", "keypoints", "bboxes", "cls", "segments", "obb"}:
                value = torch.cat(value, 0)
            new_batch[k] = value
        new_batch["batch_idx"] = list(new_batch["batch_idx"])
        for i in range(len(new_batch["batch_idx"])):
            new_batch["batch_idx"][i] += i  # add target image index for build_targets()
        new_batch["batch_idx"] = torch.cat(new_batch["batch_idx"], 0)
        return new_batch


class YOLOMultiModalDataset(YOLODataset):
    """
    Dataset class for loading object detection and/or segmentation labels in YOLO format.

    Args:
        data (dict, optional): A dataset YAML dictionary. Defaults to None.
        task (str): An explicit arg to point current task, Defaults to 'detect'.

    Returns:
        (torch.utils.data.Dataset): A PyTorch dataset object that can be used for training an object detection model.
    """

    def __init__(self, *args, data=None, task="detect", **kwargs):
        """Initializes a dataset object for object detection tasks with optional specifications."""
        super().__init__(*args, data=data, task=task, **kwargs)

    def update_labels_info(self, label):
        """Add texts information for multi-modal model training."""
        labels = super().update_labels_info(label)
        # NOTE: some categories are concatenated with its synonyms by `/`.
        labels["texts"] = [v.split("/") for _, v in self.data["names"].items()]
        return labels

    def build_transforms(self, hyp=None):
        """Enhances data transformations with optional text augmentation for multi-modal training."""
        transforms = super().build_transforms(hyp)
        if self.augment:
            # NOTE: hard-coded the args for now.
            transforms.insert(-1, RandomLoadText(max_samples=min(self.data["nc"], 80), padding=True))
        return transforms


class GroundingDataset(YOLODataset):
    """Handles object detection tasks by loading annotations from a specified JSON file, supporting YOLO format."""

    def __init__(self, *args, task="detect", json_file, **kwargs):
        """Initializes a GroundingDataset for object detection, loading annotations from a specified JSON file."""
        assert task == "detect", "`GroundingDataset` only support `detect` task for now!"
        self.json_file = json_file
        super().__init__(*args, task=task, data={}, **kwargs)

    def get_img_files(self, img_path):
        """The image files would be read in `get_labels` function, return empty list here."""
        return []

    def get_labels(self):
        """Loads annotations from a JSON file, filters, and normalizes bounding boxes for each image."""
        labels = []
        LOGGER.info("Loading annotation file...")
        with open(self.json_file) as f:
            annotations = json.load(f)
        images = {f"{x['id']:d}": x for x in annotations["images"]}
        img_to_anns = defaultdict(list)
        for ann in annotations["annotations"]:
            img_to_anns[ann["image_id"]].append(ann)
        for img_id, anns in TQDM(img_to_anns.items(), desc=f"Reading annotations {self.json_file}"):
            img = images[f"{img_id:d}"]
            h, w, f = img["height"], img["width"], img["file_name"]
            im_file = Path(self.img_path) / f
            if not im_file.exists():
                continue
            self.im_files.append(str(im_file))
            bboxes = []
            cat2id = {}
            texts = []
            for ann in anns:
                if ann["iscrowd"]:
                    continue
                box = np.array(ann["bbox"], dtype=np.float32)
                box[:2] += box[2:] / 2
                box[[0, 2]] /= float(w)
                box[[1, 3]] /= float(h)
                if box[2] <= 0 or box[3] <= 0:
                    continue

                caption = img["caption"]
                cat_name = " ".join([caption[t[0] : t[1]] for t in ann["tokens_positive"]])
                if cat_name not in cat2id:
                    cat2id[cat_name] = len(cat2id)
                    texts.append([cat_name])
                cls = cat2id[cat_name]  # class
                box = [cls] + box.tolist()
                if box not in bboxes:
                    bboxes.append(box)
            lb = np.array(bboxes, dtype=np.float32) if len(bboxes) else np.zeros((0, 5), dtype=np.float32)
            labels.append(
                {
                    "im_file": im_file,
                    "shape": (h, w),
                    "cls": lb[:, 0:1],  # n, 1
                    "bboxes": lb[:, 1:],  # n, 4
                    "normalized": True,
                    "bbox_format": "xywh",
                    "texts": texts,
                }
            )
        return labels

    def build_transforms(self, hyp=None):
        """Configures augmentations for training with optional text loading; `hyp` adjusts augmentation intensity."""
        transforms = super().build_transforms(hyp)
        if self.augment:
            # NOTE: hard-coded the args for now.
            transforms.insert(-1, RandomLoadText(max_samples=80, padding=True))
        return transforms


class YOLOConcatDataset(ConcatDataset):
    """
    Dataset as a concatenation of multiple datasets.

    This class is useful to assemble different existing datasets.
    """

    @staticmethod
    def collate_fn(batch):
        """Collates data samples into batches."""
        return YOLODataset.collate_fn(batch)


# TODO: support semantic segmentation
class SemanticDataset(BaseDataset):
    """
    Semantic Segmentation Dataset.

    This class is responsible for handling datasets used for semantic segmentation tasks. It inherits functionalities
    from the BaseDataset class.

    Note:
        This class is currently a placeholder and needs to be populated with methods and attributes for supporting
        semantic segmentation tasks.
    """

    def __init__(self):
        """Initialize a SemanticDataset object."""
        super().__init__()


class ClassificationDataset:
    """
    Extends torchvision ImageFolder to support YOLO classification tasks, offering functionalities like image
    augmentation, caching, and verification. It's designed to efficiently handle large datasets for training deep
    learning models, with optional image transformations and caching mechanisms to speed up training.

    This class allows for augmentations using both torchvision and Albumentations libraries, and supports caching images
    in RAM or on disk to reduce IO overhead during training. Additionally, it implements a robust verification process
    to ensure data integrity and consistency.

    Attributes:
        cache_ram (bool): Indicates if caching in RAM is enabled.
        cache_disk (bool): Indicates if caching on disk is enabled.
        samples (list): A list of tuples, each containing the path to an image, its class index, path to its .npy cache
                        file (if caching on disk), and optionally the loaded image array (if caching in RAM).
        torch_transforms (callable): PyTorch transforms to be applied to the images.
    """

    def __init__(self, root, args, augment=False, prefix=""):
        """
        Initialize YOLO object with root, image size, augmentations, and cache settings.

        Args:
            root (str): Path to the dataset directory where images are stored in a class-specific folder structure.
            args (Namespace): Configuration containing dataset-related settings such as image size, augmentation
                parameters, and cache settings. It includes attributes like `imgsz` (image size), `fraction` (fraction
                of data to use), `scale`, `fliplr`, `flipud`, `cache` (disk or RAM caching for faster training),
                `auto_augment`, `hsv_h`, `hsv_s`, `hsv_v`, and `crop_fraction`.
            augment (bool, optional): Whether to apply augmentations to the dataset. Default is False.
            prefix (str, optional): Prefix for logging and cache filenames, aiding in dataset identification and
                debugging. Default is an empty string.
        """
        import torchvision  # scope for faster 'import ultralytics'

        # Base class assigned as attribute rather than used as base class to allow for scoping slow torchvision import
        if TORCHVISION_0_18:  # 'allow_empty' argument first introduced in torchvision 0.18
            self.base = torchvision.datasets.ImageFolder(root=root, allow_empty=True)
        else:
            self.base = torchvision.datasets.ImageFolder(root=root)
        self.samples = self.base.samples
        self.root = self.base.root

        # Initialize attributes
        if augment and args.fraction < 1.0:  # reduce training fraction
            self.samples = self.samples[: round(len(self.samples) * args.fraction)]
        self.prefix = colorstr(f"{prefix}: ") if prefix else ""
        self.cache_ram = args.cache is True or str(args.cache).lower() == "ram"  # cache images into RAM
        if self.cache_ram:
            LOGGER.warning(
                "WARNING ⚠️ Classification `cache_ram` training has known memory leak in "
                "https://github.com/ultralytics/ultralytics/issues/9824, setting `cache_ram=False`."
            )
            self.cache_ram = False
        self.cache_disk = str(args.cache).lower() == "disk"  # cache images on hard drive as uncompressed *.npy files
        self.samples = self.verify_images()  # filter out bad images
        self.samples = [list(x) + [Path(x[0]).with_suffix(".npy"), None] for x in self.samples]  # file, index, npy, im
        scale = (1.0 - args.scale, 1.0)  # (0.08, 1.0)
        self.torch_transforms = (
            classify_augmentations(
                size=args.imgsz,
                scale=scale,
                hflip=args.fliplr,
                vflip=args.flipud,
                erasing=args.erasing,
                auto_augment=args.auto_augment,
                hsv_h=args.hsv_h,
                hsv_s=args.hsv_s,
                hsv_v=args.hsv_v,
            )
            if augment
            else classify_transforms(size=args.imgsz, crop_fraction=args.crop_fraction)
        )

    def __getitem__(self, i):
        """Returns subset of data and targets corresponding to given indices."""
        f, j, fn, im = self.samples[i]  # filename, index, filename.with_suffix('.npy'), image
        if self.cache_ram:
            if im is None:  # Warning: two separate if statements required here, do not combine this with previous line
                im = self.samples[i][3] = cv2.imread(f)
        elif self.cache_disk:
            if not fn.exists():  # load npy
                np.save(fn.as_posix(), cv2.imread(f), allow_pickle=False)
            im = np.load(fn)
        else:  # read image
            im = cv2.imread(f)  # BGR
        # Convert NumPy array to PIL image
        im = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        sample = self.torch_transforms(im)
        return {"img": sample, "cls": j}

    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.samples)

    def verify_images(self):
        """Verify all images in dataset."""
        desc = f"{self.prefix}Scanning {self.root}..."
        path = Path(self.root).with_suffix(".cache")  # *.cache file path

        try:
            cache = load_dataset_cache_file(path)  # attempt to load a *.cache file
            assert cache["version"] == DATASET_CACHE_VERSION  # matches current version
            assert cache["hash"] == get_hash([x[0] for x in self.samples])  # identical hash
            nf, nc, n, samples = cache.pop("results")  # found, missing, empty, corrupt, total
            if LOCAL_RANK in {-1, 0}:
                d = f"{desc} {nf} images, {nc} corrupt"
                TQDM(None, desc=d, total=n, initial=n)
                if cache["msgs"]:
                    LOGGER.info("\n".join(cache["msgs"]))  # display warnings
            return samples

        except (FileNotFoundError, AssertionError, AttributeError):
            # Run scan if *.cache retrieval failed
            nf, nc, msgs, samples, x = 0, 0, [], [], {}
            with ThreadPool(NUM_THREADS) as pool:
                results = pool.imap(func=verify_image, iterable=zip(self.samples, repeat(self.prefix)))
                pbar = TQDM(results, desc=desc, total=len(self.samples))
                for sample, nf_f, nc_f, msg in pbar:
                    if nf_f:
                        samples.append(sample)
                    if msg:
                        msgs.append(msg)
                    nf += nf_f
                    nc += nc_f
                    pbar.desc = f"{desc} {nf} images, {nc} corrupt"
                pbar.close()
            if msgs:
                LOGGER.info("\n".join(msgs))
            x["hash"] = get_hash([x[0] for x in self.samples])
            x["results"] = nf, nc, len(samples), samples
            x["msgs"] = msgs  # warnings
            save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)
            return samples

class RandomHSV6Channel:
    """
    适配6通道图像的RandomHSV：仅对前3个通道（VIS_BGR）进行HSV与对比度增强
    """
    def __init__(self, hgain=0.5, sgain=0.5, vgain=0.5, cgain=0.0, input_mode="dual_input"):
        from .augment import RandomHSV
        self.aug = RandomHSV(hgain=hgain, sgain=sgain, vgain=vgain)
        self.cgain = cgain
        self.input_mode = input_mode
        
    def __call__(self, labels):
        """Applies HSV and Contrast augmentation to the visible-light modality only."""
        img = labels["img"]
        
        # 处理6通道输入 (FLAME2Dataset 始终返回6通道)
        if img.shape[2] == 6:
            # 保留 IR 通道（索引 3–5）。
            rgb = np.ascontiguousarray(img[:, :, :3])
            ir = img[:, :, 3:]
            
            # 根据 input_mode 决定是否增强 VIS_BGR 通道 (0-2)
            if self.input_mode != "ir_input":
                labels["img"] = rgb
                labels = self.aug(labels)
                if self.cgain > 0:
                    labels["img"] = self.apply_contrast(labels["img"], self.cgain)
                rgb = labels["img"]
            
            # 合并回6通道，保持 IR 通道绝对不变
            labels["img"] = np.ascontiguousarray(np.concatenate([rgb, ir], axis=-1))
            
        # 处理3通道输入 (RGBT3MDataset 在单模态模式下可能返回3通道)
        elif img.shape[2] == 3:
            if self.input_mode == "ir_input":
                # IR 模态：严格禁止 HSV 和 对比度增强
                pass
            else:
                # 可见光模态或默认情况：允许增强
                labels = self.aug(labels)
                if self.cgain > 0:
                    labels["img"] = self.apply_contrast(labels["img"], self.cgain)
                    
        return labels

    def apply_contrast(self, img, gain):
        """应用随机对比度增强"""
        if gain <= 0:
            return img
        factor = np.random.uniform(1 - gain, 1 + gain)
        # 均值化对比度增强：img = (img - mean) * factor + mean
        mean = img.mean()
        return np.clip((img.astype(np.float32) - mean) * factor + mean, 0, 255).astype(np.uint8)


class RectMosaic(Mosaic):
    """Four-image Mosaic with a native rectangular output canvas."""

    def __init__(self, dataset, imgsz, p=1.0):
        assert isinstance(imgsz, (list, tuple)) and len(imgsz) == 2
        super().__init__(dataset=dataset, imgsz=max(imgsz), p=p)
        self.height, self.width = map(int, imgsz)
        # RandomPerspective interprets this as (height, width) border offsets.
        self.border = (-self.height // 2, -self.width // 2)

    def _mosaic4(self, labels):
        """Build a four-image mosaic directly at the configured HxW target shape."""
        mosaic_labels = []
        yc = int(np.random.uniform(self.height // 2, self.height * 1.5))
        xc = int(np.random.uniform(self.width // 2, self.width * 1.5))
        for i in range(4):
            labels_patch = labels if i == 0 else labels["mix_labels"][i - 1]
            img = labels_patch["img"]
            h, w = labels_patch.pop("resized_shape")

            if i == 0:
                img4 = np.full((self.height * 2, self.width * 2, img.shape[2]), 114, dtype=np.uint8)
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif i == 1:
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, self.width * 2), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif i == 2:
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(self.height * 2, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            else:
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, self.width * 2), min(self.height * 2, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)

            img4[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            labels_patch = self._update_labels(labels_patch, x1a - x1b, y1a - y1b)
            mosaic_labels.append(labels_patch)

        final_labels = self._cat_labels(mosaic_labels)
        final_labels["img"] = img4
        return final_labels

    def _cat_labels(self, mosaic_labels):
        """Concatenate labels and clip them to the rectangular mosaic canvas."""
        if len(mosaic_labels) == 0:
            return {}
        cls = []
        instances = []
        for labels in mosaic_labels:
            cls.append(labels["cls"])
            instances.append(labels["instances"])

        final_labels = {
            "im_file": mosaic_labels[0]["im_file"],
            "ori_shape": mosaic_labels[0]["ori_shape"],
            "resized_shape": (self.height * 2, self.width * 2),
            "cls": np.concatenate(cls, 0),
            "instances": Instances.concatenate(instances, axis=0),
            "mosaic_border": self.border,
        }
        final_labels["instances"].clip(self.width * 2, self.height * 2)
        good = final_labels["instances"].remove_zero_area_boxes()
        final_labels["cls"] = final_labels["cls"][good]
        if "texts" in mosaic_labels[0]:
            final_labels["texts"] = mosaic_labels[0]["texts"]
        return final_labels


class FLAME2Dataset(BaseDataset):
    """
    适配FLAME2数据集的6通道（RGB+IR）数据加载器
    核心功能：
    1. 加载RGB+IR双模态图像并拼接为6通道张量
    2. 匹配YOLO格式标注文件
    3. 兼容6通道数据的增强/预处理逻辑
    """

    def __init__(self, *args, data=None, task="detect", **kwargs):
        """初始化FLAME2数据集加载器"""
        self.use_segments = task == "segment"
        self.use_keypoints = task == "pose"
        self.use_obb = task == "obb"
        self.data = data
        self.input_mode = data.get("input_mode", "dual_input")
        if self.input_mode not in {"dual_input", "rgb_input", "ir_input"}:
            self.input_mode = "dual_input"
        
        # FLAME2Dataset 统一保持 6 通道输入（RGB+IR）。
        # 即使是 ir_input 模式，也加载 RGB 图像用于后续可视化
        self.input_channels = 6
            
        # 有些 Ultralytics 验证流程会把 img_path 解析到 RGB/val，
        # 但 RGBT-3M 的配对路径必须以 RGB、IR、labels 的共同根目录计算。
        # 这里统一去掉末尾的 train/val/test，避免出现 RGB/val/train/xxx。
        def modality_root(key):
            configured = Path(data["path"]) / data[key]
            expected_name = Path(str(data[key]).replace("\\", "/")).name.lower()
            # 从配置路径及其父目录中解析实际的 RGB/IR/labels 根目录。
            # 这样即使上游把 data['path'] 临时解析到 RGB/val，也能回到 RGB 根目录。
            for candidate in (configured, *configured.parents):
                if candidate.name.lower() != expected_name:
                    continue
                if any((candidate / subset).exists() for subset in ("train", "val", "test")):
                    return candidate
            if configured.name.lower() in {"train", "val", "test"}:
                configured = configured.parent
            return configured

        self.rgb_dir = modality_root("rgb_dir")
        self.thermal_dir = modality_root("thermal_dir")
        self.label_dir = modality_root("label_dir")
        self.img_size = data.get("img_size", [254, 254])
        self.resolution_ratio = int(data.get("resolution_ratio", 1))
        self.rgb_size = tuple(self.img_size)
        configured_ir_size = tuple(data.get("ir_size", self.img_size))
        self.ir_size = configured_ir_size if self.resolution_ratio == 2 else self.rgb_size
        self.ir_interpolation = str(data.get("ir_interpolation", "area")).lower()
        self.ir_antialias = bool(data.get("ir_antialias", True))
        if self.resolution_ratio not in {1, 2}:
            raise ValueError("resolution_ratio must be 1 or 2")
        if len(self.rgb_size) != 2 or len(self.ir_size) != 2:
            raise ValueError("rgb_size and ir_size must be [height, width]")
        if self.resolution_ratio == 1 and tuple(self.rgb_size) != tuple(self.ir_size):
            raise ValueError("resolution_ratio=1 requires identical rgb_size and ir_size")
        if self.resolution_ratio == 2 and tuple(self.ir_size) == tuple(self.rgb_size):
            self.ir_size = tuple(max(1, size // 2) for size in self.rgb_size)
        image_ext = str(data.get("image_ext", ".jpg")).strip().lower()
        self.image_ext = image_ext if image_ext.startswith(".") else f".{image_ext}"
        
        assert not (self.use_segments and self.use_keypoints), "Can not use both segments and keypoints."
        super().__init__(*args, **kwargs)
    
    def get_img_files(self, img_path):
        """Resolve split stems to ``RGB/{train,val}/<stem><image_ext>`` paths."""
        # 验证器可能把根目录暂时解析成 RGB/val；显式 split 行中的
        # train/val 仍然是原始目录，因此这里必须回退到 RGB 根目录。
        while self.rgb_dir.name.lower() in {"train", "val", "test"}:
            self.rgb_dir = self.rgb_dir.parent
        while self.thermal_dir.name.lower() in {"train", "val", "test"}:
            self.thermal_dir = self.thermal_dir.parent
        while self.label_dir.name.lower() in {"train", "val", "test"}:
            self.label_dir = self.label_dir.parent

        if isinstance(img_path, (str, Path)) and str(img_path).endswith('.txt'):
            img_path = Path(img_path)
            if not img_path.is_absolute():
                img_path = Path(self.data["path"]) / img_path
            if not img_path.exists():
                raise FileNotFoundError(f"Split file does not exist: {img_path}")

            subset = img_path.stem
            if subset not in {"train", "val"}:
                raise ValueError(f"Expected train.txt or val.txt, got: {img_path.name}")
            with open(img_path, 'r') as f:
                indices = [line.strip() for line in f.readlines() if line.strip()]

            rgb_files = []
            for idx in indices:
                rgb_path = self.rgb_dir / subset / f"{idx}{self.image_ext}"
                if not rgb_path.exists():
                    raise FileNotFoundError(f"RGB image listed in {img_path.name} does not exist: {rgb_path}")
                rgb_files.append(str(rgb_path))

            return rgb_files
        else:
            return super().get_img_files(img_path)

    def get_image_and_label(self, index):
        """重载：获取单样本的6通道图像+标注
           在父类的__getitem__()方法中调用"""
        
        # 核心修复：在 MixUp/Mosaic 过程中，index 可能是 label 字典而不是整数
        if isinstance(index, dict):
            # 必须深拷贝，否则 Mosaic 增强会修改 buffer 中的原始数据（如 pop('resized_shape')），导致后续 KeyError
            label = deepcopy(index)
        else:
            # 正常索引读取
            label = deepcopy(self.labels[index])
        
        # 如果 label 字典中已经有了加载好的 img，说明是增强过程中的二次调用，直接返回
        if "img" in label and label["img"] is not None:
            return label

        # 否则，按照常规流程加载图像
        rgb_file = Path(label["im_file"])
        rel_path = rgb_file.relative_to(self.rgb_dir)
        thermal_file = self.thermal_dir / rel_path
        label_file = self.label_dir / rel_path.with_suffix(".txt")

        rgb_img = self.load_image(rgb_file, size=self.rgb_size, interpolation=cv2.INTER_LINEAR)
        thermal_img = self.load_paired_thermal(thermal_file)
        
        # Current dual-stream YAMLs use raw VIS_BGR then IR_BGR. Format reverses all six channels to model IR_RGB then VIS_RGB.
        # Keep all six channels even in single-modality modes for visualization.
        img = np.concatenate([rgb_img, thermal_img], axis=-1)

        # 构建标准的 label 字典
        label.update({
            "img": img,
            "ori_shape": img.shape[:2],
            "resized_shape": img.shape[:2],
            "paired_shapes": {
                "rgb": tuple(self.rgb_size),
                "ir": tuple(self.ir_size),
                "canvas": tuple(img.shape[:2]),
            },
        })
        label["ratio_pad"] = (
            label["resized_shape"][0] / label["ori_shape"][0],
            label["resized_shape"][1] / label["ori_shape"][1],
        )

        # 核心：必须调用 update_labels_info，它会将 bboxes 转换成 'instances' 对象
        label = self.update_labels_info(label)

        # 为 Mosaic 数据增强维护缓存 (buffer)
        if self.max_buffer_length:
            if len(self.buffer) >= self.max_buffer_length:
                self.buffer.pop(0)
            self.buffer.append(deepcopy(label))

        return label

    def load_image(self, img_path, size=None, interpolation=cv2.INTER_LINEAR):
        """加载单模态图像（RGB/IR），返回HWC格式numpy数组 (BGR)"""
        if not img_path.exists():
            raise FileNotFoundError(f"图像文件不存在: {img_path}")
        img = cv2.imread(str(img_path)) # BGR, RandomHSV 等增强操作期望 BGR，且 plot_images 也期望 BGR
        if img is None:
            raise ValueError(f"无法读取图像: {img_path}")
        target_size = tuple(size or self.rgb_size)
        img = cv2.resize(img, (target_size[1], target_size[0]), interpolation=interpolation)
        return img

    def load_paired_thermal(self, img_path):
        """Load IR at its configured resolution, then align it to the RGB canvas."""
        if self.resolution_ratio == 1:
            return self.load_image(img_path, size=self.rgb_size, interpolation=cv2.INTER_LINEAR)
        ir_low = self.load_image(img_path, size=self.ir_size, interpolation=cv2.INTER_AREA)
        return cv2.resize(ir_low, (self.rgb_size[1], self.rgb_size[0]), interpolation=cv2.INTER_NEAREST)

    def load_label(self, label_file):
        """加载YOLO格式标注"""
        if not label_file.exists():
            return np.zeros((0, 5), dtype=np.float32)
        with open(label_file, "r") as f:
            lines = f.read().splitlines()
        labels = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # YOLO格式：class_id x_center y_center width height
            parts = line.split()
            cls = int(parts[0])
            bbox = np.array(parts[1:5], dtype=np.float32)
            labels.append([cls, *bbox])
        labels = np.array(labels, dtype=np.float32).reshape(-1, 5)
        if len(labels):
            finite = np.isfinite(labels).all(axis=1)
            in_range = (labels[:, 1:5] >= 0).all(axis=1) & (labels[:, 1:5] <= 1).all(axis=1)
            positive_wh = (labels[:, 3] > 0) & (labels[:, 4] > 0)
            labels = labels[finite & in_range & positive_wh]
            if len(labels):
                _, unique_idx = np.unique(labels, axis=0, return_index=True)
                labels = labels[np.sort(unique_idx)]
        return labels

    def cache_labels(self, path=Path("./labels.cache")):
        """
        重载缓存逻辑：适配6通道数据的标签缓存
        """
        x = {"labels": []}
        nm, nf, ne, nc, msgs = 0, 0, 0, 0, []  # number missing, found, empty, corrupt, messages
        desc = f"{self.prefix}Scanning {path.parent / path.stem}..."
        total = len(self.im_files)
        nkpt, ndim = self.data.get("kpt_shape", (0, 0))
        if self.use_keypoints and (nkpt <= 0 or ndim not in {2, 3}):
            raise ValueError(
                "'kpt_shape' in data.yaml missing or incorrect. Should be a list with [number of "
                "keypoints, number of dims (2 for x,y or 3 for x,y,visible)], i.e. 'kpt_shape: [17, 3]'"
            )
        
        # 自定义验证逻辑：检查RGB/IR/标注文件完整性
        def verify_flame2_sample(im_file):
            rgb_file = Path(im_file)
            rel_path = rgb_file.relative_to(self.rgb_dir)
            thermal_file = self.thermal_dir / rel_path
            label_file = self.label_dir / rel_path.with_suffix(".txt")
            
            # 验证RGB图像
            (path, cls), nf, nc, msg = verify_image(((rgb_file, None), "rgb"))
            if not nf:
                return None, 1, 0, 0, 0, f"RGB图像损坏: {rgb_file}"
            
            # 验证IR图像
            (path, cls), nf, nc, msg = verify_image(((thermal_file, None), "thermal"))
            if not nf:
                return None, 1, 0, 0, 0, f"IR图像损坏: {thermal_file}"
            
            # 验证标注
            if label_file.exists():
                lb = self.load_label(label_file)
                ne_f = 1 if len(lb) == 0 else 0
                nc_f = 0
            else:
                lb = np.zeros((0, 5), dtype=np.float32)
                ne_f = 1
                nc_f = 0
            
            # 获取图像尺寸 (H, W)
            # 说明：FLAME2Dataset.load_image 会将图像调整到 self.img_size。
            # 所以这里的 shape 应该是 self.img_size
            img_shape = (self.img_size[0], self.img_size[1])

            return {
                "im_file": str(rgb_file),
                "thermal_file": str(thermal_file),
                "cls": lb[:, 0:1],
                "bboxes": lb[:, 1:],
                "segments": [],
                "keypoints": None,
                "normalized": True,
                "bbox_format": "xywh",
                "shape": img_shape, # 必须包含此键，否则 rect=True 时会报 KeyError: 'shape'
            }, 0, 1, ne_f, nc_f, "" # missing, found, empty, corrupt

        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(
                func=verify_flame2_sample,
                iterable=self.im_files,
            )
            pbar = TQDM(results, desc=desc, total=total)
            for res in pbar:
                if res is None:
                    continue
                label, nm_f, nf_f, ne_f, nc_f, msg = res
                nm += nm_f
                nf += nf_f
                ne += ne_f
                nc += nc_f
                if label:
                    x["labels"].append(label)
                if msg:
                    msgs.append(msg)
                pbar.desc = f"{desc} {nf} images, {nm + ne} backgrounds, {nc} corrupt"
            pbar.close()

        if msgs:
            LOGGER.info("\n".join(msgs))
        if nf == 0:
            LOGGER.warning(f"{self.prefix}WARNING ⚠️ No labels found in {path}. {HELP_URL}")
        x["hash"] = get_hash(self.im_files)
        x["results"] = nf, nm, ne, nc, len(self.im_files)
        x["msgs"] = msgs  # warnings
        save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)
        return x

    def get_labels(self):
        """重载标签读取逻辑：适配6通道缓存"""
        # 数据集目录可以是只读的，因此把扫描缓存放到项目指定目录，
        # 不在原始数据集旁边写入 .cache 文件。
        cache_dir = Path(self.data.get("cache_dir", self.label_dir))
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Include the first-modality directory so datasets with the same labels but different channel order do not collide.
        split = Path(self.img_path).stem if self.img_path else "flame2"
        # The same frames may have either original 3-class or remapped 2-class labels.
        prefix = f"{split}-{self.rgb_dir.name}-{self.label_dir.name}"
        cache_path = cache_dir / f"{prefix}.cache"
        
        try:
            cache, exists = load_dataset_cache_file(cache_path), True
            assert cache["version"] == DATASET_CACHE_VERSION
            assert cache["hash"] == get_hash(self.im_files)
        except (FileNotFoundError, AssertionError, AttributeError):
            cache, exists = self.cache_labels(cache_path), False

        # 显示缓存信息
        nf, nm, ne, nc, n = cache.pop("results")
        if exists and LOCAL_RANK in {-1, 0}:
            d = f"Scanning {cache_path}... {nf} images, {nm + ne} backgrounds, {nc} corrupt"
            TQDM(None, desc=self.prefix + d, total=n, initial=n)
            if cache["msgs"]:
                LOGGER.info("\n".join(cache["msgs"]))

        # 读取缓存标签
        [cache.pop(k) for k in ("hash", "version", "msgs")]
        labels = cache["labels"]
        if not labels:
            LOGGER.warning(f"WARNING ⚠️ No images found in {cache_path}, training may not work correctly. {HELP_URL}")
        
        # 核心修复：BaseDataset 期望 self.labels 是一个包含 label 字典的列表
        # 如果缓存中直接存了 label 字典，这里直接返回即可
        return labels

    def build_transforms(self, hyp=None):
        """
        重载数据增强：适配6通道图像
        核心修改：确保增强操作兼容6通道（而非默认3通道）
        顺序：_build_6channel_transforms -> Format
        """
        if self.augment:
            hyp.mosaic = hyp.mosaic if self.augment and not self.rect else 0.0
            hyp.mixup = hyp.mixup if self.augment and not self.rect else 0.0
            # 自定义6通道增强逻辑
            transforms = self._build_6channel_transforms(self, self.imgsz, hyp)
        else:
            # 验证阶段仅做尺寸调整
            size = self.imgsz
            if isinstance(size, (list, tuple)):
                new_shape = tuple(size)
            else:
                new_shape = (size, size)
            transforms = Compose([LetterBox(new_shape=new_shape, scaleup=False)])
        
        # 格式转换：适配6通道输出
        transforms.append(
            Format(
                bbox_format="xywh",
                normalize=True,
                return_mask=self.use_segments,
                return_keypoint=self.use_keypoints,
                return_obb=self.use_obb,
                batch_idx=True,
                mask_ratio=hyp.mask_ratio if hyp else 4,
                mask_overlap=hyp.overlap_mask if hyp else 0.5,
                # bgr=hyp.bgr if (hyp and self.augment) else 0.0, # bgr是通道不反转的概率
                bgr=0.0,  # 固定通道顺序，输出为 IR_RGB|VIS_RGB。
            )
        )
        return transforms

    def _build_6channel_transforms(self, dataset, imgsz, hyp):
        """
        Build paired-safe default detection augmentations for 6-channel RGB-T inputs.

        Geometric and mixing transforms operate on the concatenated six channels,
        so paired RGB/IR pixels retain the same spatial transform. Photometric HSV
        perturbation is restricted to the visible-light channels by
        ``RandomHSV6Channel``.
        """
        from .augment import CopyPaste, MixUp, RandomFlip, RandomPerspective

        if isinstance(imgsz, (list, tuple)):
            new_shape = tuple(imgsz)
        else:
            new_shape = (imgsz, imgsz)

        mosaic_cls = RectMosaic if isinstance(imgsz, (list, tuple)) else Mosaic
        mosaic = mosaic_cls(dataset, imgsz=imgsz, p=hyp.mosaic)
        affine = RandomPerspective(
            degrees=hyp.degrees,
            translate=hyp.translate,
            scale=hyp.scale,
            shear=hyp.shear,
            perspective=hyp.perspective,
            pre_transform=LetterBox(new_shape=new_shape),
        )
        # Mosaic is a mixing transform: when p=0, its nested affine would never
        # run on the original sample. Keep non-Mosaic geometric augmentation at
        # the top level so it is applied once and synchronously to all six
        # channels (VIS_BGR|IR_BGR) before VIS-only HSV and flips.
        if hyp.mosaic == 0.0:
            pre_transform = affine
        else:
            pre_transform = Compose([mosaic, affine])
            if hyp.copy_paste_mode == "flip":
                pre_transform.insert(1, CopyPaste(p=hyp.copy_paste, mode=hyp.copy_paste_mode))
            else:
                pre_transform.append(
                    CopyPaste(
                        dataset,
                        pre_transform=Compose([mosaic_cls(dataset, imgsz=imgsz, p=hyp.mosaic), affine]),
                        p=hyp.copy_paste,
                        mode=hyp.copy_paste_mode,
                    )
                )

        return Compose(
            [
                pre_transform,
                MixUp(dataset, pre_transform=pre_transform, p=hyp.mixup),
                RandomHSV6Channel(
                    hgain=hyp.hsv_h,
                    sgain=hyp.hsv_s,
                    vgain=hyp.hsv_v,
                    input_mode=self.input_mode,
                ),
                RandomFlip(direction="vertical", p=hyp.flipud),
                RandomFlip(direction="horizontal", p=hyp.fliplr),
            ]
        )

    def update_labels_info(self, label):
        """重载标签格式：适配6通道数据"""
        # 备份这些键，防止 pop 之后在 Mosaic 增强中找不到
        label["bboxes"] = label.get("bboxes", np.zeros((0, 4), dtype=np.float32))
        label["segments"] = label.get("segments", [])
        label["keypoints"] = label.get("keypoints", None)
        label["bbox_format"] = label.get("bbox_format", "xywh")
        label["normalized"] = label.get("normalized", True)

        bboxes = label.pop("bboxes")
        segments = label.pop("segments", [])
        keypoints = label.pop("keypoints", None)
        bbox_format = label.pop("bbox_format")
        normalized = label.pop("normalized")

        segment_resamples = 100 if self.use_obb else 1000
        if len(segments) > 0:
            max_len = max(len(s) for s in segments)
            segment_resamples = (max_len + 1) if segment_resamples < max_len else segment_resamples
            segments = np.stack(resample_segments(segments, n=segment_resamples), axis=0)
        else:
            segments = np.zeros((0, segment_resamples, 2), dtype=np.float32)
        
        label["instances"] = Instances(bboxes, segments, keypoints, bbox_format=bbox_format, normalized=normalized)
        
        # 恢复这些键，以便 Mosaic 增强后续步骤（如 _mosaic4）使用
        label["bboxes"] = bboxes
        label["segments"] = segments
        label["keypoints"] = keypoints
        label["bbox_format"] = bbox_format
        label["normalized"] = normalized
        
        return label

    @staticmethod
    def collate_fn(batch):
        """
        重载批次拼接：适配6通道图像张量
        """
        new_batch = {}
        keys = batch[0].keys()
        values = list(zip(*[list(b.values()) for b in batch]))
        
        for i, k in enumerate(keys):
            value = values[i]
            if k == "img":
                new_batch[k] = torch.stack(
                    [torch.from_numpy(v).permute(2, 0, 1) if isinstance(v, np.ndarray) else v for v in value]
                )
            elif k == "instances":
                new_batch[k] = [v for v in value]
            elif k in {"masks", "keypoints", "bboxes", "cls", "segments", "obb"}:
                if all(v is None for v in value):
                    new_batch[k] = None
                else:
                    tensors = [
                        torch.from_numpy(v) if isinstance(v, np.ndarray) else v for v in value if v is not None
                    ]
                    new_batch[k] = torch.cat(tensors, 0)
            else:
                new_batch[k] = value
        
        if "batch_idx" in new_batch:
            new_batch["batch_idx"] = list(new_batch["batch_idx"])
            for i in range(len(new_batch["batch_idx"])):
                new_batch["batch_idx"][i] += i  # add target image index for build_targets()
            new_batch["batch_idx"] = torch.cat(new_batch["batch_idx"], 0)
            
        return new_batch

class RGBT3MDataset(FLAME2Dataset):
    """
    RGBT-3M 数据集加载器
    - 图像大小: 640x480
    - IR模态: 3通道（三通道数值相等）
    - 目录结构: RGB/{train,val}, IR/{train,val}, labels/{train,val}
    """

    def __init__(self, *args, data=None, task="detect", **kwargs):
        """初始化RGBT3M数据集加载器"""
        image_ext = str(data.get("image_ext", ".jpg")).strip().lower()
        self.image_ext = image_ext if image_ext.startswith(".") else f".{image_ext}"
        super().__init__(*args, data=data, task=task, **kwargs)
        # RGBT-3M 默认分辨率 640x480 (H=480, W=640)
        self.img_size = data.get("img_size", [480, 640])

    def load_paired_thermal(self, img_path):
        """Keep the full canvas for holdout experiments; retain historical IR sampling otherwise."""
        if self.data.get("protocol") in {"rgbt3m_official_val", "rgbt3m_temporal"}:
            return self.load_image(img_path, size=self.rgb_size, interpolation=cv2.INTER_LINEAR)
        return super().load_paired_thermal(img_path)

    def get_img_files(self, img_path):
        """
        根据划分文件中的文件名或相对路径，结合 RGBT-3M 的目录结构查找图像路径。

        划分文件可以使用两种写法：
        1. ``video1_frame_00001``：按照划分文件名推断 train/val 目录；
        2. ``val/video1_frame_00001``：显式指定原始图像所在目录，适合按视频
           重新划分 train/val/test，避免同一视频跨集合造成数据泄漏。
        """
        # 验证器可能把根目录临时解析成 RGB/val；这里必须恢复到
        # RGB、IR、labels 的共同根目录后再拼接 split 中的 train/val。
        while self.rgb_dir.name.lower() in {"train", "val", "test"}:
            self.rgb_dir = self.rgb_dir.parent
        while self.thermal_dir.name.lower() in {"train", "val", "test"}:
            self.thermal_dir = self.thermal_dir.parent
        while self.label_dir.name.lower() in {"train", "val", "test"}:
            self.label_dir = self.label_dir.parent

        if isinstance(img_path, (str, Path)) and str(img_path).endswith('.txt'):
            img_path = Path(img_path)
            if not img_path.is_absolute():
                img_path = Path(self.data["path"]) / img_path
            
            with open(img_path, 'r') as f:
                indices = [line.strip() for line in f.readlines() if line.strip()]
            
            # 旧版文件只有文件名时，按文件名推断原始目录；新版分组文件
            # 可以在每一行显式写出 train/ 或 val/，test 也允许映射到原始目录。
            subset = "train" if "train" in img_path.name else ("val" if "val" in img_path.name else "test")
            
            rgb_files = []
            for idx in indices:
                normalized = idx.replace("\\\\", "/").strip("/")
                parts = Path(normalized).parts
                if parts and parts[0].lower() in {"train", "val", "test"}:
                    # 显式相对路径，例如 val/video5_frame_00100
                    rgb_path = self.rgb_dir.joinpath(*parts)
                    if not rgb_path.suffix:
                        rgb_path = rgb_path.with_suffix(self.image_ext)
                else:
                    # 兼容原来的 stem 列表，例如 train_1024.txt
                    rgb_path = self.rgb_dir / subset / f"{normalized}{self.image_ext}"
                if rgb_path.exists():
                    rgb_files.append(str(rgb_path))
                else:
                    LOGGER.warning(f"RGBT-3M RGB图像不存在: {rgb_path}")
            
            return rgb_files
        else:
            return super().get_img_files(img_path)

    def get_image_and_label(self, index):
        """获取单样本的 6 通道图像 + 标注"""
        if isinstance(index, dict):
            label = deepcopy(index)
        else:
            label = deepcopy(self.labels[index])
        
        if "img" in label and label["img"] is not None:
            return label

        rgb_file = Path(label["im_file"])
        # 根据 RGB 文件的相对路径构造 IR 和 Label 路径
        # 例如: RGB/train/xxx.jpg -> IR/train/xxx.jpg, labels/train/xxx.txt
        rel_path = rgb_file.relative_to(self.rgb_dir)
        thermal_file = self.thermal_dir / rel_path
        label_file = self.label_dir / rel_path.with_suffix(".txt")

        rgb_img = self.load_image(rgb_file, size=self.rgb_size, interpolation=cv2.INTER_LINEAR)
        thermal_img = self.load_paired_thermal(thermal_file) # IR 已经是 3 通道且数值相等
        
        # 统一构造 6 通道图像（RGB + IR），具体输入模态由配置决定。
        # 由 Trainer/Validator 中的 input_mode 控制切片
        img = np.concatenate([rgb_img, thermal_img], axis=-1)

        label.update({
            "img": img,
            "ori_shape": img.shape[:2],
            "resized_shape": img.shape[:2],
            "paired_shapes": {
                "rgb": tuple(self.rgb_size),
                "ir": tuple(thermal_img.shape[:2]),
                "canvas": tuple(img.shape[:2]),
            },
        })
        label["ratio_pad"] = (
            label["resized_shape"][0] / label["ori_shape"][0],
            label["resized_shape"][1] / label["ori_shape"][1],
        )

        label = self.update_labels_info(label)

        # 为 Mosaic 数据增强维护缓存 (buffer)
        if self.max_buffer_length:
            if len(self.buffer) >= self.max_buffer_length:
                self.buffer.pop(0)
            self.buffer.append(deepcopy(label))

        return label

    def cache_labels(self, path=Path("./labels.cache")):
        """重载缓存逻辑：适配 RGBT-3M 的双模态验证"""
        x = {"labels": []}
        nm, nf, ne, nc, msgs = 0, 0, 0, 0, []
        desc = f"{self.prefix}Scanning {path.parent / path.stem}..."
        total = len(self.im_files)
        
        def verify_rgbt3m_sample(im_file):
            rgb_file = Path(im_file)
            rel_path = rgb_file.relative_to(self.rgb_dir)
            thermal_file = self.thermal_dir / rel_path
            label_file = self.label_dir / rel_path.with_suffix(".txt")
            
            # 验证 RGB
            (path, cls), nf, nc, msg = verify_image(((rgb_file, None), "rgb"))
            if not nf: return None, 1, 0, 0, 0, f"RGB损坏: {rgb_file}"
            
            # 验证 IR
            (path, cls), nf, nc, msg = verify_image(((thermal_file, None), "thermal"))
            if not nf: return None, 1, 0, 0, 0, f"IR损坏: {thermal_file}"
            
            # 验证标注
            if label_file.exists():
                lb = self.load_label(label_file)
                ne_f = 1 if len(lb) == 0 else 0
                nc_f = 0
            else:
                lb = np.zeros((0, 5), dtype=np.float32)
                ne_f = 1
                nc_f = 0
            
            img_shape = (self.img_size[0], self.img_size[1])
            return {
                "im_file": str(rgb_file),
                "cls": lb[:, 0:1],
                "bboxes": lb[:, 1:],
                "segments": [],
                "keypoints": None,
                "normalized": True,
                "bbox_format": "xywh",
                "shape": img_shape,
            }, 0, 1, ne_f, nc_f, ""

        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(func=verify_rgbt3m_sample, iterable=self.im_files)
            pbar = TQDM(results, desc=desc, total=total)
            for res in pbar:
                if res is None: continue
                label, nm_f, nf_f, ne_f, nc_f, msg = res
                nm += nm_f; nf += nf_f; ne += ne_f; nc += nc_f
                if label: x["labels"].append(label)
                if msg: msgs.append(msg)
                pbar.desc = f"{desc} {nf} images, {nm + ne} backgrounds, {nc} corrupt"
            pbar.close()

        if msgs: LOGGER.info("\n".join(msgs))
        x["hash"] = get_hash(self.im_files)
        x["results"] = nf, nm, ne, nc, len(self.im_files)
        x["msgs"] = msgs
        save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)
        return x
