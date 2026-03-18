from pathlib import Path
import json

from common import repro
from data.base import Dataset, DatasetOverrideGetItem
from data.utils import Transform
from common.env import CURRENT_ENV, Env

from .cached_dataset import CachedDataset
from .detection_dataset import MetaSample


class MVTecLike(CachedDataset):
    def __init__(
        self,
        name: str,
        path: Path,
    ):
        super().__init__(name, path)

    good_category = "good"

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        categories = sorted(data_dir.iterdir())
        categories = [d.name for d in categories if d.is_dir()]

        image_suffixes = [".png", ".jpg", ".jpeg", ".JPG", ".JPEG", ".bmp"]

        category_datas: dict[str, list[MetaSample]] = {}
        for category in categories:
            category_dir = data_dir / category / "test"
            if not category_dir.exists():
                raise ValueError(f"Category path {category_dir} does not exist.")

            samples: list[MetaSample] = []

            # 加载正常样本 (good文件夹)
            good_dir = category_dir / cls.good_category
            for img_file in sorted(good_dir.iterdir()):
                assert (
                    img_file.suffix in image_suffixes
                ), f"Unsupported image format: {img_file}"
                samples.append(
                    MetaSample(
                        image_path=str(img_file),
                        mask_path=None,
                        label=False,
                        anomaly_type=None,
                    )
                )

            # 加载异常样本 (除good外的所有文件夹)
            for anomaly_dir in sorted(category_dir.iterdir()):
                if not anomaly_dir.is_dir() or anomaly_dir.name == cls.good_category:
                    continue
                anomaly_mask_dir = (
                    data_dir / category / "ground_truth" / anomaly_dir.name
                )
                for img_file, mask_file in zip(
                    sorted(anomaly_dir.iterdir()), sorted(anomaly_mask_dir.iterdir())
                ):
                    assert mask_file.stem.startswith(
                        img_file.stem
                    ), f"Image and mask file names do not match: {img_file} vs {mask_file}"
                    samples.append(
                        MetaSample(
                            image_path=str(img_file),
                            mask_path=str(mask_file),
                            label=True,
                            anomaly_type=anomaly_dir.name,
                        )
                    )

            category_datas[category] = samples

        return category_datas

if CURRENT_ENV == Env.HANGZHOU:
    ROOT_DIR = Path("~/zhaozy").expanduser()
else:
    ROOT_DIR = Path("~/hdd").expanduser()

class MVTecAD(MVTecLike):
    def __init__(
        self,
        path: Path = ROOT_DIR / "mvtec_anomaly_detection",
    ):
        super().__init__("MVTecAD", path)


class VisA(MVTecLike):
    def __init__(
        self,
        path: Path = ROOT_DIR / "VisA_pytorch" / "1cls",
    ):
        super().__init__("VisA", path)


class RealIADTrain(CachedDataset):
    def __init__(self, path: Path = ROOT_DIR / "Real-IAD"):
        super().__init__("RealIAD(train)", path, meta_split_category=True)

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        json_dir = data_dir / "realiad_jsons"
        image_dir = data_dir / "realiad_1024"
        assert json_dir.exists() and image_dir.exists()

        category_datas: dict[str, list[MetaSample]] = {}
        for json_file in json_dir.glob("*.json"):
            print(f"Loading dataset from {json_file}...")
            with open(json_file, "r") as f:
                data = json.load(f)
            normal_class = data["meta"]["normal_class"]
            prefix: str = data["meta"]["prefix"]
            category: str = json_file.stem
            samples: list[MetaSample] = []
            for item in data["train"]:
                anomaly_class = item.get("anomaly_class", normal_class)
                correct_label = anomaly_class != normal_class
                assert not correct_label, "Training set should not contain anomalies"
                image_path = image_dir / prefix / item["image_path"]
                image_path = str(image_path)
                # 训练集通常没有异常样本
                samples.append(
                    MetaSample(
                        image_path=image_path,
                        mask_path=None,
                        label=correct_label,
                        anomaly_type=anomaly_class if correct_label else None,
                    )
                )
            category_datas[category] = samples
        return category_datas


class RealIAD(CachedDataset):
    def __init__(self, path: Path = ROOT_DIR / "Real-IAD"):
        super().__init__("RealIAD", path, meta_split_category=True)
        self.train_dataset = RealIADTrain(path)

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        json_dir = data_dir / "realiad_jsons"
        image_dir = data_dir / "realiad_1024"
        assert json_dir.exists() and image_dir.exists()

        category_datas: dict[str, list[MetaSample]] = {}
        for json_file in json_dir.glob("*.json"):
            print(f"Loading dataset from {json_file}...")
            with open(json_file, "r") as f:
                data = json.load(f)
            normal_class = data["meta"]["normal_class"]
            prefix: str = data["meta"]["prefix"]
            category: str = json_file.stem

            samples: list[MetaSample] = []

            for item in data["test"]:
                anomaly_class = item["anomaly_class"]
                correct_label = anomaly_class != normal_class
                image_path = image_dir / prefix / item["image_path"]
                image_path = str(image_path)
                mask_path = (
                    image_dir / prefix / item["mask_path"] if correct_label else None
                )
                mask_path = str(mask_path) if mask_path is not None else None
                samples.append(
                    MetaSample(
                        image_path=image_path,
                        mask_path=mask_path,
                        label=correct_label,
                        anomaly_type=anomaly_class if correct_label else None,
                    )
                )

            category_datas[category] = samples

        return category_datas

    def get_train_meta(self, category: str) -> Dataset[str]:
        dataset = self.train_dataset.get_meta(category)
        return DatasetOverrideGetItem(
            dataset,
            lambda idx: dataset[idx].image_path,
        )


class RealIADDevidedByAngleTrain(CachedDataset):
    def __init__(self, path: Path = ROOT_DIR / "Real-IAD"):
        super().__init__("RealIAD(angle)_train", path, meta_split_category=True)

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        category_datas = RealIADTrain.load_from_data_dir(data_dir)
        divided_category_datas: dict[str, list[MetaSample]] = {}
        for category, samples in category_datas.items():
            angle_category_datas: dict[str, list[MetaSample]] = {}
            for angle_i in range(1, 6):
                angle_substr = f"C{angle_i}"
                angle_indices = [
                    i
                    for i, sample in enumerate(samples)
                    if angle_substr in sample.image_path
                ]
                angle_category_datas[f"{category}_{angle_substr}"] = [
                    samples[i] for i in angle_indices
                ]
            assert len(samples) == sum(
                len(datas) for datas in angle_category_datas.values()
            ), (
                f"Data size mismatch when dividing by angle for category {category}:"
                f" {len(samples)} vs {sum(len(datas) for datas in angle_category_datas.values())}"
            )
            divided_category_datas.update(angle_category_datas)

        return divided_category_datas


class RealIADDevidedByAngle(CachedDataset):
    def __init__(self, path: Path = ROOT_DIR / "Real-IAD"):
        super().__init__("RealIAD(angle)", path, meta_split_category=True)
        self.train_dataset = RealIADDevidedByAngleTrain(path)

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        category_datas = RealIAD.load_from_data_dir(data_dir)
        divided_category_datas: dict[str, list[MetaSample]] = {}
        for category, samples in category_datas.items():
            angle_category_datas: dict[str, list[MetaSample]] = {}
            for angle_i in range(1, 6):
                angle_substr = f"C{angle_i}"
                angle_indices = [
                    i
                    for i, sample in enumerate(samples)
                    if angle_substr in sample.image_path
                ]
                angle_category_datas[f"{category}_{angle_substr}"] = [
                    samples[i] for i in angle_indices
                ]
            assert len(samples) == sum(
                len(datas) for datas in angle_category_datas.values()
            ), (
                f"Data size mismatch when dividing by angle for category {category}:"
                f" {len(samples)} vs {sum(len(datas) for datas in angle_category_datas.values())}"
            )
            divided_category_datas.update(angle_category_datas)

        return divided_category_datas

    def get_train_meta(self, category: str) -> Dataset[str]:
        dataset = self.train_dataset.get_meta(category)
        return DatasetOverrideGetItem(
            dataset,
            lambda idx: dataset[idx].image_path,
        )

    def get_train_tensor(self, category: str, transform: Transform):
        dataset = self.train_dataset.get_tensor(category, transform)
        return DatasetOverrideGetItem(
            dataset,
            lambda idx: dataset[idx].image,
        )


class MVTecLOCO(CachedDataset):
    def __init__(
        self,
        path: Path = ROOT_DIR / "mvtec_loco_anomaly_detection",
    ):
        super().__init__("mvtec_loco", path)

    @classmethod
    def load_from_data_dir(cls, data_dir: Path) -> dict[str, list[MetaSample]]:
        meta_file = data_dir / "meta.json"
        with open(meta_file, "r") as f:
            data = json.load(f)

        category_datas: dict[str, list[MetaSample]] = {}
        # 只使用 test 数据进行评估
        for category, samples_data in data["test"].items():
            samples: list[MetaSample] = []

            for sample in samples_data:
                img_path = data_dir / sample["img_path"]
                is_anomaly = sample["anomaly"] == 1

                if is_anomaly and sample["mask_path"]:
                    mask_path = data_dir / sample["mask_path"]
                    mask_path_str = str(mask_path)
                else:
                    mask_path_str = None

                samples.append(
                    MetaSample(
                        image_path=str(img_path),
                        mask_path=mask_path_str,
                        label=is_anomaly,
                    )
                )

            category_datas[category] = samples

        return category_datas


class MPDD(MVTecLike):
    def __init__(
        self,
        path: Path = ROOT_DIR / "MPDD",
    ):
        super().__init__("MPDD", path)


class BTech(MVTecLike):
    good_category = "ok"

    def __init__(
        self,
        path: Path = ROOT_DIR / "BTech_Dataset_transformed",
    ):
        super().__init__("BTAD", path)


class _3CAD(MVTecLike):
    def __init__(
        self,
        path: Path = ROOT_DIR / "3CAD", 
    ):
        super().__init__("3CAD", path)

if __name__ == "__main__":
    repro.init(42)
    mvtec = MVTecAD()
    for category in mvtec.get_categories():
        mvtec.generate_samples_view(category)
    visa = VisA()
    for category in visa.get_categories():
        visa.generate_samples_view(category)