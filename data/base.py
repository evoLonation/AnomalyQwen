from abc import abstractmethod
from torch.utils.data import Dataset as TorchDataset
from typing import Callable, Generic, TypeVar, overload, cast


T = TypeVar("T")
T1 = TypeVar("T1")
T2 = TypeVar("T2")
B1 = TypeVar("B1")
B2 = TypeVar("B2")


class Dataset(TorchDataset, Generic[T]):
    @abstractmethod
    def __len__(self) -> int: ...
    @abstractmethod
    def __getitem__(self, index: int) -> T: ...

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    @staticmethod
    def bypt(dataset: TorchDataset) -> "Dataset[T]":
        return DatasetByTorch(dataset)


class DatasetByTorch(Dataset[T], Generic[T]):
    def __init__(
        self,
        torch_dataset: TorchDataset,
    ):
        self._torch_dataset = torch_dataset
        assert hasattr(self._torch_dataset, "__len__")

    def __len__(self) -> int:
        return len(self._torch_dataset)  # type: ignore

    def __getitem__(self, index: int) -> T:
        return cast(T, self._torch_dataset[index])


class ListDataset(Dataset[T], Generic[T]):
    def __init__(self, samples: list[T]):
        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> T:
        return self._samples[index]


@overload
def tuple_collate_fn(
    batch: list[tuple[T1, T2]],
    t1_collate_fn: None = None,
    t2_collate_fn: None = None,
) -> tuple[list[T1], list[T2]]: ...


@overload
def tuple_collate_fn(
    batch: list[tuple[T1, T2]],
    t1_collate_fn: Callable[[list[T1]], B1],
    t2_collate_fn: Callable[[list[T2]], B2],
) -> tuple[B1, B2]: ...


def tuple_collate_fn(
    batch: list[tuple[T1, T2]],
    t1_collate_fn: Callable[[list[T1]], B1] | None = None,
    t2_collate_fn: Callable[[list[T2]], B2] | None = None,
) -> tuple[B1 | list[T1], B2 | list[T2]]:
    items1 = [b[0] for b in batch]
    items2 = [b[1] for b in batch]
    if t1_collate_fn is not None:
        items1 = t1_collate_fn(items1)
    if t2_collate_fn is not None:
        items2 = t2_collate_fn(items2)
    return (items1, items2)


class ZipedDataset(Dataset[tuple[T1, T2]], Generic[T1, T2]):
    def __init__(self, dataset1: Dataset[T1], dataset2: Dataset[T2]):
        assert len(dataset1) == len(dataset2)
        self._dataset1 = dataset1
        self._dataset2 = dataset2
        assert len(self._dataset1) == len(self._dataset2)

    def __len__(self) -> int:
        return len(self._dataset1)

    def __getitem__(self, index: int) -> tuple[T1, T2]:
        return (self._dataset1[index], self._dataset2[index])


class DatasetWithIndex(Dataset[tuple[int, T]], Generic[T]):
    def __init__(self, base_dataset: Dataset[T]):
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[int, T]:
        item = self.base_dataset[index]
        return index, item


class DatasetInline(Dataset[T], Generic[T]):
    def __init__(self, length: int, getitem_inline: Callable[[int], T]):
        self._length = length
        self._getitem_inline = getitem_inline

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> T:
        return self._getitem_inline(index)


class DatasetOverrideGetItem(Dataset[T2], Generic[T1, T2]):
    def __init__(
        self, base_dataset: Dataset[T1], getitem_override: Callable[[int], T2]
    ):
        self.base_dataset = base_dataset
        self.getitem_override = getitem_override

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> T2:
        return self.getitem_override(index)
