import torch
from torch.utils.data import DataLoader, Dataset

from ltx_trainer.datasets import SafeItems, collate_safe

BATCH = 4


class _Clips(Dataset):
    """Clip i is normal unless listed: unreadable, NaN latents, a missing key, or an odd latent shape."""

    def __init__(
        self,
        n: int,
        broken: set[int] = frozenset(),
        nan: set[int] = frozenset(),
        no_key: set[int] = frozenset(),
        odd: set[int] = frozenset(),
    ) -> None:
        self.n, self.broken, self.nan, self.no_key, self.odd = n, broken, nan, no_key, odd

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        if i in self.broken:
            raise OSError(f"truncated file {i}")
        latents = torch.zeros(3, 4, 2) if i in self.odd else torch.zeros(3, 4, 4)
        if i in self.nan:
            latents[0, 0, 0] = float("nan")
        row = {"latents": {"latents": latents, "num_frames": 4}, "conditions": {"prompt": f"clip {i}"}, "idx": i}
        if i not in self.no_key:
            row["latents"]["bg_mask"] = torch.ones(4, 4, dtype=torch.bool)
        return row


def _batches(dataset: Dataset, workers: int = 0) -> list:
    loader = DataLoader(SafeItems(dataset), batch_size=BATCH, num_workers=workers, collate_fn=collate_safe)
    return list(loader)


def test_bad_clips_are_dropped_not_raised() -> None:
    batches = _batches(_Clips(12, broken={1}, nan={5}, no_key={6}, odd={9}))
    kept = [i for b in batches for i in b["idx"].tolist()]
    assert kept == [0, 2, 3, 4, 7, 8, 10, 11]
    assert all(b["latents"]["latents"].shape[1:] == (3, 4, 4) for b in batches)
    assert all("bg_mask" in b["latents"] for b in batches)


def test_batch_with_no_usable_clip_is_none() -> None:
    assert _batches(_Clips(4, broken={0, 1, 2, 3})) == [None]


def test_drop_works_inside_dataloader_workers() -> None:
    batches = _batches(_Clips(16, broken={0, 13}, nan={7}), workers=2)
    assert sorted(i for b in batches for i in b["idx"].tolist()) == [i for i in range(16) if i not in {0, 7, 13}]
