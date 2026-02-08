"""Tests for MemoryBank."""

from mindcraft_brain.history.memory_bank import MemoryBank


def test_remember_and_recall():
    bank = MemoryBank()
    bank.remember_place("home", 100.0, 64.0, -200.0)
    assert bank.recall_place("home") == [100.0, 64.0, -200.0]


def test_recall_missing():
    bank = MemoryBank()
    assert bank.recall_place("nowhere") is None


def test_get_all():
    bank = MemoryBank()
    bank.remember_place("home", 1, 2, 3)
    bank.remember_place("mine", 4, 5, 6)
    all_places = bank.get_all()
    assert len(all_places) == 2
    assert all_places["home"] == [1, 2, 3]
    assert all_places["mine"] == [4, 5, 6]


def test_load():
    bank = MemoryBank()
    bank.load({"base": [10, 20, 30], "farm": [40, 50, 60]})
    assert bank.recall_place("base") == [10, 20, 30]
    assert bank.recall_place("farm") == [40, 50, 60]


def test_get_keys():
    bank = MemoryBank()
    bank.remember_place("a", 0, 0, 0)
    bank.remember_place("b", 1, 1, 1)
    keys = bank.get_keys()
    assert set(keys) == {"a", "b"}
