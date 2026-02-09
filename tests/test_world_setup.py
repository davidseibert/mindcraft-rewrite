"""Tests for world_setup cooking and construction helpers."""

import pytest

from brain.evals.world_setup import (
    _build_house_cmds,
    _find_valid_position,
    _is_overlapping,
    _kill_entities_cmds,
    _plant_crops_cmds,
    _plant_mushrooms_cmds,
    _plant_sugar_cane_cmds,
    _summon_animals_cmds,
    generate_blueprint_clear_commands,
)


class TestIsOverlapping:
    def test_no_overlap(self):
        occupied = [{"x_min": 0, "x_max": 5, "z_min": 0, "z_max": 5}]
        assert not _is_overlapping(10, 15, 10, 15, occupied)

    def test_overlap(self):
        occupied = [{"x_min": 0, "x_max": 10, "z_min": 0, "z_max": 10}]
        assert _is_overlapping(5, 15, 5, 15, occupied)

    def test_adjacent_no_overlap(self):
        occupied = [{"x_min": 0, "x_max": 5, "z_min": 0, "z_max": 5}]
        assert not _is_overlapping(5, 10, 0, 5, occupied)

    def test_empty_occupied(self):
        assert not _is_overlapping(0, 5, 0, 5, [])


class TestFindValidPosition:
    def test_finds_position(self):
        occupied = [{"x_min": -1, "x_max": 1, "z_min": -1, "z_max": 1}]
        x, z = _find_valid_position(3, 3, 0.0, 0.0, occupied)
        # Should not overlap with center
        assert not _is_overlapping(
            x, x + 2, z, z + 2, occupied,
        )

    def test_raises_when_no_space(self):
        # Occupy entire area
        occupied = [{"x_min": -100, "x_max": 100, "z_min": -100, "z_max": 100}]
        with pytest.raises(RuntimeError, match="non-overlapping"):
            _find_valid_position(3, 3, 0.0, 0.0, occupied, max_attempts=100)


class TestPlantCropsCmds:
    def test_with_till(self):
        cmds = _plant_crops_cmds(10, 20, -57, "wheat[age=7]", till=True)
        # 6x6 grid: 36 farmland + 36 crop = 72 commands
        assert len(cmds) == 72
        assert any("farmland" in c for c in cmds)
        assert any("wheat[age=7]" in c for c in cmds)

    def test_without_till(self):
        cmds = _plant_crops_cmds(10, 20, -57, "pumpkin", till=False)
        # 6x6 grid: 36 crop only
        assert len(cmds) == 36
        assert all("farmland" not in c for c in cmds)


class TestPlantMushroomsCmds:
    def test_command_count(self):
        cmds = _plant_mushrooms_cmds(0, 0, -57)
        # 4x5 grid: 20 mycelium + 20 mushroom = 40
        assert len(cmds) == 40
        assert any("red_mushroom" in c for c in cmds)
        assert any("brown_mushroom" in c for c in cmds)
        assert any("mycelium" in c for c in cmds)


class TestPlantSugarCaneCmds:
    def test_two_patches(self):
        patches = [
            {"x_start": 0, "z_start": 0},
            {"x_start": 10, "z_start": 10},
        ]
        cmds = _plant_sugar_cane_cmds(patches, -57)
        # 2 patches: each has 1 water + 4 sugar_cane = 10
        assert len(cmds) == 10
        assert sum("water" in c for c in cmds) == 2
        assert sum("sugar_cane" in c for c in cmds) == 8


class TestBuildHouseCmds:
    def test_has_interior(self):
        cmds = _build_house_cmds(0, 0, -57)
        assert any("crafting_table" in c for c in cmds)
        assert any("furnace" in c for c in cmds)
        assert any("smoker" in c for c in cmds)
        assert any("bed" in c for c in cmds)

    def test_nonempty(self):
        cmds = _build_house_cmds(0, 0, -57)
        assert len(cmds) > 50


class TestKillEntitiesCmds:
    def test_output(self):
        cmds = _kill_entities_cmds(["chicken", "cow"])
        assert cmds == [
            "/kill @e[type=chicken,distance=..200]",
            "/kill @e[type=cow,distance=..200]",
        ]


class TestSummonAnimalsCmds:
    def test_count(self):
        cmds = _summon_animals_cmds(["chicken", "cow"], 3, 0.0, 0.0, -57)
        assert len(cmds) == 6  # 2 animals * 3 each
        assert all(c.startswith("/summon") for c in cmds)


class TestGenerateBlueprintClearCommands:
    def test_simple_blueprint(self):
        bp = {
            "levels": [
                {
                    "level": 0,
                    "coordinates": [10, -60, 20],
                    "placement": [["stone", "air"], ["oak_planks", "stone"]],
                },
            ],
        }
        cmds, nearby = generate_blueprint_clear_commands(bp)
        # air blocks are skipped, so 3 setblock air commands
        assert len(cmds) == 3
        assert all("air" in c for c in cmds)
        # Nearby position should be 5 blocks to the right of max X
        assert nearby["x"] == 10 + 1 + 5  # maxX=11, +5
        assert nearby["y"] == -60

    def test_multi_level_blueprint(self):
        bp = {
            "levels": [
                {
                    "level": 0,
                    "coordinates": [0, 0, 0],
                    "placement": [["stone"]],
                },
                {
                    "level": 1,
                    "coordinates": [0, 1, 0],
                    "placement": [["stone"]],
                },
            ],
        }
        cmds, nearby = generate_blueprint_clear_commands(bp)
        assert len(cmds) == 2
