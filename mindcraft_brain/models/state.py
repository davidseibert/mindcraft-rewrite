"""Pydantic models matching the JSON output of src/agent/library/full_state.js."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class Position(BaseModel):
    x: float
    y: float
    z: float


class GameplayState(BaseModel):
    position: Position
    dimension: str
    gamemode: str
    health: int
    hunger: int
    biome: str
    weather: str
    timeOfDay: int
    timeLabel: str


class ActionState(BaseModel):
    current: str
    isIdle: bool


class SurroundingsState(BaseModel):
    below: str
    legs: str
    head: str
    firstBlockAboveHead: Optional[str] = None


class Equipment(BaseModel):
    helmet: Optional[str] = None
    chestplate: Optional[str] = None
    leggings: Optional[str] = None
    boots: Optional[str] = None
    mainHand: Optional[str] = None


class InventoryState(BaseModel):
    counts: dict[str, int]
    stacksUsed: int
    totalSlots: int
    equipment: Equipment


class NearbyState(BaseModel):
    humanPlayers: list[str]
    botPlayers: list[str]
    entityTypes: list[str]
    blockTypes: list[str] = []
    entityCounts: dict[str, int] = {}


class ModesState(BaseModel):
    summary: str


class AgentFullState(BaseModel):
    name: str
    gameplay: GameplayState
    action: ActionState
    surroundings: SurroundingsState
    inventory: InventoryState
    nearby: NearbyState
    modes: ModesState


class AgentStatus(BaseModel):
    name: str
    in_game: bool
    viewerPort: Optional[int] = None
    socket_connected: bool
