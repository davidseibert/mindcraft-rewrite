# Migration Plan: Lift All Higher-Level Logic to Python

> **Goal:** JS becomes a thin mineflayer pipe + socket.io hub + SES sandbox.
> Python owns every decision, every formatting choice, every piece of state management.

## Current State (after Phase 2)

Python already owns:
- LLM reasoning (PydanticAI agents)
- Self-prompting loop
- Conversation history + memory summarization
- Bot-to-bot conversation management
- System prompt rendering (from structured state)
- Code generation (JS just runs the sandbox)
- Vision analysis (JS just captures the screenshot)
- `searchWiki` (pure Python, no bridge)
- Behavior log passthrough

JS still owns (unnecessarily):
- **Query formatting** — `!stats`, `!inventory`, `!nearbyBlocks`, `!craftable`, `!entities` format text in JS, but Python already has the same data in `bridge.agent_states`
- **Crafting plan computation** — `getCraftingPlan` uses `mcdata.js` recipe database
- **Help text** — `!help` generates command docs from JS command list
- **Command parsing** — JS parses `!commandName("arg")` regex, validates, and executes — Python should own this
- **Modes system** — 10 autonomous behaviors with decision logic + action execution
- **Self-prompter stub** — JS `SelfPrompter` class is vestigial; Python owns the loop
- **JS history stub** — `this.history` is a no-op object; Python owns conversation
- **JS memory bank** — Duplicate of Python's `MemoryBank`
- **Task system** — Completion validation, blueprint checking, multi-agent orchestration
- **Phase 1 prompt mode** — Dead code path (`brain-prompt-request` / `brain-build-prompt`)
- **Settings** — JS-owned config, Python has no visibility into `max_commands`, `show_command_syntax`, etc.

---

## Key Design Decision: `!` Prefix = Interrupt + Forward

Currently the JS "forced-command fast-path" detects `!command(...)` in user chat, parses it with a regex engine (`parseCommandMessage`), validates the command name against a registry, and executes it locally — all without involving the Python brain.

**New design:** Any message starting with `!` causes JS to **interrupt the current action** and **forward the message to Python** for processing. Python already has the full command registry and handles all reasoning.

```javascript
// New JS handleMessage — the entire forced-command path
if (isUserInput && message.startsWith('!')) {
    this.requestInterrupt();  // stop current action immediately
}
// Always forward to Python brain (interrupt or not)
```

This means:
- **`!stop` becomes a no-op in Python** — the interrupt already happened in JS before the message even reaches Python. Python just acknowledges "Stopped."
- **JS no longer needs `containsCommand()`, `commandExists()`, `parseCommandMessage()`** for the brain path
- **JS command registry (`commandMap`)** only exists for the `perform` functions that JS calls when Python sends a structured `brain-execute-command` back
- The entire regex parsing + validation layer in `commands/index.js` becomes dead code for user messages

This collapses Phases 9 and 10 from the original plan into a much simpler change that can happen early.

---

## Phase 3: Queries as Local State Reads

**Why:** Every query tool (`stats`, `inventory`, `nearbyBlocks`, `craftable`, `entities`, `modes`, `savedPlaces`) crosses the bridge as a command, but Python already has all this data in `bridge.agent_states` (updated every second via `state-update`). This is ~200ms of unnecessary round-trip latency per query call.

### 3A. Make query tools read from cached state

Convert each query from a bridge-forwarded command to a Python-native tool that reads `bridge.agent_states[agent_name]`.

**New method pattern:**
```python
# In MinecraftAgent
def _make_query_tools(self) -> list[Tool]:
    """Build native Python query tools that read from cached bridge state."""

    async def stats() -> str:
        state = self.bridge.agent_states.get(self.agent_name)
        return format_stats(state)  # reuse existing renderer functions

    async def inventory() -> str:
        state = self.bridge.agent_states.get(self.agent_name)
        return format_inventory(state)

    # ... etc for nearbyBlocks, craftable, entities, modes, savedPlaces
```

**Files:**
- `mindcraft_brain/agent/minecraft_agent.py` — add `_make_query_tools()`, wire into all focus areas
- `mindcraft_brain/prompt/renderer.py` — refactor `format_stats()` etc. to also work as standalone tool formatters (they already nearly do)
- `mindcraft_brain/tools/commands.py` — remove query `CommandDef`s that become native: `stats`, `inventory`, `nearbyBlocks`, `craftable`, `entities`, `modes`, `savedPlaces`
- `mindcraft_brain/tools/focus.py` — remove those names from `CORE_COMMANDS` / focus areas (they'll be injected as native tools)
- `tests/` — update command counts, add tests for native query tools

**JS queries stay** in `queries.js` — they're still called when Python sends `brain-execute-command` for queries the user typed with `!` prefix (which now route through Python anyway).

**Bridge change:** None. We stop *calling* the queries via bridge for LLM tool use, but the command handlers stay for `brain-execute-command`.

### 3B. Enhance `state-update` with craftable items

`craftable` depends on `world.getCraftableItems(bot)` which isn't in the current `AgentFullState`. Add it:

**Files:**
- `server/src/agent/library/full_state.js` — add `craftable: world.getCraftableItems(bot)` to state
- `mindcraft_brain/models/state.py` — add `craftable: list[str] = []` to `AgentFullState`

### 3C. Saved places via Python memory bank

`savedPlaces` returns `memory_bank.getKeys()` from JS. Python already has its own `MemoryBank`. Wire `rememberHere` / `goToRememberedPlace` to use Python's memory bank:

- Make `rememberHere` a native Python tool (reads position from state, stores in Python `MemoryBank`)
- Make `goToRememberedPlace` a native Python tool (recalls position, calls `goToCoordinates` via bridge)
- Make `savedPlaces` a native Python tool (reads from Python `MemoryBank`)

**Files:**
- `mindcraft_brain/agent/minecraft_agent.py` — add `_make_place_memory_tools()`
- `mindcraft_brain/tools/commands.py` — remove `rememberHere`, `goToRememberedPlace`, `savedPlaces` from command registry

---

## Phase 4: Move Crafting Plan to Python

**Why:** `getCraftingPlan` calls `mcdata.getDetailedCraftingPlan()` which uses Minecraft recipe data from `minecraft-data` npm package. This is pure data transformation, not a mineflayer primitive. Moving it eliminates a bridge round-trip and lets Python reason about recipes directly.

### 4A. Port recipe database

Extract recipe data from `minecraft-data` into a Python-accessible format:

- Write a one-time Node.js script that dumps all recipes from `minecraft-data` to JSON
- Store as `mindcraft_brain/data/recipes.json`
- Create `mindcraft_brain/crafting/planner.py` with `get_detailed_crafting_plan(target, quantity, inventory)`

### 4B. Make getCraftingPlan a native Python tool

- Read current inventory from `bridge.agent_states`
- Call Python recipe planner
- Return formatted plan text

**Files:**
- `scripts/dump_recipes.js` — one-time extraction script
- `mindcraft_brain/data/recipes.json` — recipe database
- `mindcraft_brain/crafting/planner.py` — recipe planner logic
- `mindcraft_brain/agent/minecraft_agent.py` — add as native tool in `craft` focus
- `mindcraft_brain/tools/commands.py` — remove `getCraftingPlan` from command registry

### 4C. Merge with executor planner

The existing `executor/planner.py` has hardcoded `KNOWN_RECIPES`. Once we have the full recipe database, merge these:
- `KNOWN_RECIPES` becomes auto-generated from `recipes.json`
- `make_plan()` uses the real recipe graph instead of manual entries

---

## Phase 5: Clean Up Dead JS Code

**Why:** After Phases 2-4, significant JS code is vestigial. Remove it to reduce maintenance burden and confusion.

### 5A. Remove JS self-prompter

The `SelfPrompter` class in JS is now just a state machine that forwards signals to Python. The only remaining callers:
- `handleUserPromptedCmd()` in `mindserver_proxy.js` — controls whether self-prompting should stop when a user command executes
- `isActive()` checks in `agent.js`

Replace with a simple boolean flag on the agent:

**Files:**
- `server/src/agent/self_prompter.js` — delete file
- `server/src/agent/agent.js` — replace `this.self_prompter` with `this._selfPromptActive` flag
- `server/src/agent/mindserver_proxy.js` — simplify `handleUserPromptedCmd` logic

### 5B. Remove JS history stub

`this.history` is a no-op object (`{ add(){}, save(){}, load(){ return null }, ... }`). Remove it:

**Files:**
- `server/src/agent/agent.js` — remove `this.history` initialization and all references
- `server/src/agent/commands/actions.js` — remove `agent.history.add()` calls (there may be some in `!newAction`)
- `server/src/agent/mindserver_proxy.js` — remove `brain-history-sync` handler (Python no longer needs to sync to JS history)
- `mindcraft_brain/bridge/client.py` — remove `send_history_sync()` method and event handler

### 5C. Remove Phase 1 prompt mode

The `brain-prompt-request` / `brain-prompt-response` / `brain-build-prompt` code path is dead — Python always operates in `agent` mode now.

**Files:**
- `mindcraft_brain/bridge/client.py` — remove `on_brain_prompt_request`, `_prompt_handler`, `send_prompt_response`, `set_prompt_handler`
- `mindcraft_brain/models/protocol.py` — remove `BrainPromptRequest`, `BrainPromptResponse`, `BrainBuildPrompt`, `BrainBuildPromptResult`
- `mindcraft_brain/loop/` — delete entire directory (`agentic_loop.py`, `self_prompter.py`, `command_utils.py`) — this was the Phase 1 command-text parsing loop
- `server/src/mindcraft/mindserver.js` — remove `brain-prompt-request` relay, `brain-build-prompt` relay
- `tests/test_agentic_loop.py` — delete file

### 5D. Remove `!help` command

The `!help` command generates docs from the JS command list. In tool-use mode, the LLM sees tool schemas directly — it never needs `!help`. Remove:

**Files:**
- `server/src/agent/commands/queries.js` — remove `!help` entry
- `mindcraft_brain/tools/commands.py` — remove `help` CommandDef
- `mindcraft_brain/tools/focus.py` — remove `"help"` from `CORE_COMMANDS`

### 5E. Remove JS memory bank

Python's `MemoryBank` (Phase 3C) replaces the JS one:

**Files:**
- `server/src/agent/memory_bank.js` — delete file
- `server/src/agent/agent.js` — remove `this.memory_bank` references

---

## Phase 6: Simplify User-Command Path (! = Interrupt + Forward)

**Why:** The JS forced-command fast-path currently maintains a full command registry, regex parser, and validation layer — all to handle the rare case where a user types `!command(...)` in chat. Replace with the much simpler "interrupt + forward" design described above.

### 6A. Simplify JS `handleMessage()`

Replace the command detection/validation/execution block with a simple interrupt:

```javascript
async handleMessage(source, message) {
    await this.checkTaskDone();
    if (!source || !message) return false;

    // Any ! prefix from a user = interrupt current action
    const isUserInput = source !== 'system' && source !== this.name && !this._isOtherAgent(source);
    if (isUserInput && message.startsWith('!')) {
        this.requestInterrupt();
    }

    // Always delegate to Python brain
    let behavior_log = this.bot.modes.flushBehaviorLog().trim();
    if (behavior_log.length > 0) {
        const MAX_LOG = 500;
        if (behavior_log.length > MAX_LOG)
            behavior_log = '...' + behavior_log.substring(behavior_log.length - MAX_LOG);
    }

    const brainMode = serverProxy.getBrainMode();
    if (serverProxy.hasBrainConnected() && (brainMode === 'agentic' || brainMode === 'agent')) {
        const requestId = randomUUID();
        const result = await serverProxy.sendBrainHandleMessage(
            this.name, requestId, source, message, behavior_log
        );
        return result.used_command;
    }
    return false;
}
```

**Files:**
- `server/src/agent/agent.js` — simplify `handleMessage()` as above
- `server/src/agent/agent.js` — remove `commandExists`, `containsCommand`, `executeCommand` from import (no longer used in handleMessage)

### 6B. Make `!stop` a no-op in Python

When Python receives a message like `!stop`, the action was already interrupted by JS. Python just needs to acknowledge it:

```python
# In MinecraftAgent or command handling
if message.strip().startswith('!stop'):
    return "Stopped."  # action already interrupted by JS
```

Or more cleanly: the `stop` CommandDef stays in the registry, but when Python sends it to JS via `brain-execute-command`, JS's `!stop` perform function calls `agent.actions.stop()` which is already a no-op if nothing is running (since we interrupted before forwarding). So **no special case needed** — it flows naturally.

### 6C. Structured command protocol

With the command regex parser no longer in the user-message hot path, switch `brain-execute-command` from text to structured args:

```python
# tool_builder.py — before:
formatted = format_command_text(cmd.name, kwargs, param_order)
return await execute_fn(cmd.name, formatted)

# tool_builder.py — after:
return await execute_fn(cmd.name, kwargs)
```

```python
# MinecraftAgent._execute_command — before:
await self.bridge.sio.emit('brain-execute-command', {
    'command': command_name,
    'full_response': formatted_text,  # '!goToPlayer("steve", 3.0)'
})

# after:
await self.bridge.sio.emit('brain-execute-command', {
    'command': command_name,
    'args': args,  # {'player_name': 'steve', 'closeness': 3.0}
})
```

```javascript
// mindserver_proxy.js — before:
let parsed = parseCommandMessage(full_response);
command.perform(agent, ...parsed.args);

// after:
const command = getCommand('!' + data.command);
const paramNames = Object.keys(command.params || {});
const args = paramNames.map(p => data.args[p]);
command.perform(agent, ...args);
```

**Files:**
- `mindcraft_brain/tools/tool_builder.py` — remove `format_command_text()`, send structured args
- `mindcraft_brain/agent/minecraft_agent.py` — update `_execute_command()` signature and payload
- `server/src/agent/mindserver_proxy.js` — handle structured args in `brain-execute-command` handler
- `server/src/agent/commands/index.js` — remove `parseCommandMessage()`, `containsCommand()`, `commandRegex`, `argRegex` (dead code after this phase)

### 6D. Clean up dead JS command infrastructure

After 6A-6C, the following are unreferenced:
- `parseCommandMessage()` — was only used by `executeCommand()` for text parsing; brain path now uses structured args
- `containsCommand()` — was used in agent.js handleMessage; removed in 6A
- `commandExists()` — was used in agent.js handleMessage; removed in 6A
- `getCommandDocs()` — was used by `!help`; removed in Phase 5D
- `commandRegex` / `argRegex` — used by the above functions

**Keep:** `getCommand()` (used by structured execution), `executeCommand()` (if still called for the `!stop` text path — or remove if fully structured), `blacklistCommands()`, `isAction()`.

**Files:**
- `server/src/agent/commands/index.js` — remove dead functions and regex patterns

---

## Phase 7: Move Mode Decision Logic to Python

**Why:** The 10 modes (`self_preservation`, `unstuck`, `cowardice`, `self_defense`, `hunting`, `item_collecting`, `torch_placing`, `elbow_room`, `idle_staring`, `cheat`) contain decision logic ("should I flee?", "should I attack?", "should I place a torch?") that could be Python-owned. The *execution* (bot.pathfinder, bot.pvp, etc.) stays in JS.

This is the most complex phase because modes are real-time (300ms tick) and latency-sensitive.

### Mode Classification

| Mode | Latency Tolerance | Move to Python? | Rationale |
|------|-------------------|----------------|-----------|
| `self_preservation` | **Low** (drowning/burning) | No | Must react instantly. Simple condition checks. |
| `unstuck` | Medium | No | Pure positional check + random movement. No decision logic. |
| `cowardice` | **Low** (flee from hostiles) | No | Must react instantly. Simple distance check + flee. |
| `self_defense` | **Low** (attack back) | No | Must react instantly. |
| `hunting` | High (opportunistic) | Yes | "Should I hunt this animal?" is a judgment call. Python can decide based on inventory needs. |
| `item_collecting` | Medium | No | Simple: pick up nearby items. No decision logic. |
| `torch_placing` | High | Yes | "Is it dark enough to need a torch?" could use Python judgment. |
| `elbow_room` | High | No | Simple: move away from crowded players. |
| `idle_staring` | High | No | Animation only. No decisions. |

### Architecture: Mode Sensor + Python Policy

For modes that move to Python, split into sensor (JS) and policy (Python):

1. **Sensor (JS, real-time):** Detects the condition (e.g., "huntable mob within range"). Emits a structured event to Python.
2. **Policy (Python):** Decides what to do. Returns an action command back to JS.
3. **Executor (JS):** Receives the action and executes via mineflayer.

### Alternative: Enhanced behavior log only

A simpler approach: keep all modes in JS but enhance the behavior log so Python can see *why* modes fired and adjust strategy. This is lower effort and may be sufficient.

**Recommendation:** Start with the simpler approach (enhanced behavior log). Only move mode decisions to Python if we need smarter mode behavior (e.g., "don't hunt when we have plenty of food").

---

## Phase 8: Move Task System to Python

**Why:** The JS `tasks.js` (594 lines) handles task initialization, completion validation, multi-agent orchestration, and blueprint checking. Most of this is already duplicated in Python's `evals/` system.

### 8A. Consolidate task definitions

Move task definitions from JS settings to Python config:

- Task goal, setup commands, initial inventory, completion criteria → Python YAML/JSON
- Python handles world setup via RCON (`bridge.send_server_commands`)
- Python handles completion validation via bridge state

### 8B. Move completion checking to Python

Currently `task.isDone()` in JS checks inventory/construction/cooking validation. Python already does this in `evals/runner.py` via `get_inventory()`.

- Move `CookingCraftingTaskValidator` logic to Python
- Move `ConstructionTaskValidator` to Python (requires block state from bridge — add to `state-update`)
- Remove `tasks.js` completion loop; Python polls instead

### 8C. Multi-agent task orchestration

The "Hell's Kitchen" multi-agent task uses file-based progress tracking. Move to Python:

- Python orchestrates agent assignment
- Python tracks per-agent completion
- Python decides when overall task is done

**Files:**
- `mindcraft_brain/evals/task_eval.py` — expand to cover all task types
- `mindcraft_brain/evals/validators/` — new directory for task-specific validators
- `server/src/agent/tasks/` — reduce to stub that delegates to Python

---

## Phase 9: Settings Ownership

**Why:** Settings like `max_commands`, `show_command_syntax`, `blocked_actions`, `allow_vision`, etc. are currently JS-owned and Python has to receive them via the bridge or constructor args. Python should own configuration.

### 9A. Python config file

Create a unified Python config:

```yaml
# profiles/andy.yaml
name: andy
model: gateway/openai:gpt-4.1-nano
focus: gather
allow_coding: true
allow_vision: false
blocked_commands: []
modes:
  self_defense: true
  cowardice: true
  hunting: false
  # ...
```

### 9B. Push settings to JS

On brain connect, Python sends its config to JS:

```python
await bridge.sio.emit('brain-settings', {
    'agent_name': self.agent_name,
    'show_command_syntax': 'shortened',
    'chat_ingame': True,
    # ...
})
```

JS applies settings on receipt instead of loading from its own config.

---

## Phase 10: Final Cleanup

### 10A. Remove dead bridge events

- `brain-build-prompt` / `brain-build-prompt-result` (removed in Phase 5C)
- `brain-prompt-request` / `brain-prompt-response` (removed in Phase 5C)
- `brain-history-sync` (removed in Phase 5B)

### 10B. Update documentation

- Update MEMORY.md with new architecture
- Update README with new command flow

---

## Summary: What Stays in JS

After all phases, JS is responsible for **only**:

| Responsibility | Files | Why JS |
|---------------|-------|--------|
| Mineflayer connection + bot lifecycle | `agent.js` | Mineflayer is a Node.js library |
| Mineflayer skill execution (`perform` functions) | `commands/actions.js`, `commands/queries.js` | Direct bot API calls |
| Skill helpers | `library/skills.js` | Direct bot API calls |
| World state reads | `library/world.js` | Direct bot API calls |
| State broadcast | `library/full_state.js` | Assembles state for bridge |
| Action lifecycle (interrupt, timeout, resume) | `action_manager.js` | Tight mineflayer integration |
| SES code sandbox | `coder.js` | Runs JS code against mineflayer |
| Real-time modes (cowardice, self_defense, etc.) | `modes.js` | Latency-critical, every 300ms |
| Socket.io hub + RCON relay | `mindserver.js` | Central relay |
| Agent ↔ MindServer proxy | `mindserver_proxy.js` | Bridge plumbing |
| Vision capture (screenshot) | `vision/camera.js` | Three.js + prismarine-viewer |
| TTS audio playback | `speak.js` | OS-level audio, self-contained |
| `!` prefix interrupt | `agent.js` (3 lines) | Zero-latency action stop |

Everything else — reasoning, command parsing, query formatting, memory, conversation, task orchestration, configuration — lives in Python.

---

## Implementation Priority

| Phase | Effort | Impact | Dependencies |
|-------|--------|--------|-------------|
| **Phase 3** (Queries as local reads) | Medium | High — eliminates ~5 bridge round-trips per LLM turn | None |
| **Phase 4** (Crafting plan) | Medium | Medium — eliminates bridge round-trip + enables smarter planning | Recipe data extraction |
| **Phase 5** (Dead code cleanup) | Low | High — reduces JS surface area by ~40% | None |
| **Phase 6** (! = interrupt + forward + structured protocol) | Medium | High — eliminates JS command parsing, enables structured protocol | None |
| **Phase 7** (Mode decisions) | High | Low-Medium — modes already work fine | Phase 3 |
| **Phase 8** (Task system) | High | Medium — mostly affects evals | Phase 3, 5 |
| **Phase 9** (Settings) | Low | Medium — cleaner config story | Phase 5 |
| **Phase 10** (Final cleanup) | Low | Low — polish | All above |

**Recommended order:** 5 → 6 → 3 → 4 → 9 → 8 → 7 → 10

Start with dead code cleanup (Phase 5) — zero risk, immediately simplifies. Then the command path simplification (Phase 6) — this is the biggest architectural win, collapsing the JS command infrastructure into 3 lines. Then queries (Phase 3) for the latency win. The rest follows naturally.
