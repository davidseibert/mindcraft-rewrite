# Mindcraft JS→Python Migration Plan

## Vision

**JS = Dumb Pipe / Body.** JS handles mineflayer (bot control, world queries, event listeners) and the socket.io MindServer relay. It should not do any "thinking" — no LLM calls, no prompt building, no history management, no decision-making.

**Python = Brain.** Python owns all reasoning: LLM calls, prompt construction, history/memory, conversation flow, eval harness, task planning, and eventually NPC goal logic.

**Bridge = socket.io.** Already working. Python sends commands, JS executes them and returns results. JS pushes game-state snapshots, Python consumes them.

---

## Completed Work

### Phase 0 — Bridge ✅
- Python socket.io client (`MindcraftBridge`) connects to JS MindServer
- Pydantic models for state (`AgentFullState`) and protocol messages
- E2E tested: connect, receive state, send commands

### Phase 1 — LLM Delegation ✅
- `promptConvo()` delegates to Python brain when connected, JS fallback otherwise
- PydanticAI `Agent.run()` with message history conversion

### Phase 2 — Agentic Loop ✅
- Full `handleMessage()` loop in Python (text-based `!command()` syntax)
- Self-prompter loop in Python
- `brain-build-prompt` round-trip for JS to fill in game-state template variables

### Phase 3.1 — Native Tools + Evals ✅
- 55 Minecraft commands as PydanticAI native tools (no more `!command()` text parsing)
- `MinecraftAgent` with persistent history, self-prompting, task runner
- `pydantic_evals` harness: loads task JSON, creates agents, runs tasks, scores results
- 121 unit tests passing

---

## Remaining Phases

### Phase 4 — History & Memory (Python Owns Conversation State)

**Goal:** Move history management and memory summarization to Python. Currently JS `history.js` manages turns, triggers summarization, and saves/loads memory files. Python should own all of this.

#### 4a — History Management in Python
- Create `python/mindcraft_brain/history/history.py` with a `ConversationHistory` class
- Port turn management: `add(name, content)`, role mapping (name → user/assistant/system)
- Port the "max messages → splice oldest → summarize" logic
- Store turns as PydanticAI `ModelMessage` objects natively (no conversion needed)
- Save/load to `bots/<name>/memory.json` (same format for backward compat, or new format)
- Wire into `MinecraftAgent` to replace the inline `self.history` list

#### 4b — Memory Summarization in Python
- Port `promptMemSaving()` — this is just an LLM call with the `saving_memory` template
- Python calls PydanticAI to summarize old turns into a memory string
- No JS involvement needed — this is pure LLM + text

#### 4c — Memory Bank (Spatial Memory)
- Port `memory_bank.js` to Python — trivial key-value store `{name: [x,y,z]}`
- Expose via bridge: when the bot dies, JS emits an event with death position; Python stores it
- When Python needs places, it reads its own store (no JS round-trip)

#### New bridge events needed:
- `brain-agent-event` (generic): JS pushes game events (death + position, damage, etc.) to Python
- Or: extend `state-update` to include recent events

#### What stays in JS: Nothing for this phase. JS just pushes state updates.

---

### Phase 5 — Prompt Building (Python Owns the System Prompt)

**Goal:** Move prompt template rendering to Python. Currently Python sends a template to JS via `brain-build-prompt`, JS fills in `$STATS`, `$INVENTORY`, `$MEMORY`, etc., and returns the rendered string. This should flip: Python renders the template itself, asking JS only for raw game-state data.

#### 5a — Profile Loading in Python
- Port profile JSON loading: `_default.json` → base profile → agent profile merge chain
- Store profile config as a Pydantic model
- Python reads profiles directly from the `profiles/` directory

#### 5b — Game-State Variables via Bridge
- Instead of `brain-build-prompt` round-trip, Python reads game state from `self.bridge.agent_states[name]`
- The `AgentFullState` Pydantic model already exists and receives `state-update` pushes
- Extend `AgentFullState` if needed to include: position, health, hunger, biome, time of day, nearby entities, nearby blocks, equipment, modes
- May need a new `brain-get-state` request/response for on-demand fresh state (the push might be stale)

#### 5c — Template Rendering in Python
- Port `replaceStrings()` to Python
- Variables that come from game state (`$STATS`, `$INVENTORY`, `$ACTION`): render from `AgentFullState`
- Variables that are Python-native (`$NAME`, `$MEMORY`, `$SELF_PROMPT`, `$COMMAND_DOCS`, `$CONVO`, `$TO_SUMMARIZE`, `$LAST_GOALS`, `$BLUEPRINTS`): render from Python objects
- Variables that need embedding search (`$EXAMPLES`, `$CODE_DOCS`): see Phase 6

#### 5d — Remove `brain-build-prompt` Round-Trip
- Once Python renders its own prompts, delete the `brain-build-prompt` / `brain-build-prompt-result` events
- Remove `TOOL_USE_SYSTEM_TEMPLATE` hack from `minecraft_agent.py`
- System prompt is now fully Python-controlled

#### What stays in JS: Pushing game-state snapshots via `state-update`. Possibly a `brain-get-state` on-demand endpoint.

---

### Phase 6 — Embeddings & Examples (Python Owns Retrieval)

**Goal:** Move embedding-based retrieval (skill docs, conversation examples) to Python.

#### 6a — Embedding Model in Python
- Use a Python embedding library (e.g., `sentence-transformers`, or PydanticAI's embedding support, or just OpenAI embeddings API)
- Port `skill_library.js` cosine-similarity search to Python
- Index skill documentation strings (extracted from JSDoc comments in `skills.js` / `world.js`)

#### 6b — Conversation Examples
- Port `examples.js` example retrieval: embed few-shot examples, find most relevant ones for current context
- Load examples from profile JSON (`conversation_examples`, `coding_examples`)

#### 6c — Code Docs for Coder
- Port `$CODE_DOCS` variable: embed skill function docs, retrieve relevant ones for code generation

#### What stays in JS: The actual JSDoc source strings in `skills.js`/`world.js` (as reference data). Could be extracted to a JSON file during build.

---

### Phase 7 — Remaining LLM Calls (Python Owns All Reasoning)

**Goal:** Move the remaining LLM call types from JS to Python. Currently only `promptConvo` is delegated; four others still run in JS.

#### 7a — Code Generation (`promptCoding`)
- Python generates the code via LLM (using `coding` template + `$CODE_DOCS`)
- Python sends generated JS code to a new `brain-execute-code` bridge event
- JS receives code, stages it in the SES sandbox, executes it, returns result
- This is the trickiest one: the LLM output is JavaScript that must run in Node

#### 7b — Bot Response Decision (`promptShouldRespondToBot`)
- Pure LLM call, no mineflayer needed
- Python decides whether to respond to another bot's message
- Wire into conversation flow (depends on Phase 8)

#### 7c — Vision (`promptVision`)
- JS captures screenshot (mineflayer viewer), sends image buffer to Python via bridge event
- Python calls vision model, returns analysis
- New bridge event: `brain-vision-request` / `brain-vision-result`

#### 7d — Goal Setting (`promptGoalSetting`)
- Already deprecated in JS. If revived, do it in Python from the start.
- Could become a PydanticAI structured output call.

#### What stays in JS: Code execution sandbox (`coder.js` staging/SES), screenshot capture.

---

### Phase 8 — Conversation Manager (Python Owns Social Behavior)

**Goal:** Move bot-to-bot conversation scheduling and routing to Python.

#### 8a — Conversation State Machine
- Port `conversation.js` — in/outbound message queues, active conversation tracking, cooldowns
- Python decides: respond to this bot? Start a conversation? End it?
- Uses `promptShouldRespondToBot` from Phase 7b

#### 8b — Chat Routing
- Python decides where messages go (specific player, all chat, whisper)
- JS just executes `bot.chat()` / `bot.whisper()` on command

#### What stays in JS: `bot.chat()`, `bot.whisper()` — the actual Minecraft chat API calls.

---

### Phase 9 — NPC Goal Planning (Python Owns Strategic Behavior)

**Goal:** Move NPC goal planning and dependency resolution to Python. Execution stays in JS.

#### 9a — Item Goal Dependency Graph
- Port `item_goal.js` dependency resolution to Python
- Minecraft recipe/crafting data can come from `minecraft-data` npm package (extract to JSON) or a Python equivalent (`minecraft-data` has a Python port)
- Python plans the sequence of actions; JS executes each step

#### 9b — Construction/Build Goals
- Port `build_goal.js` planning logic (which blocks to place where) to Python
- JS just executes `placeBlock()` / `breakBlock()` calls

#### 9c — NPC Controller Decision Loop
- Port the day/night decision logic, goal selection, home/bed behavior
- Python tells JS what to do; JS does it

#### What stays in JS: All `skills.*` calls (placeBlock, collectBlock, craftRecipe, etc.), block state queries.

---

### Phase 10 — Cleanup & Thin JS

**Goal:** Remove dead JS code. JS should be a thin layer.

- Remove all 18 JS model adapters (`src/models/*.js`) — Python handles all LLM calls
- Remove `prompter.js` LLM call methods (keep only the game-state query helpers if needed)
- Remove JS `history.js` turn management (Python owns it)
- Remove JS `self_prompter.js` loop logic (keep only the thin signal relay)
- Remove Phase 1 ("prompt") and Phase 2 ("agentic") brain modes — only "agent" mode remains
- Remove `handleMessage()` JS fallback loop — if Python brain is not connected, the agent simply doesn't work
- Clean up `mindserver_proxy.js` — remove obsolete events

---

## Architecture End-State

```
┌─────────────────────────────────────┐
│           Python Brain              │
│                                     │
│  ┌───────────┐  ┌───────────────┐   │
│  │ PydanticAI│  │ History &     │   │
│  │ Agent     │  │ Memory        │   │
│  │ (tools)   │  │               │   │
│  └─────┬─────┘  └───────┬───────┘   │
│        │                │           │
│  ┌─────┴─────┐  ┌───────┴───────┐   │
│  │ Prompt    │  │ Conversation  │   │
│  │ Builder   │  │ Manager       │   │
│  └─────┬─────┘  └───────┬───────┘   │
│        │                │           │
│  ┌─────┴─────┐  ┌───────┴───────┐   │
│  │ Embeddings│  │ NPC Planner   │   │
│  │ & Examples│  │ (goals, deps) │   │
│  └─────┬─────┘  └───────┬───────┘   │
│        └────────┬───────┘           │
│                 │                   │
│         ┌───────┴───────┐           │
│         │ MindcraftBridge│          │
│         │ (socket.io)   │           │
│         └───────┬───────┘           │
└─────────────────┼───────────────────┘
                  │ socket.io
┌─────────────────┼───────────────────┐
│         ┌───────┴───────┐           │
│         │  MindServer   │           │
│         │  (relay only) │           │
│         └───────┬───────┘           │
│                 │                   │
│  ┌──────────────┼──────────────┐    │
│  │         JS Agent            │    │
│  │                             │    │
│  │  ┌─────────┐ ┌───────────┐  │    │
│  │  │mineflayer│ │ skills.js │  │    │
│  │  │  (bot)  │ │ world.js  │  │    │
│  │  └─────────┘ └───────────┘  │    │
│  │  ┌─────────┐ ┌───────────┐  │    │
│  │  │ modes.js│ │ commands/ │  │    │
│  │  │(reactive│ │ (perform) │  │    │
│  │  │ 300ms)  │ │           │  │    │
│  │  └─────────┘ └───────────┘  │    │
│  │  ┌─────────────────────┐    │    │
│  │  │ coder.js (sandbox)  │    │    │
│  │  └─────────────────────┘    │    │
│  └─────────────────────────────┘    │
│            JS Body                  │
└─────────────────────────────────────┘
```

---

## Suggested Order of Work

Phases 4-6 are **independent** and could be done in any order or in parallel. They each reduce JS's role without depending on each other.

Phase 7 depends on Phase 5 (prompt building) and Phase 6 (embeddings) for the full template system.

Phase 8 depends on Phase 7b (bot response decision).

Phase 9 is independent of 7-8 and can happen whenever.

Phase 10 is cleanup after everything else.

**Recommended sequence for learning value:**
1. **Phase 4** (History & Memory) — good intro, small scope, teaches Pydantic modeling
2. **Phase 5** (Prompt Building) — medium scope, teaches how the whole prompt pipeline works
3. **Phase 6** (Embeddings) — teaches RAG/embedding patterns in Python
4. **Phase 7** (Remaining LLM Calls) — teaches multi-model orchestration
5. **Phase 8** (Conversation Manager) — teaches async state machines
6. **Phase 9** (NPC Planning) — teaches planning/search algorithms
7. **Phase 10** (Cleanup) — satisfying deletion

---

## Running the Project

```bash
# JS side (MindServer + Minecraft)
doppler run -- node main.js

# Python brain (Phase 3 native tools, current default)
cd python && doppler run -- uv run python scripts/run_brain.py --agent andy --mode agent

# Python evals
cd python && doppler run -- uv run python scripts/run_eval.py --task_path ../tasks/example_tasks.json

# Tests
cd python && uv run python -m pytest
```
