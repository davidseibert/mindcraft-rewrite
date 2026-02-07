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

### Phase 4 — History & Memory ✅
- `ConversationHistory` class with sliding window summarization
- Memory truncation, backward-compatible `memory.json` persistence
- Full history logging to `bots/<name>/histories/<timestamp>.json`
- `MemoryBank` for spatial memory (trivial `{name: [x,y,z]}` store)
- `messages_to_chat_dicts()` / `chat_dicts_to_messages()` / `stringify_turns()` helpers

### Phase 5 — Focus & System Prompt ✅
- **5a — Focus-based tool selection:** 7 focus areas, core commands always available, `setFocus` meta-tool
- **5b — Python owns the system prompt:** `renderer.py` replaces all `$VARIABLE` placeholders from `AgentFullState`
- Removed `brain-build-prompt` round-trip — no more JS dependency for prompt rendering
- JS `full_state.js` extended with `nearby.blockTypes` and `nearby.entityCounts`

### Phase 6 — Embeddings & Skill Library ✅
- Pure Python cosine similarity + Jaccard word overlap fallback
- Async OpenAI embedding service
- Semantic skill doc search (`SkillLibrary`) with 48 static skill docs extracted from JS
- `$CODE_DOCS` placeholder for Phase 7a coding template

### Phase 7a — Code Generation ✅
- `CodeGenerator` PydanticAI agent generates JS code with retry loop (5 attempts, 3 no-code retries)
- Bridge: `execute_code()` sends to JS SES sandbox, returns `CodeExecutionResult`
- `newAction` tool in `control` focus when coding enabled, absent otherwise

### Phase 7b — Bot Response Decision ✅
- `bot_responder.py` — `should_respond_to_bot()` LLM call using `_default.json` `bot_responder` template
- Template with `$NAME`, `$ACTION`, `$TO_SUMMARIZE` placeholders → PydanticAI agent returns "respond" or "ignore"
- Defaults to "respond" on error (fail-open for conversation flow)

### Phase 7c — Vision (`promptVision`) ✅
- `VisionInterpreter` in `python/mindcraft_brain/vision/interpreter.py` — PydanticAI multimodal agent
- `VISION_ANALYSIS_TEMPLATE` ported from `_default.json` `image_analysis` field
- Bridge: `capture_vision()` + `brain-vision-capture` / `brain-vision-capture-result` round-trip
- JS `mindserver_proxy.js`: handler does `bot.lookAt()` + `camera.capture()` + base64 encode + center block
- `lookAtPlayer` / `lookAtPosition` become Python-native tools when `allow_vision=True`
- Vision tools available in all focus areas when enabled (matches JS behavior)
- `--allow-vision` CLI flag in `run_brain.py` and `run_eval.py` — single source of truth (injects `allow_vision: true` into JS create-agent settings)
- 348 unit tests passing (+8 new vision interpreter tests)
- What stays in JS: Screenshot capture via mineflayer viewer Camera

### Phase 8 — Agent Lifecycle ✅
- `main.js`: headless startup by default (empty `profiles` array), MindServer only
- `mindserver.js`: auto-destroy agent on brain disconnect when mode is `agent`
- `agent.js`: no JS fallback in `agent` mode — returns false instead of falling through to JS LLM
- `run_brain.py`: `--profile` flag loads profile JSON, creates agent via MindServer, destroys in `finally` block
- `init_message: ""` suppresses JS auto-message; `load_memory: False` prevents JS memory load
- Double-destroy safe: both Python `finally` and MindServer disconnect handler may fire; second is no-op

### Phase 9 — Conversation Manager ✅
- `ConversationManager` in `python/mindcraft_brain/conversation/manager.py` — per-agent conversation state machine
- `bot_responder.py` — LLM decides whether to respond when busy (ported from JS `promptShouldRespondToBot`)
- Bridge: `send_bot_chat()` + `brain-bot-chat` handler in `client.py`
- JS: `mindserver.js` relays `brain-bot-chat` (agent→brain) and `brain-send-bot-chat` (brain→target agent)
- JS: `mindserver_proxy.js` forwards `chat-message` to Python in `agent` mode; `brain-chat-output` uses `openChat` directly
- `startConversation`/`endConversation` are Python-native tools (call ConversationManager directly, not forwarded to JS)
- Response scheduling: fast delay (200ms), long delay (5s), LLM decision, talk-over detection — ports JS logic
- "Am I busy?" = `command_lock.locked()`; "Is other busy?" = `bridge.agent_states[other].action.isIdle`
- Monitor loop: detects partner timeout (doubling wait limit), partner disconnection (10s grace)
- `route_response()` on MinecraftAgent: routes to bot (send_to_bot) if in conversation, else open chat
- `_handle_message_for_convo()`: LLM call without routing (ConversationManager routes the response)
- Self-prompter pause/resume: `pause_self_prompting()` + `_resume_self_prompting()` with `_self_prompt_paused` flag
- `run_brain.py`: registers `bot_chat_handler` on bridge → `convo_manager.receive_from_bot()`

### Phase 10 — Executor Sub-Agents (replaces NPC Goal Planning) ✅
- Deterministic planner: `KNOWN_RECIPES` for wooden_pickaxe, stone_pickaxe, iron_ingot, shears
- `make_plan()` produces `[PlanStep, ...]` with inventory-aware skipping and count adjustment
- `TaskExecutor`: focused sub-agent per step (gather, craft, smelt, hunt) with minimal tool sets
- Task-type tool sets (~6-9 commands each) much tighter than focus areas (~18-22)
- Task-type-specific system prompts (short, imperative, 4 lines)
- Deterministic inventory check after each turn (reads `bridge.agent_states`, not LLM)
- `MinecraftAgent.run_task()` tries planned execution first, falls back to flat loop
- `_extract_target_from_goal()` matches goal text against known recipe keys
- `UsageLimits(request_limit=200)` on all self-prompt loops (PydanticAI default 50 was too low)
- `run_eval.py` uses executor by default; `run_brain.py` has `--use-executor` flag

### Infrastructure Improvements ✅
- **Pydantic AI Gateway**: All scripts default to `gateway/` model prefix (e.g. `gateway/openai:gpt-4.1-nano`)
- **Logfire instrumentation**: `logfire.instrument_pydantic_ai(include_binary_content=True)` in all scripts (must be called before pydantic-ai imports)
- **JS no longer needs API keys**: `main.js` sets dummy `OPENAI_API_KEY` if not present — JS model adapters are constructed but never called in `agent` mode
- **JS server runs without Doppler**: `node main.js` (no `doppler run` needed)

### Test count: 348 unit tests passing

---

## Remaining Phases

### Phase 11 — Cleanup & Thin JS

**Goal:** Remove dead JS code. JS should be a thin layer.

- Remove all 18 JS model adapters (`src/models/*.js`) — Python handles all LLM calls
- Remove `prompter.js` LLM call methods (keep only the game-state query helpers if needed)
- Remove JS `history.js` turn management (Python owns it)
- Remove JS `self_prompter.js` loop logic (keep only the thin signal relay)
- Remove Phase 1 ("prompt") and Phase 2 ("agentic") brain modes — only "agent" mode remains
- Remove `handleMessage()` JS fallback loop — if Python brain is not connected, the agent simply doesn't work
- Clean up `mindserver_proxy.js` — remove obsolete events
- Remove dummy API key workaround from `main.js` (no model adapters to construct)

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
│  │ Embeddings│  │ Executor &    │   │
│  │ & Skills  │  │ Planner       │   │
│  └─────┬─────┘  └───────┬───────┘   │
│        │                │           │
│  ┌─────┴─────┐  ┌───────┴───────┐   │
│  │ CodeGen   │  │ Vision        │   │
│  │           │  │ Interpreter   │   │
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

## Running the Project

```bash
# JS side (MindServer only, headless — no agents spawned, no API keys needed)
node main.js

# Python brain (creates + destroys agent automatically)
cd python && doppler run -- uv run python scripts/run_brain.py --profile ../andy.json

# Python brain with vision
cd python && doppler run -- uv run python scripts/run_brain.py --profile ../andy.json --allow-vision

# Python brain with specific model via gateway
cd python && doppler run -- uv run python scripts/run_brain.py --profile ../andy.json --model gateway/openai:gpt-4o

# Python evals
cd python && doppler run -- uv run python scripts/run_eval.py --task_path ../tasks/example_tasks.json
cd python && doppler run -- uv run python scripts/run_shears_eval.py --model gateway/openai:gpt-4o-mini

# Tests
cd python && uv run python -m pytest
```
