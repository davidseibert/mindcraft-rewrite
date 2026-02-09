"""Unified CLI for Mindcraft Python brain.

Usage:
    doppler run -- uv run python main.py brain --agent-name andy
    doppler run -- uv run python main.py mod "/time set day"   # sends via RCON
    doppler run -- uv run python main.py setup
    doppler run -- uv run python main.py run --iterations 3
    doppler run -- uv run python main.py eval --task-path tasks/example_tasks.json
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Annotated, Any, Optional

import logfire
import typer

logfire.configure(send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai()


from pydantic_ai import Embedder
from pydantic_ai.settings import ModelSettings

from brain.agent.minecraft_agent import MinecraftAgent
from brain.bridge.client import MindcraftBridge
from brain.embeddings.skill_library import SkillLibrary
from brain.evals.baselines import BASELINES
from brain.evals.world_setup import reset_world, setup_task
from brain.models.protocol import BrainHandleMessage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger().addHandler(logfire.LogfireLoggingHandler(fallback=logging.NullHandler()))
logger = logging.getLogger("main")

app = typer.Typer(add_completion=False)


OLLAMA_NUM_CTX = 8192


def _build_model_settings(
    model: str,
    temperature: float | None = None,
    max_tokens: int | None = None,
    top_p: float | None = None,
) -> ModelSettings | None:
    """Build ModelSettings from CLI options."""
    kwargs: dict[str, Any] = {}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if top_p is not None:
        kwargs["top_p"] = top_p
    if model.startswith("ollama:"):
        kwargs["extra_body"] = {"options": {"num_ctx": OLLAMA_NUM_CTX}}
    return ModelSettings(**kwargs) if kwargs else None


# ---------------------------------------------------------------------------
# brain — interactive bot
# ---------------------------------------------------------------------------

async def _brain(
    model: str,
    model_settings: ModelSettings | None,
    server_url: str,
    agent_name: str,
    initial_focus: str,
    embedding_model: str,
    allow_insecure_coding: bool,
    code_timeout: float,
    relevant_docs: int,
    use_executor: bool,
    allow_vision: bool,
) -> None:
    """Create a bot, register as brain, and run until Ctrl+C."""
    bridge = MindcraftBridge(server_url=server_url)
    profile = {"name": agent_name}

    logger.info("Connecting to MindServer at %s ...", server_url)
    await bridge.connect()

    logger.info("Creating agent %s via MindServer...", agent_name)
    create_settings: dict[str, Any] = {
        "profile": profile,
        "init_message": "",
        "load_memory": False,
        "allow_insecure_coding": allow_insecure_coding,
        "code_timeout_mins": code_timeout,
    }
    if allow_vision:
        create_settings["allow_vision"] = True
    await bridge.create_agent(create_settings)
    logger.info("Waiting for agent %s to be in game...", agent_name)
    await bridge.wait_for_agent_in_game(agent_name)

    # Set up embedder + skill library
    embedder = Embedder(embedding_model)
    skill_library = SkillLibrary(embedder=embedder)

    mc_agent = MinecraftAgent(
        bridge,
        model,
        agent_name,
        initial_focus=initial_focus,
        skill_library=skill_library,
        allow_insecure_coding=allow_insecure_coding,
        code_timeout_mins=code_timeout,
        relevant_docs_count=relevant_docs,
        use_executor=use_executor,
        allow_vision=allow_vision,
        model_settings=model_settings,
    )

    # Init skill library (embeddings) in parallel with waiting for state
    logger.info("Waiting for initial state from JS...")
    await asyncio.gather(
        mc_agent.init(),
        bridge.wait_for_state(),
    )
    mc_agent.refresh_system_prompt()
    logger.info("System prompt loaded (%d chars)", len(mc_agent._system_prompt))

    # Register event handlers before brain registration so no messages are missed
    async def handle_message(msg: BrainHandleMessage) -> None:
        try:
            await mc_agent.handle_message(msg.source, msg.message, msg.behavior_log)
        finally:
            await bridge.send_handle_message_done(msg.agent_name, msg.id, True)

    bridge.set_handle_message_handler(handle_message)

    async def bot_chat_handler(
        agent_name: str, sender: str, message: str, start: bool, end: bool
    ) -> None:
        await mc_agent.convo_manager.receive_from_bot(sender, message, start, end)

    bridge.set_bot_chat_handler(bot_chat_handler)

    async def self_prompt_control(
        agent: str, action: str, prompt: str | None
    ) -> None:
        if action in ("pause", "stop"):
            await mc_agent.stop_self_prompting()

    bridge.set_self_prompt_handler(self_prompt_control)

    logger.info("Registering as brain for agent: %s", agent_name)
    await bridge.register_as_brain(agent_name, mode="agent")

    logger.info("Brain running (model=%s). Press Ctrl+C to stop.", model)

    try:
        await bridge.sio.wait()
    except asyncio.CancelledError:
        pass
    finally:
        logger.info("Shutting down brain...")
        try:
            await bridge.destroy_agent(agent_name)
        except Exception:
            logger.warning(
                "Failed to destroy agent %s", agent_name, exc_info=True
            )
        await bridge.disconnect()


DEFAULT_MODEL = "gateway/openai:gpt-4o-mini"

@app.command()
def brain(
    model: Annotated[str, typer.Option(help="PydanticAI model string")] = DEFAULT_MODEL,
    temperature: Annotated[Optional[float], typer.Option(help="Model temperature")] = None,
    max_tokens: Annotated[Optional[int], typer.Option(help="Max tokens per response")] = None,
    top_p: Annotated[Optional[float], typer.Option(help="Top-p (nucleus sampling)")] = None,
    server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
    agent_name: Annotated[str, typer.Option(help="Bot name (overridden by profile)")] = "andy",
    focus: Annotated[str, typer.Option(help="Initial focus area")] = "gather",
    embedding_model: Annotated[str, typer.Option(help="Embedding model for skill library")] = "openai:text-embedding-3-small",
    allow_coding: Annotated[bool, typer.Option(help="Enable newAction code generation")] = True,
    code_timeout: Annotated[float, typer.Option(help="Code execution timeout in minutes (-1=default)")] = -1,
    relevant_docs: Annotated[int, typer.Option(help="Number of relevant skill docs for coding")] = 5,
    use_executor: Annotated[bool, typer.Option(help="Use deterministic task executor")] = True,
    allow_vision: Annotated[bool, typer.Option(help="Enable vision tools")] = False,
) -> None:
    """Create a bot and run the brain interactively (Ctrl+C to stop)."""
    model_settings = _build_model_settings(model, temperature, max_tokens, top_p)

    try:
        asyncio.run(
            _brain(
                model=model,
                model_settings=model_settings,
                server_url=server,
                agent_name=agent_name,
                initial_focus=focus,
                embedding_model=embedding_model,
                allow_insecure_coding=allow_coding,
                code_timeout=code_timeout,
                relevant_docs=relevant_docs,
                use_executor=use_executor,
                allow_vision=allow_vision,
            )
        )
    except KeyboardInterrupt:
        logger.info("Brain stopped by user.")


# ---------------------------------------------------------------------------
# mod — one-shot server command
# ---------------------------------------------------------------------------

@app.command()
def mod(
    command: Annotated[str, typer.Argument(help="Server command to execute (e.g. '/give andy diamond 64')")],
    server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
) -> None:
    """Send a server command via RCON."""
    async def _mod() -> None:
        bridge = MindcraftBridge(server_url=server)
        await bridge.connect()
        await bridge.send_server_commands([command], wait=False)
        await asyncio.sleep(0.5)
        await bridge.disconnect()

    asyncio.run(_mod())


# ---------------------------------------------------------------------------
# setup — world reset + task setup (via mod bot)
# ---------------------------------------------------------------------------

@app.command()
def setup(
    server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
    task_file: Annotated[Optional[str], typer.Option(help="Task JSON file for setup commands")] = None,
) -> None:
    """Reset world and run setup commands via RCON."""
    async def _setup() -> None:
        bridge = MindcraftBridge(server_url=server)
        try:
            await bridge.connect()

            logger.info("Resetting world via RCON...")
            await reset_world(bridge, [], wait=False)

            if task_file:
                with open(task_file) as f:
                    tasks = json.load(f)
                # Run setup for first task
                task_id, task_def = next(iter(tasks.items()))
                logger.info("Running setup for task: %s", task_id)
                await setup_task(bridge, "andy", task_def, wait=False)

            logger.info("Setup complete.")
        finally:
            await bridge.disconnect()

    asyncio.run(_setup())


# ---------------------------------------------------------------------------
# run — baseline eval (N iterations of a single task)
# ---------------------------------------------------------------------------

BASELINE_TASK: dict[str, Any] = {
    "goal": "Collect the nearby oak logs and craft a crafting table.",
    "initial_inventory": {},
    "setup_commands": [
        "/setblock 3 -57 3 oak_log",
        "/setblock 3 -56 3 oak_log",
    ],
    "target": "crafting_table",
    "number_of_target": 1,
    "timeout": 300,
}


async def _run(
    task: dict[str, Any],
    iterations: int,
    model: str,
    model_settings: ModelSettings | None,
    server_url: str,
    agent_name: str,
    use_executor: bool,
    allow_insecure_coding: bool,
    allow_vision: bool,
    embedding_model: str = "openai:text-embedding-3-small",
) -> list[dict[str, Any]]:
    """Run the task for N iterations, reusing the same bot."""
    from brain.evals.runner import get_inventory

    bridge = MindcraftBridge(server_url=server_url)
    results: list[dict[str, Any]] = []
    target = task["target"]
    needed = task.get("number_of_target", 1)
    timeout = task.get("timeout", 300)

    try:
        await bridge.connect()

        # Create bot once
        settings: dict[str, Any] = {
            "profile": {"name": agent_name, "model": model},
            "allow_vision": allow_vision,
            "allow_insecure_coding": allow_insecure_coding,
        }
        try:
            await bridge.create_agent(settings)
            logger.info("Created agent: %s", agent_name)
        except RuntimeError as e:
            if "already exists" in str(e).lower():
                logger.info("Agent %s already exists, reusing", agent_name)
            else:
                raise

        await bridge.wait_for_agent_in_game(agent_name)

        # Drop-and-ack handler for messages during setup (RCON chat noise)
        async def _noop_handle(msg: BrainHandleMessage) -> None:
            await bridge.send_handle_message_done(msg.agent_name, msg.id, False)

        bridge.set_handle_message_handler(_noop_handle)
        await bridge.register_as_brain(agent_name, mode="agent")

        # Init shared resources once
        embedder = Embedder(embedding_model)
        skill_library = SkillLibrary(embedder=embedder)
        await asyncio.gather(skill_library.init(), bridge.wait_for_state())

        for i in range(iterations):
            logger.info("=== Iteration %d/%d ===", i + 1, iterations)

            await reset_world(bridge, [agent_name])
            await setup_task(bridge, agent_name, task)

            # Fresh agent each iteration (clean conversation history)
            mc_agent = MinecraftAgent(
                bridge,
                model,
                agent_name,
                skill_library=skill_library,
                allow_insecure_coding=allow_insecure_coding,
                use_executor=use_executor,
                allow_vision=allow_vision,
                model_settings=model_settings,
            )
            mc_agent.refresh_system_prompt()

            try:
                used_cmd = await asyncio.wait_for(
                    mc_agent.run_task(goal=task["goal"], timeout=timeout),
                    timeout=timeout + 30,
                )
            except asyncio.TimeoutError:
                logger.warning("Hard timeout on iteration %d", i + 1)
                used_cmd = False

            inv = get_inventory(bridge, agent_name)
            count = inv.get(target, 0)
            success = count >= needed

            result = {
                "iteration": i + 1,
                "success": success,
                "target_count": count,
                "inventory": inv,
                "used_command": used_cmd,
            }
            results.append(result)

            status = "PASS" if success else "FAIL"
            logger.info(
                "Iteration %d: %s (%s=%d/%d)",
                i + 1, status, target, count, needed,
            )

    except Exception as e:
        logger.exception("Fatal error: %s", e)
    finally:
        try:
            await bridge.destroy_agent(agent_name)
        except Exception:
            logger.warning("Failed to destroy agent", exc_info=True)
        await bridge.disconnect()

    return results


@app.command()
def run(
    model: Annotated[str, typer.Option(help="PydanticAI model string")] = DEFAULT_MODEL,
    iterations: Annotated[int, typer.Option(help="Number of times to run the task")] = 1,
    temperature: Annotated[Optional[float], typer.Option(help="Model temperature")] = None,
    max_tokens: Annotated[Optional[int], typer.Option(help="Max tokens per response")] = None,
    top_p: Annotated[Optional[float], typer.Option(help="Top-p (nucleus sampling)")] = None,
    timeout: Annotated[float, typer.Option(help="Task timeout in seconds")] = 300,
    server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
    agent_name: Annotated[str, typer.Option(help="Bot name")] = "andy",
    use_executor: Annotated[bool, typer.Option(help="Use deterministic task executor")] = True,
    allow_coding: Annotated[bool, typer.Option(help="Allow code generation (newAction)")] = True,
    allow_vision: Annotated[bool, typer.Option(help="Enable vision tools")] = False,
    embedding_model: Annotated[str, typer.Option(help="Embedding model for skill library")] = "openai:text-embedding-3-small",
) -> None:
    """Reset world, set up task, and run the agent N times."""
    model_settings = _build_model_settings(model, temperature, max_tokens, top_p)

    task = dict(BASELINE_TASK)
    task["timeout"] = timeout

    results = asyncio.run(
        _run(
            task=task,
            iterations=iterations,
            model=model,
            model_settings=model_settings,
            server_url=server,
            agent_name=agent_name,
            use_executor=use_executor,
            allow_insecure_coding=allow_coding,
            allow_vision=allow_vision,
            embedding_model=embedding_model,
        )
    )

    # Summary
    passed = sum(1 for r in results if r["success"])
    total = len(results)
    typer.echo("")
    typer.echo(f"Results: {passed}/{total} passed")
    for r in results:
        status = "PASS" if r["success"] else "FAIL"
        typer.echo(f"  [{status}] iteration {r['iteration']}: {r['target_count']}x {BASELINE_TASK['target']}")


# ---------------------------------------------------------------------------
# eval — dataset evaluation
# ---------------------------------------------------------------------------

@app.command(name="eval")
def eval_cmd(
    task_path: Annotated[str, typer.Option(help="Path to task JSON file")],
    model: Annotated[str, typer.Option(help="PydanticAI model string")] = DEFAULT_MODEL,
    agent_name: Annotated[str, typer.Option(help="Base agent name")] = "andy",
    server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
    allow_vision: Annotated[bool, typer.Option(help="Enable vision tools")] = False,
    embedding_model: Annotated[str, typer.Option(help="Embedding model for skill library")] = "openai:text-embedding-3-small",
) -> None:
    """Run task evaluations from a JSON dataset."""
    from brain.evals.runner import run_single_task
    from brain.evals.task_eval import TaskInputs, TaskOutput, load_task_dataset

    async def _eval() -> None:
        dataset = load_task_dataset(task_path)
        logger.info("Loaded %d tasks from %s", len(dataset.cases), task_path)

        async def task(inputs: TaskInputs) -> TaskOutput:
            return await run_single_task(
                inputs, model, agent_name, server,
                allow_vision=allow_vision,
                embedding_model=embedding_model,
            )

        report = await dataset.evaluate(
            task=task,
            name="mindcraft-eval",
            max_concurrency=1,
        )
        report.print(include_output=True, include_expected_output=True)

    try:
        asyncio.run(_eval())
    except KeyboardInterrupt:
        logger.info("Eval stopped by user.")


# ---------------------------------------------------------------------------
# baseline — predefined smoke-test tasks
# ---------------------------------------------------------------------------

baseline_app = typer.Typer(
    name="baseline",
    help="Predefined baseline tasks for smoke-testing the agent.",
)
app.add_typer(baseline_app)


def _make_baseline_command(
    task_dict: dict[str, Any], description: str
) -> typer.models.CommandFunctionType:
    """Factory that returns a Typer command function wired to a specific baseline task."""

    def command(
        model: Annotated[str, typer.Option(help="PydanticAI model string")] = DEFAULT_MODEL,
        iterations: Annotated[int, typer.Option(help="Number of times to run the task")] = 1,
        temperature: Annotated[Optional[float], typer.Option(help="Model temperature")] = None,
        max_tokens: Annotated[Optional[int], typer.Option(help="Max tokens per response")] = None,
        top_p: Annotated[Optional[float], typer.Option(help="Top-p (nucleus sampling)")] = None,
        server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
        agent_name: Annotated[str, typer.Option(help="Bot name")] = "andy",
        use_executor: Annotated[bool, typer.Option(help="Use deterministic task executor")] = True,
        allow_coding: Annotated[bool, typer.Option(help="Allow code generation (newAction)")] = True,
        allow_vision: Annotated[bool, typer.Option(help="Enable vision tools")] = False,
        embedding_model: Annotated[str, typer.Option(help="Embedding model for skill library")] = "openai:text-embedding-3-small",
    ) -> None:
        model_settings = _build_model_settings(model, temperature, max_tokens, top_p)

        results = asyncio.run(
            _run(
                task=dict(task_dict),
                iterations=iterations,
                model=model,
                model_settings=model_settings,
                server_url=server,
                agent_name=agent_name,
                use_executor=use_executor,
                allow_insecure_coding=allow_coding,
                allow_vision=allow_vision,
                embedding_model=embedding_model,
            )
        )

        passed = sum(1 for r in results if r["success"])
        total = len(results)
        typer.echo("")
        typer.echo(f"Results: {passed}/{total} passed")
        for r in results:
            status = "PASS" if r["success"] else "FAIL"
            typer.echo(f"  [{status}] iteration {r['iteration']}: {r['target_count']}x {task_dict['target']}")

    command.__doc__ = description
    return command


for _name, (_task, _desc) in BASELINES.items():
    baseline_app.command(name=_name, help=_desc)(_make_baseline_command(_task, _desc))


if __name__ == "__main__":
    app()
