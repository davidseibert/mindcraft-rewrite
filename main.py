"""Unified CLI for Mindcraft Python brain.

Usage:
    doppler run -- uv run python main.py brain --profile profiles/andy.json
    doppler run -- uv run python main.py mod "/time set day"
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

from pydantic_ai.settings import ModelSettings

from mindcraft_brain.agent.minecraft_agent import MinecraftAgent
from mindcraft_brain.bridge.client import MindcraftBridge
from mindcraft_brain.embeddings.service import EmbeddingService
from mindcraft_brain.embeddings.skill_library import SkillLibrary
from mindcraft_brain.evals.world_setup import reset_world, setup_task
from mindcraft_brain.models.protocol import BrainHandleMessage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("main")

app = typer.Typer(add_completion=False)

# ---------------------------------------------------------------------------
# brain — interactive bot
# ---------------------------------------------------------------------------

async def _brain(
    profile_path: str | None,
    model: str,
    model_settings: ModelSettings | None,
    server_url: str,
    agent_name: str,
    bots_dir: str,
    load_mem: bool,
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

    # Load profile JSON and derive agent name
    if profile_path:
        with open(profile_path) as f:
            profile = json.load(f)
        agent_name = profile["name"]
        logger.info("Loaded profile from %s (agent=%s)", profile_path, agent_name)
    else:
        profile = None
        logger.info(
            "No --profile specified, expecting agent '%s' to already exist",
            agent_name,
        )

    logger.info("Connecting to MindServer at %s ...", server_url)
    await bridge.connect()

    # If we have a profile, create the agent (Python owns lifecycle)
    if profile:
        logger.info("Creating agent %s via MindServer...", agent_name)
        create_settings: dict[str, Any] = {
            "profile": profile,
            "init_message": "",
            "load_memory": False,
        }
        if allow_vision:
            create_settings["allow_vision"] = True
        await bridge.create_agent(create_settings)
        logger.info("Waiting for agent %s to be in game...", agent_name)
        await bridge.wait_for_agent_in_game(agent_name)

    logger.info("Registering as brain for agent: %s", agent_name)
    await bridge.register_as_brain(agent_name, mode="agent")

    # Set up embedding service + skill library
    embedding_svc = EmbeddingService(model=embedding_model)
    skill_library = SkillLibrary(embedding_service=embedding_svc)

    mc_agent = MinecraftAgent(
        bridge,
        model,
        agent_name,
        bots_dir=bots_dir,
        initial_focus=initial_focus,
        skill_library=skill_library,
        allow_insecure_coding=allow_insecure_coding,
        code_timeout_mins=code_timeout,
        relevant_docs_count=relevant_docs,
        use_executor=use_executor,
        allow_vision=allow_vision,
        model_settings=model_settings,
    )

    if load_mem:
        data = mc_agent.conversation.load()
        if data:
            logger.info(
                "Loaded memory (%d chars, %d turns)",
                len(data.memory),
                len(data.turns),
            )
        else:
            logger.info("No existing memory file found.")

    # Init skill library (embeddings) in parallel with waiting for state
    logger.info("Waiting for initial state from JS...")
    await asyncio.gather(
        mc_agent.init(),
        bridge.wait_for_state(),
    )
    mc_agent.refresh_system_prompt()
    logger.info("System prompt loaded (%d chars)", len(mc_agent._system_prompt))

    # Register event handlers
    async def handle_message(msg: BrainHandleMessage) -> None:
        try:
            await mc_agent.handle_message(msg.source, msg.message)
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
        if action == "start" and prompt:
            await mc_agent.start_self_prompting(prompt)
        elif action in ("pause", "stop"):
            await mc_agent.stop_self_prompting()

    bridge.set_self_prompt_handler(self_prompt_control)

    logger.info("Brain running (model=%s). Press Ctrl+C to stop.", model)

    try:
        await bridge.sio.wait()
    except asyncio.CancelledError:
        pass
    finally:
        logger.info("Shutting down brain...")
        if profile:
            try:
                await bridge.destroy_agent(agent_name)
            except Exception:
                logger.warning(
                    "Failed to destroy agent %s", agent_name, exc_info=True
                )
        await bridge.disconnect()


@app.command()
def brain(
    profile: Annotated[str, typer.Option(
        help="Path to profile JSON (creates/destroys agent automatically)",
    )] = "andy.json",
    model: Annotated[str, typer.Option(help="PydanticAI model string")] = "gateway/openai:gpt-4.1-nano",
    temperature: Annotated[Optional[float], typer.Option(help="Model temperature")] = None,
    max_tokens: Annotated[Optional[int], typer.Option(help="Max tokens per response")] = None,
    top_p: Annotated[Optional[float], typer.Option(help="Top-p (nucleus sampling)")] = None,
    server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
    agent_name: Annotated[str, typer.Option(help="Bot name (overridden by profile)")] = "andy",
    bots_dir: Annotated[str, typer.Option(help="Path to bots directory")] = "./bots",
    load_mem: Annotated[bool, typer.Option(help="Load memory from bots/<name>/memory.json")] = False,
    focus: Annotated[str, typer.Option(help="Initial focus area")] = "gather",
    embedding_model: Annotated[str, typer.Option(help="Embedding model for skill library")] = "text-embedding-3-small",
    allow_coding: Annotated[bool, typer.Option(help="Enable newAction code generation")] = True,
    code_timeout: Annotated[float, typer.Option(help="Code execution timeout in minutes (-1=default)")] = -1,
    relevant_docs: Annotated[int, typer.Option(help="Number of relevant skill docs for coding")] = 5,
    use_executor: Annotated[bool, typer.Option(help="Use deterministic task executor")] = True,
    allow_vision: Annotated[bool, typer.Option(help="Enable vision tools")] = False,
) -> None:
    """Create a bot and run the brain interactively (Ctrl+C to stop)."""
    ms_kwargs: dict[str, Any] = {}
    if temperature is not None:
        ms_kwargs["temperature"] = temperature
    if max_tokens is not None:
        ms_kwargs["max_tokens"] = max_tokens
    if top_p is not None:
        ms_kwargs["top_p"] = top_p
    model_settings = ModelSettings(**ms_kwargs) if ms_kwargs else None

    try:
        asyncio.run(
            _brain(
                profile_path=profile,
                model=model,
                model_settings=model_settings,
                server_url=server,
                agent_name=agent_name,
                bots_dir=bots_dir,
                load_mem=load_mem,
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
    """Send a server command through the mod bot."""
    async def _mod() -> None:
        bridge = MindcraftBridge(server_url=server)
        await bridge.connect()
        await bridge.send_server_commands("mod", [command], wait=False)
        await asyncio.sleep(0.5)
        await bridge.disconnect()

    asyncio.run(_mod())


# ---------------------------------------------------------------------------
# setup — world reset + task setup (via mod bot)
# ---------------------------------------------------------------------------

@app.command()
def setup(
    server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
    agent_name: Annotated[str, typer.Option(help="Bot to route commands through")] = "mod",
    task_file: Annotated[Optional[str], typer.Option(help="Task JSON file for setup commands")] = None,
) -> None:
    """Reset world and run setup commands via the mod bot."""
    async def _setup() -> None:
        bridge = MindcraftBridge(server_url=server)
        try:
            await bridge.connect()
            await bridge.wait_for_agent_in_game(agent_name)

            logger.info("Resetting world via %s...", agent_name)
            await reset_world(bridge, [], cmd_agent=agent_name, wait=False)

            if task_file:
                with open(task_file) as f:
                    tasks = json.load(f)
                # Run setup for first task
                task_id, task_def = next(iter(tasks.items()))
                logger.info("Running setup for task: %s", task_id)
                await setup_task(bridge, agent_name, task_def, wait=False)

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
) -> list[dict[str, Any]]:
    """Run the task for N iterations, reusing the same bot."""
    from mindcraft_brain.evals.runner import get_inventory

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
        await bridge.register_as_brain(agent_name, mode="agent")

        # Init shared resources once
        embedding_svc = EmbeddingService()
        skill_library = SkillLibrary(embedding_service=embedding_svc)
        await asyncio.gather(skill_library.init(), bridge.wait_for_state())

        for i in range(iterations):
            logger.info("=== Iteration %d/%d ===", i + 1, iterations)

            await reset_world(bridge, [agent_name], cmd_agent="mod")
            await setup_task(bridge, agent_name, task, cmd_agent="mod")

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
    model: Annotated[str, typer.Option(help="PydanticAI model string")] = "gateway/openai:gpt-4.1-nano",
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
) -> None:
    """Reset world, set up task, and run the agent N times."""
    ms_kwargs: dict[str, Any] = {}
    if temperature is not None:
        ms_kwargs["temperature"] = temperature
    if max_tokens is not None:
        ms_kwargs["max_tokens"] = max_tokens
    if top_p is not None:
        ms_kwargs["top_p"] = top_p
    model_settings = ModelSettings(**ms_kwargs) if ms_kwargs else None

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
    model: Annotated[str, typer.Option(help="PydanticAI model string")] = "gateway/openai:gpt-4.1-nano",
    profile: Annotated[str, typer.Option(help="Path to base profile JSON")] = "andy.json",
    server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
    allow_vision: Annotated[bool, typer.Option(help="Enable vision tools")] = False,
) -> None:
    """Run task evaluations from a JSON dataset."""
    from mindcraft_brain.evals.runner import run_single_task
    from mindcraft_brain.evals.task_eval import TaskInputs, TaskOutput, load_task_dataset

    async def _eval() -> None:
        dataset = load_task_dataset(task_path)
        logger.info("Loaded %d tasks from %s", len(dataset.cases), task_path)

        async def task(inputs: TaskInputs) -> TaskOutput:
            return await run_single_task(
                inputs, model, profile, server, allow_vision=allow_vision,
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


if __name__ == "__main__":
    app()
