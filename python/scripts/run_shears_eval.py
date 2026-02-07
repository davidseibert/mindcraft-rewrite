"""Simple eval: can the agent craft shears?

Usage:
    cd python ; doppler run -- uv run python scripts/run_shears_eval.py

Assumes:
    - Minecraft server + MindServer running (doppler run -- node main.js)
    - Iron ore, coal, cobblestone, and logs placed near spawn
"""

from __future__ import annotations

import argparse
import asyncio

import logfire

logfire.configure(send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai(include_binary_content=True)

from pydantic_evals import Case, Dataset

from mindcraft_brain.evals.task_eval import (
    AgentTaskData,
    TaskExpected,
    TaskInputs,
    TaskOutput,
    TaskSuccessEvaluator,
)
from run_eval import run_single_task

DEFAULT_MODEL = "gateway/openai:gpt-4.1-nano"
AGENT_NAME = "andy"
PROFILE_PATH = "../andy.json"
SERVER_URL = "http://localhost:8080"


async def main(model: str, allow_vision: bool = False) -> None:
    dataset: Dataset[TaskInputs, TaskOutput, TaskExpected] = Dataset(
        cases=[
            Case(
                name="craft_shears",
                inputs=TaskInputs(
                    goal=(
                        "Craft a pair of shears. Look around for resources you need"
                        " — there should be iron ore, coal, cobblestone, and logs nearby."
                    ),
                    timeout=300,
                    agents=[
                        AgentTaskData(
                            name=AGENT_NAME,
                            goal=(
                                "Craft a pair of shears. Look around for resources you need"
                                " — there should be iron ore, coal, cobblestone, and logs nearby."
                            ),
                        ),
                    ],
                ),
                expected_output=TaskExpected(target="shears", number_of_target=1),
            ),
        ],
        evaluators=[TaskSuccessEvaluator()],
    )

    async def task(inputs: TaskInputs) -> TaskOutput:
        return await run_single_task(inputs, model, PROFILE_PATH, SERVER_URL, allow_vision=allow_vision)

    report = await dataset.evaluate(
        task=task,
        name="shears-eval",
        max_concurrency=1,
    )
    report.print(include_output=True, include_expected_output=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple shears crafting eval")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"PydanticAI model string (default: {DEFAULT_MODEL})")
    parser.add_argument("--allow-vision", action="store_true",
                        help="Enable vision analysis (lookAtPlayer/lookAtPosition use Python LLM)")
    args = parser.parse_args()

    try:
        asyncio.run(main(args.model, allow_vision=args.allow_vision))
    except KeyboardInterrupt:
        logfire.info("Eval stopped by user.")
