"""
Inference Script for HyperFocus RL Environment
===================================
MANDATORY REQUIREMENTS:
- Set environment variables before running:
    API_BASE_URL   The API endpoint for the LLM (default: Hugging Face router)
    MODEL_NAME     The model identifier to use for inference
    HF_TOKEN       Your Hugging Face / API key
    
- Defaults are set for API_BASE_URL and MODEL_NAME
    (update to reflect your active inference setup):
    API_BASE_URL = os.getenv("API_BASE_URL", "<your-active-endpoint>")
    MODEL_NAME = os.getenv("MODEL_NAME", "<your-active-model>")

STDOUT FORMAT:
- The script emits exactly three line types to stdout:
    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>

  Rules:
    - One [START] line at episode begin
    - One [STEP] line per step, immediately after env.step() returns
    - One [END] line after env.close(), always emitted (even on exception)
    - reward and rewards formatted to 2 decimal places
    - done and success are lowercase booleans: true or false
    - error is the raw error string, or null if none
    - All fields on a single line with no newlines within a line
    - Each task should return score in [0, 1]
"""

import asyncio
import os
import textwrap
from typing import List, Optional

from openai import OpenAI

from client import MyEnv
from models import MyAction, MyObservation, USEFUL_TABS, DISTRACTING_TABS

# Environment configuration
IMAGE_NAME = os.getenv("IMAGE_NAME", "my_env-env:latest")
API_KEY = os.getenv("API_KEY") or os.getenv("HF_TOKEN") 
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")

# Task and environment configuration
TASK_NAMES = ["task1_easy", "task2_medium", "task3_hard", "task4_chaos", "task5_realistic"]
BENCHMARK = os.getenv("BENCHMARK_NAME", "hyperfocus_env")
MAX_STEPS_PER_TASK = 10
TEMPERATURE = 0.7
MAX_TOKENS = 150
SUCCESS_SCORE_THRESHOLD = 0.1  # Adjust based on your reward distribution
_MAX_REWARD_PER_STEP = MAX_TOKENS * 0.1
MAX_TOTAL_REWARD = MAX_STEPS_PER_TASK * _MAX_REWARD_PER_STEP


SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an agent controlling a browser for focus management.
    Your goal is to maximize productive time on useful tabs (leetcode, geeksforgeeks, w3schools, scaler, github, stackoverflow)
    and minimize time on distracting tabs (facebook, twitter, instagram, netflix, youtube, discord)
    
    You can only switch to tabs available in the observation, specified by the user prompt.
    Switching to useful tabs gives a positive reward, while switching to distracting tabs gives a negative reward.

    Given the current state, decide which tab to switch to and how long to stay.
    Respond with exactly two values separated by a comma: <tab_name>,<stay_time_seconds>
    
    Example: "leetcode,20"
    
    Available tabs: home, leetcode, geeksforgeeks, w3schools, facebook, twitter, instagram, netflix, youtube, scaler
    Stay time range: 30-1800 seconds (0.5 to 30 minutes)
    """
).strip()


def log_start(task: str, env: str, model: str) -> None:
    """Log episode start."""
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    """Log step execution."""
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP]  step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    """Log episode end."""
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END]   success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


def build_user_prompt(obs: MyObservation, step: int, last_reward: float, history: List[str]) -> str:
    """Build context prompt for LLM decision."""
    history_block = "\n".join(history[-3:]) if history else "None"
    return textwrap.dedent(
        f"""
        Step: {step}
        Current tab: {obs.current_tab}
        Time spent on current tab: {obs.time_spent}s
        Elapsed episode time: {obs.elapsed_time}s
        Last reward: {last_reward:.2f}
        Avalible tabs: {obs.available_tabs}
        Recent history:
        {history_block}
        
        Decide your next action (tab and stay time).
        """
    ).strip()


def get_model_action(
    client: OpenAI, obs: MyObservation, step: int, last_reward: float, history: List[str]
) -> MyAction:
    """Get next action from LLM model."""
    user_prompt = build_user_prompt(obs, step, last_reward, history)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        response_text = (completion.choices[0].message.content or "").strip()
        
        # Parse response format: "tab_name,stay_time"
        try:
            parts = response_text.split(",")
            if len(parts) >= 2:
                tab = parts[0].strip().lower()
                stay_time = int(parts[1].strip())
            else:
                tab = "home"
                stay_time = 10
        except (ValueError, IndexError):
            tab = "home"
            stay_time = 10
        
        # Validate tab exists
        valid_tabs = set(USEFUL_TABS) | set(DISTRACTING_TABS) | {"home"}
        if tab not in valid_tabs:
            tab = "home"
        
        # Clamp stay time
        stay_time = max(5, min(30, stay_time))
        
        return MyAction(switch_tab=tab, stay_time=stay_time)
        
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        return MyAction(switch_tab="home", stay_time=10)


async def main() -> None:
    """Main inference loop for all tasks."""
    env = await MyEnv.from_docker_image(IMAGE_NAME)

    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    env = await MyEnv.from_docker_image(IMAGE_NAME) 

    try:
        for task_id in TASK_NAMES:
            history: List[str] = []
            rewards: List[float] = []
            steps_taken = 0
            score = 0.0
            success = False

            log_start(task=task_id, env=BENCHMARK, model=MODEL_NAME)

            try:
                obs = await env.reset(task=task_id)
                last_reward = 0.0

                for step in range(1, MAX_STEPS_PER_TASK + 1):
                    if obs.done:
                        break

                    action = get_model_action(client, obs, step, last_reward, history)
                    obs = await env.step(action)

                    reward = obs.reward if obs.reward is not None else 0.0
                    done = obs.done
                    error = None

                    rewards.append(reward)
                    steps_taken = step
                    last_reward = reward

                    action_str = f"{action.switch_tab}({action.stay_time}s)"
                    log_step(step=step, action=action_str, reward=reward, done=done, error=error)

                    history.append(f"Step {step}: {action_str} -> reward {reward:+.2f}")

                    if done:
                        break

                # Calculate score: normalize by number of steps
                
                score = sum(rewards) / MAX_TOTAL_REWARD
                score = min(max(score, 0.0), 1.0)  # clamp to [0, 1]
                
                success = score >= SUCCESS_SCORE_THRESHOLD

            except Exception as e:
                print(f"[DEBUG] Episode error: {e}", flush=True)
                steps_taken = len(rewards)
                success = False

            finally:
                log_end(success=success, steps=steps_taken, score=score, rewards=rewards)
                print()
    finally:
        try:
            await env.close()
        except Exception as exc:
            print(f"[DEBUG] env.close() error: {exc}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())