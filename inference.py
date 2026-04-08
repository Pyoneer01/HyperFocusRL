"""
Baseline inference script for the HyperFocus RL Environment.

Uses a HEURISTIC policy (Focus greedy algorithm) - NO LLM required.
Deterministic, reproducible, fast (~seconds for all 3 tasks).

Output format: [START]/[STEP]/[END] per hackathon spec.
"""

from __future__ import annotations

import sys

from server.my_env_environment import MyEnvironment
from models import MyAction, MyObservation


def baseline_policy(obs: MyObservation) -> MyAction:
    """Heuristic baseline for focus management: avoid distractions, maximize useful time."""

    USEFUL_TABS = ("leetcode", "geeksforgeeks", "w3schools")
    DISTRACTING_TABS = ("facebook", "twitter", "instagram", "netflix", "youtube")

    current_tab = obs.current_tab
    time_spent = obs.time_spent

    # Determine category
    if current_tab in USEFUL_TABS:
        category = "useful"
    elif current_tab in DISTRACTING_TABS:
        category = "distracting"
    else:
        category = "neutral"

    # Heuristic decisions
    if category == "distracting":
        # Switch to useful tab immediately, short stay
        next_tab = "leetcode"  # Default useful tab
        stay_time = 5
    elif category == "useful":
        # Stay on useful tab, longer time
        next_tab = current_tab
        stay_time = 20  # Stay longer
    else:  # neutral
        # Switch to useful tab
        next_tab = "leetcode"
        stay_time = 10

    return MyAction(
        switch_tab=next_tab,
        stay_time=stay_time,
    )


def main():
    env = MyEnvironment()

    for task_id in ["task1_easy", "task2_medium", "task3_hard"]:
        print(f"[START] task={task_id} env=hyperfocus_env model=heuristic_baseline")

        obs = env.reset(task_id=task_id)
        done = False
        step = 0
        rewards = []

        while not done and step < 20:
            action = baseline_policy(obs)
            obs = env.step(action)
            done = obs.done
            reward = obs.reward if obs.reward is not None else 0.0
            rewards.append(reward)
            step += 1

            error = "null"  # No error handling in this simple env
            print(
                f"[STEP]  step={step} action={action.switch_tab} "
                f"reward={reward:.2f} done={str(done).lower()} error={error}"
            )

        final_score = rewards[-1] if (done and rewards) else 0.0
        success = done  # Assume success if completed
        rewards_str = ",".join(f"{r:.2f}" for r in rewards)

        print(
            f"[END]   success={str(success).lower()} steps={step} "
            f"score={final_score:.2f} rewards={rewards_str}"
        )
        print()


if __name__ == "__main__":
    main()