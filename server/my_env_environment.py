# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
My Env Environment Implementation.

A simple test environment that echoes back messages sent to it.
Perfect for testing HTTP server infrastructure.
"""

from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import MyAction, MyObservation
except ImportError:
    from models import MyAction, MyObservation


class MyEnvironment(Environment):
    """
    A simple echo environment that echoes back messages.

    This environment is designed for testing the HTTP server infrastructure.
    It maintains minimal state and simply echoes back whatever message it receives.

    Example:
        >>> env = MyEnvironment()
        >>> obs = env.reset()
        >>> print(obs.echoed_message)  # "My Env environment ready!
        >>>
        >>> obs = env.step(MyAction(message="Hello"))
        >>> print(obs.echoed_message)  # "Hello"
        >>> print(obs.message_length)  # 5
    """

    # Enable concurrent WebSocket sessions.
    # Set to True if your environment isolates state between instances.
    # When True, multiple WebSocket clients can connect simultaneously, each
    # getting their own environment instance (when using factory mode in app.py).

    SUPPORTS_CONCURRENT_SESSIONS: bool = True
    MAX_STEPS: int = 50
    STEP_SECONDS: int = 10
    USEFUL_TABS = ("leetcode", "geeksforgeeks", "w3schools")
    DISTRACTING_TABS = ("facebook", "twitter", "instagram", "netflix", "youtube")

    TASK_CONFIGS = {
        "task1_easy": {
            "start_tab": "home",
            "step_seconds": 10,
            "max_steps": 20,
        },
        "task2_medium": {
            "start_tab": "facebook",
            "step_seconds": 10,
            "max_steps": 25,
        },
        "task3_hard": {
            "start_tab": "instagram",
            "step_seconds": 10,
            "max_steps": 30,
        },
    }

    def __init__(self):
        """Initialize the my_env environment."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count = 0
        self.task_id = "task1_easy"
        self.current_tab = "home"
        self.time_on_current = 0
        self.elapsed_time = 0    # time since beginning of episode
        self.step_seconds = self.STEP_SECONDS  # initial step duration, can be overridden by action
        self.max_steps = self.MAX_STEPS

    def reset(self, task_id: str = "task1_easy") -> MyObservation:
        """
        Reset the environment for a specific task difficulty.

        Args:
            task_id: Indicates the environment difficulty/task configuration.

        Returns:
            MyObservation with a ready message
        """
        config = self.TASK_CONFIGS.get(task_id, self.TASK_CONFIGS["task1_easy"])
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count += 1
        self.task_id = task_id
        self.current_tab = config["start_tab"]
        self.time_on_current = 0
        self.elapsed_time = 0
        self.step_seconds = config["step_seconds"]
        self.max_steps = config["max_steps"]

        return MyObservation(
            current_tab=self.current_tab,
            time_spent=0,
            step_count=self._state.step_count,
            elapsed_time=self.elapsed_time,
            done=False,
            reward=0.0,
        )

    def step(self, action: MyAction) -> MyObservation:  # type: ignore[override]
        """
        Execute a step in the environment by echoing the message.

        Args:
            action: MyAction containing the message to echo

        Returns:
            MyObservation with the echoed message and its length
        """
        self._state.step_count += 1

        self.time_on_current += self.step_seconds
        self.elapsed_time += self.step_seconds

        print(self.current_tab)
        prev_tab = self.current_tab
        prev_time = self.time_on_current

        next_tab = action.switch_tab
        switched = next_tab != self.current_tab
        self.step_seconds = getattr(action, "stay_time", self.STEP_SECONDS) # step duration for next tab, fallback is default STEP_SECONDS
        self.current_tab = next_tab

        if switched:
            self.time_on_current = 0

        prev_cat = "useful" if prev_tab in self.USEFUL_TABS else "distracting" if prev_tab in self.DISTRACTING_TABS else "neutral"
        curr_cat = "useful" if self.current_tab in self.USEFUL_TABS else "distracting" if self.current_tab in self.DISTRACTING_TABS else "neutral"

        reward = reward = self.compute_reward(
            prev_tab_cat = prev_cat,
            current_tab_cat = curr_cat,
            time_spent = prev_time,
            switched = switched
        )

        done = self._state.step_count >= self.max_steps
        
        print(self._state.step_count, self.time_on_current)

        return MyObservation(
            prev_tab=prev_tab,
            current_tab=self.current_tab,
            time_spent=self.time_on_current,
            step_count=self._state.step_count,
            elapsed_time=self.elapsed_time,
            done=done,
            reward=reward,
            metadata={"current_tab": self.current_tab, "time_spent": self.time_on_current, "step": self._state.step_count},
        )

    @property
    def state(self) -> State:
        """
        Get the current environment state.

        Returns:
            Current State with episode_id and step_count
        """
        return self._state
    
    def compute_reward(self,
        prev_tab_cat: str,
        current_tab_cat: str,
        time_spent: float,
        switched: bool,
        action: str = ""
    ) -> float:

        reward = 0.0

        # Steady reward based on current tab category
        if current_tab_cat == "useful":
            reward += 0.1
        elif current_tab_cat == "distracting":
            reward -= 0.1
        
        if switched:
            #time based reward 
            if prev_tab_cat == "useful":
                reward += 0.02 * time_spent
            elif prev_tab_cat == "distracting":
                reward -= 0.03 * time_spent

            #reward based on transition
            if prev_tab_cat == "distracting" and current_tab_cat == "useful":
                reward += 1.0
            elif prev_tab_cat == "useful" and current_tab_cat == "distracting":
                reward -= 1.0
        
        return reward
