# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
My Env Environment Implementation.

A browser tab management environment for reinforcement learning that simulates
user focus and productivity. Agents learn optimal strategies for switching
between productive and distracting tabs, with rewards for focused behavior.
"""

from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import MyAction, MyObservation, MyState, USEFUL_TABS, DISTRACTING_TABS
except ImportError:
    from models import MyAction, MyObservation, MyState


class MyEnvironment(Environment):
    """
    A browser tab management environment for reinforcement learning.

    This environment simulates user focus and productivity by managing browser tabs.
    Agents learn to switch between productive and distracting tabs, with rewards
    encouraging focused behavior and penalizing distractions.

    Example:
        >>> env = MyEnvironment()
        >>> obs = env.reset()
        >>> print(obs.current_tab)  # "home"
        >>>
        >>> obs = env.step(MyAction(switch_tab="leetcode", stay_time=30))
        >>> print(obs.current_tab)  # "leetcode"
        >>> print(obs.reward)  # 0.1 (reward for useful tab)
    """

    # Enable concurrent WebSocket sessions.
    # Set to True if your environment isolates state between instances.
    # When True, multiple WebSocket clients can connect simultaneously, each
    # getting their own environment instance (when using factory mode in app.py).

    SUPPORTS_CONCURRENT_SESSIONS: bool = True
    MAX_STEPS: int = 50
    STEP_SECONDS: int = 10

    def __init__(self):
        """Initialize the my_env environment."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self.internal_state = MyState()

    def reset(self) -> MyObservation:
        """
        Reset the environment to initial state.

        Returns:
            MyObservation with initial tab set to "home" and zero time spent
        """
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self.internal_state.reset_count += 1
        self.internal_state.current_tab = "home"
        self.internal_state.time_on_current = 0
        self.internal_state.elapsed_time = 0
        self.internal_state.step_seconds = self.STEP_SECONDS

        return MyObservation(
            current_tab="home",
            time_spent=0,
            step_count=self._state.step_count,
            elapsed_time=self.internal_state.elapsed_time,
            done=False,
            reward=0.0,
        )

    def step(self, action: MyAction) -> MyObservation:  # type: ignore[override]
        """
        Execute a step in the environment by switching to a new tab.

        Args:
            action: MyAction containing the tab to switch to and stay time

        Returns:
            MyObservation with updated tab state, time spent, and reward
        """
        self._state.step_count += 1

        self.internal_state.time_on_current += self.internal_state.step_seconds
        self.internal_state.elapsed_time += self.internal_state.step_seconds

        prev_tab = self.internal_state.current_tab
        prev_time = self.internal_state.time_on_current

        next_tab = action.switch_tab
        switched = next_tab != self.internal_state.current_tab
        self.internal_state.step_seconds = getattr(action, "stay_time", self.STEP_SECONDS) # step duration for next tab, fallback is default STEP_SECONDS
        self.internal_state.current_tab = next_tab

        if switched:
            self.internal_state.time_on_current = 0

        prev_cat = "useful" if prev_tab in USEFUL_TABS else "distracting" if prev_tab in DISTRACTING_TABS else "neutral"
        curr_cat = "useful" if self.internal_state.current_tab in USEFUL_TABS else "distracting" if self.internal_state.current_tab in DISTRACTING_TABS else "neutral"

        reward = reward = self.compute_reward(
            prev_tab_cat = prev_cat,
            current_tab_cat = curr_cat,
            time_spent = prev_time,
            switched = switched
        )

        done = self._state.step_count >= self.MAX_STEPS
        
        print(self._state.step_count, self.internal_state.time_on_current, self.internal_state.current_tab, prev_tab, reward, done, flush=True)

        return MyObservation(
            prev_tab=prev_tab,
            current_tab=self.internal_state.current_tab,
            time_spent=self.internal_state.time_on_current,
            step_count=self._state.step_count,
            elapsed_time=self.internal_state.elapsed_time,
            done=done,
            reward=reward,
            metadata={"current_tab": self.internal_state.current_tab, "time_spent": self.internal_state.time_on_current, "step": self._state.step_count},
        )

    @property
    def state(self) -> State:
        """
        Get the current environment state.

        Returns:
            Current State with episode_id and step_count
        """
        return self._state
    
    def compute_reward(
        self,
        prev_tab_cat: str,
        current_tab_cat: str,
        time_spent: float,
        switched: bool,
    ) -> float:
        reward = 0.0

        # 1. Base reward (tab type)

        if current_tab_cat == "productive":
            reward += 2.0
        elif current_tab_cat == "distracting":
            reward -= 3.0
        else:  # neutral (home, etc.)
            reward += 0.5

        # 2. Time-based reward (encourage longer focus on productive tabs, discourage lingering on distractions)
        if current_tab_cat == "productive":
            reward += 0.12 * time_spent   # encourage longer focus
        elif current_tab_cat == "distracting":
            reward -= 0.18 * time_spent   # strongly punish wasting time

        # 3. Switching penalty to discourage tab hopping, focus is affected by frequent switching
        if switched:
            reward -= 0.6 

        # 4. Directional bonus/penalty
        # Reward moving from distraction → productive
        if prev_tab_cat == "distracting" and current_tab_cat == "productive":
            reward += 2.5

        # Penalize moving from productive → distracting
        if prev_tab_cat == "productive" and current_tab_cat == "distracting":
            reward -= 3.5


        # 5. Consistency bonus (implicit streak)
        if prev_tab_cat == "productive" and current_tab_cat == "productive":
            reward += 1.0  # staying focused is good

        # 6. Anti-idle / anti-exploit measures
        if time_spent < 10:
            reward -= 0.5  # discourage very short actions

        # Clamp reward (stability for training + fairness)
        reward = max(min(reward, 10.0), -10.0)

        return reward