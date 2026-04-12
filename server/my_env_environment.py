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
from openenv.core.env_server.types import Optional, State
import random

try:
    from ..models import MyAction, MyObservation, MyState, USEFUL_TABS, DISTRACTING_TABS, ALL_TABS
except ImportError:
    from models import MyAction, MyObservation, MyState, USEFUL_TABS, DISTRACTING_TABS, ALL_TABS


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
        >>> print(obs.reward)  # 0.1 (reward for productive tab)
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
        self.tabs = list(ALL_TABS)  # default tabs, can be overridden by task
        self.enable_random_events = False
        self.focus_streak = 0
        self.enable_fatigue = False
        self.volatility = 0.0 # stable value for random events, can be increased for more chaos

    def reset(self, task_id: Optional[str] = None) -> MyObservation:
        """
        Reset the environment to initial state.

        Returns:
            MyObservation with initial tab set to "home" and zero time spent
        """
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self.internal_state.reset_count += 1
        self.internal_state.current_tab = "home"
        self.internal_state.time_on_current = 0.0
        self.internal_state.elapsed_time = 0.0
        self.internal_state.step_seconds = self.STEP_SECONDS
        self.enable_random_events = False
        self.enable_fatigue = False
        self.focus_streak = 0
        self.volatility = 0.0

        if task_id is None:
            tasks = ["task1_easy", "task2_medium", "task3_switching", "task4_chaos", "task5_realistic"]
            task_id = tasks[self.internal_state.reset_count % len(tasks)]


        if task_id == "task1_easy":
            self.tabs = ["home", "google", "leetcode", "youtube"]

        elif task_id == "task2_medium":
            self.tabs = ["home", "google", "leetcode", "gfg", "youtube", "instagram"]

        elif task_id == "task3_switching":
            self.tabs = ["home", "google", "leetcode", "gfg", "youtube", "instagram", "twitter"]

        elif task_id == "task4_chaos": #objective is to recover from distractions that the agent did not choose, simulating real-world unpredictability
            self.tabs = ["home", "google", "leetcode", "gfg", "w3schools", "youtube", "instagram", "twitter"]
            self.volatility = 0.3
            self.enable_random_events = True

        elif task_id == "task5_realistic":
            self.tabs = ALL_TABS
            self.enable_fatigue = True

        return MyObservation(
            current_tab="home",
            time_spent=0,
            step_count=self._state.step_count,
            elapsed_time=self.internal_state.elapsed_time,
            prev_tab="home",
            available_tabs=tuple(self.tabs),
            done=False,
            reward=0.0,
        )

    def step(self, action: MyAction) -> MyObservation:  # type: ignore[override]
        """
        Execute a step in the environment.

        Applies agent action, injects stochastic events, applies fatigue,
        computes reward, and returns updated observation.
        """

        # Increment step 
        self._state.step_count += 1

        prev_tab = self.internal_state.current_tab

        # Validate and apply action 
        next_tab = action.switch_tab if action.switch_tab in self.tabs else "home"
        stay_time = max(1, int(getattr(action, "stay_time", self.STEP_SECONDS)))

        switched = next_tab != prev_tab

        # Apply tab switch
        self.internal_state.current_tab = next_tab

        # Reset time on tab if switched
        if switched:
            self.internal_state.time_on_current = 0.0

        # Determine categories 
        def get_category(tab: str) -> str:
            if tab in USEFUL_TABS:
                return "productive"
            elif tab in DISTRACTING_TABS:
                return "distracting"
            return "neutral"

        prev_cat = get_category(prev_tab)
        curr_cat = get_category(self.internal_state.current_tab)

        # Update focus streak (for fatigue) 
        if curr_cat == "productive":
            self.focus_streak += 1
        else:
            self.focus_streak = 0

        # Apply fatigue (affects effective time) 
        effective_time = self.apply_fatigue(stay_time, curr_cat)

        # Apply random events (stochastic dynamics)
        event = self.apply_random_event()

        if event:
            if event["type"] == "forced_switch":
                forced_tab = event["new_tab"]
                if forced_tab in self.tabs:
                    self.internal_state.current_tab = forced_tab
                    curr_cat = get_category(forced_tab)
                    switched = True

            elif event["type"] == "time_cut":
                reduction = float(event["reduction"])
                effective_time *= reduction

        # Update time tracking 
        self.internal_state.time_on_current += effective_time
        self.internal_state.elapsed_time += effective_time

        # Compute reward 
        reward = self.compute_reward(
            prev_tab_cat=prev_cat,
            current_tab_cat=curr_cat,
            time_spent=effective_time,
            switched=switched,
        )

        # Check termination 
        done = self._state.step_count >= self.MAX_STEPS

        # Return observation
        return MyObservation(
            prev_tab=prev_tab,
            current_tab=self.internal_state.current_tab,
            time_spent=self.internal_state.time_on_current,
            step_count=self._state.step_count,
            elapsed_time=self.internal_state.elapsed_time,
            available_tabs=tuple(self.tabs),
            done=done,
            reward=reward,
            metadata={
                "effective_time": effective_time,
                "focus_streak": self.focus_streak,
                "event_triggered": event is not None,
            },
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
    
    def apply_random_event(self):

        if random.random() < self.volatility and self.enable_random_events:

            event_type = random.choice([
                "forced_switch",
                "time_cut",
            ])

            if event_type == "forced_switch":
                return {
                    "type": "forced_switch",
                    "new_tab": random.choice(self.tabs)
                }

            elif event_type == "time_cut":
                return {
                    "type": "time_cut",
                    "reduction": random.uniform(0.3, 0.7)
                }

        return None

    def apply_fatigue(self, time_spent: float, current_cat: str) -> float:

        if current_cat == "productive" and self.enable_fatigue:
            # fatigue increases with streak
            fatigue_factor = max(0.5, 1 - (self.focus_streak * 0.05))
            return time_spent * fatigue_factor

        return time_spent