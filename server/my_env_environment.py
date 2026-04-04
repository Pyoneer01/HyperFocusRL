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
        >>> print(obs.echoed_message)  # "My Env environment ready!"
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

    def __init__(self):
        """Initialize the my_env environment."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count = 0

    def reset(self) -> MyObservation:
        """
        Reset the environment.

        Returns:
            MyObservation with a ready message
        """
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count += 1

        #prev_code
        # return MyObservation(
        #     echoed_message="My Env environment ready!",
        #     message_length=0,
        #     done=False,
        #     reward=0.0,
        # )

        return MyObservation(
            current_tab="home",
            time_spent=0,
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

        #prev_code
        # message = action.message
        # length = len(message)

        # # Simple reward: longer messages get higher rewards
        # reward = length * 0.1

        # return MyObservation(
        #     echoed_message=message,
        #     message_length=length,
        #     done=False,
        #     reward=reward,
        #     metadata={"original_message": message, "step": self._state.step_count},
        # )

        current_tab = action.switch_tab
        time_spent = self._state.step_count * 10  # example: time spent increases by 10 seconds each step
        reward = self.validate_tab(current_tab, time_spent)  # example: time_spent increases by 10 seconds each step
        
        return MyObservation(
            current_tab=current_tab,
            time_spent=time_spent,
            done=False,
            reward=reward,
            metadata ={"current_tab": current_tab, "time_spent": time_spent, "step": self._state.step_count},
        )

    @property
    def state(self) -> State:
        """
        Get the current environment state.

        Returns:
            Current State with episode_id and step_count
        """
        return self._state
    
    def validate_tab(self, tab_name: str, time_spent: int) -> int:

        useful_tabs = ["home", "leetcode", "geeksforgeeks", "w3schools"]
        distacting_tabs = ["facebook", "twitter", "instagram", "netflix", "youtube"]
        
        if tab_name in useful_tabs:
            return 1*(time_spent//60)  # reward 1 point for every minute spent on useful tabs
        elif tab_name in distacting_tabs:
            return -1*(time_spent//60)  # penalize 1 point for every minute spent on distracting tabs
        else:
            return 0  # no reward or penalty for other tabs