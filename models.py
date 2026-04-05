# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the My Env Environment.

The my_env environment is a simple test environment that echoes back messages.
"""

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class MyAction(Action):
    

    switch_tab: str = Field(default="home", description="Tab to switch to")
    stay_seconds: int = Field(
        default=10,
        ge=1,
        description="Requested duration to stay on the tab (seconds)",
    )


class MyObservation(Observation):
    """Observation from the My Env environment - the echoed message."""


    prev_tab: str = Field(default="home", description="Previous browser tab of user")
    current_tab: str = Field(default="home", description="Current browser tab of user")
    time_spent: int = Field(default=0, description="Time spent on current tab in seconds")
    step_count: int = Field(default=0, description="Number of steps in the episode")
    elapsed_time: int = Field(default=0, description="Elapsed episode time in seconds")
