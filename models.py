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
    

    # prev_code
    # Action for the My Env environment - just a message to echo.
    # message: str = Field(..., description="Message to echo back")
    
    switch_tab : str = Field(default="home", description="Tab to switch to")


class MyObservation(Observation):
    """Observation from the My Env environment - the echoed message."""

    #prev_code
    # echoed_message: str = Field(default="", description="The echoed message")
    # message_length: int = Field(default=0, description="Length of the echoed message")

    current_tab : str = Field(default="home", description="Current browser tab of user")
    time_spent : int = Field(default=0, description="Time spent on current tab in seconds")
