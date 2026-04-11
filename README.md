---
title: HyperFocusRL
emoji: 🧠
colorFrom: indigo
colorTo: indigo
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - reinforcement-learning
  - browser-management
---

# HyperFocusRL

A reinforcement learning environment for browser tab management, simulating user focus and productivity. The environment allows agents to learn optimal strategies for switching between tabs and managing time spent on each, rewarding focused behavior and penalizing distractions.

## Quick Start

The simplest way to use the HyperFocusRL environment is through the `MyEnv` class:

```python
from my_env import MyAction, MyEnv

try:
    # Create environment from Docker image
    my_env = MyEnv.from_docker_image("my_env-env:latest")

    # Reset
    result = my_env.reset()
    print(f"Reset: Current tab: {result.observation.current_tab}, Time spent: {result.observation.time_spent}")

    # Perform actions
    actions = [
        MyAction(switch_tab="work", stay_time=30),
        MyAction(switch_tab="social", stay_time=10),
        MyAction(switch_tab="work", stay_time=60)
    ]

    for action in actions:
        result = my_env.step(action)
        print(f"Switched to: '{action.switch_tab}' for {action.stay_time}s")
        print(f"  → Current tab: '{result.observation.current_tab}'")
        print(f"  → Time spent: {result.observation.time_spent}")
        print(f"  → Reward: {result.reward}")

finally:
    # Always clean up
    my_env.close()
```

That's it! The `MyEnv.from_docker_image()` method handles:
- Starting the Docker container
- Waiting for the server to be ready
- Connecting to the environment
- Container cleanup when you call `close()`

## Environment Details

### Actions
- `switch_tab`: String specifying the tab to switch to (e.g., "leetcode", "facebook", "home")
- `stay_time`: Integer specifying how long to stay on the tab in seconds (minimum 1)

### Observations
Each observation contains:
- `prev_tab`: The tab the user was on before the current action
- `current_tab`: The current active tab
- `time_spent`: Time spent on the current tab in seconds
- `step_count`: Number of steps taken in the current episode
- `elapsed_time`: Total time elapsed since episode start in seconds
- `done`: Boolean indicating if the episode has ended
- `reward`: The reward received for the last action

### Rewards
The reward system encourages productive behavior and penalizes distractions:

- **Steady rewards** (applied every step based on current tab):
  - Useful tabs (leetcode, geeksforgeeks, w3schools): +0.1
  - Distracting tabs (facebook, twitter, instagram, netflix, youtube): -0.1
  - Neutral tabs: 0.0

- **Switching rewards** (applied when changing tabs):
  - Time-based bonus/penalty for time spent on previous tab:
    - Leaving useful tab: +0.02 × time_spent
    - Leaving distracting tab: -0.03 × time_spent
  - Transition rewards:
    - From distracting to useful: +1.0
    - From useful to distracting: -1.0

Episodes end after 50 steps or when done is True.

## Building the Docker Image

Before using the environment, you need to build the Docker image:

```bash
# From project root
docker build -t my_env-env:latest -f server/Dockerfile .
```

## Deploying to Hugging Face Spaces

You can easily deploy your OpenEnv environment to Hugging Face Spaces using the `openenv push` command:

```bash
# From the environment directory (where openenv.yaml is located)
openenv push

# Or specify options
openenv push --namespace my-org --private
```

The `openenv push` command will:
1. Validate that the directory is an OpenEnv environment (checks for `openenv.yaml`)
2. Prepare a custom build for Hugging Face Docker space (enables web interface)
3. Upload to Hugging Face (ensuring you're logged in)

### Prerequisites

- Authenticate with Hugging Face: The command will prompt for login if not already authenticated

### Options

- `--directory`, `-d`: Directory containing the OpenEnv environment (defaults to current directory)
- `--repo-id`, `-r`: Repository ID in format 'username/repo-name' (defaults to 'username/env-name' from openenv.yaml)
- `--base-image`, `-b`: Base Docker image to use (overrides Dockerfile FROM)
- `--private`: Deploy the space as private (default: public)

### Examples

```bash
# Push to your personal namespace (defaults to username/env-name from openenv.yaml)
openenv push

# Push to a specific repository
openenv push --repo-id my-org/my-env

# Push with a custom base image
openenv push --base-image ghcr.io/meta-pytorch/openenv-base:latest

# Push as a private space
openenv push --private

# Combine options
openenv push --repo-id my-org/my-env --base-image custom-base:latest --private
```

After deployment, your space will be available at:
`https://huggingface.co/spaces/codeOrDie007/HyperFocusRL`

The deployed space includes:
- **Web Interface** at `/web` - Interactive UI for exploring the environment
- **API Documentation** at `/docs` - Full OpenAPI/Swagger interface
- **Health Check** at `/health` - Container health monitoring
- **WebSocket** at `/ws` - Persistent session endpoint for low-latency interactions

## Environment Details

### Action
**MyAction**: Contains browser tab switching actions
- `switch_tab` (str) - The tab to switch to (e.g., "leetcode", "facebook", "home")
- `stay_time` (int) - How long to stay on the tab in seconds (5-30 range)

### Observation
**MyObservation**: Contains current browser state
- `prev_tab` (str) - The tab the user was on before the current action
- `current_tab` (str) - The current active tab
- `time_spent` (int) - Time spent on the current tab in seconds
- `step_count` (int) - Number of steps taken in the current episode
- `elapsed_time` (int) - Total time elapsed since episode start in seconds
- `done` (bool) - Whether the episode has ended
- `reward` (float) - The reward received for the last action

### Reward
The reward system encourages productive behavior:
- **Steady rewards** (per step based on current tab):
  - Useful tabs (leetcode, geeksforgeeks, w3schools): +0.1
  - Distracting tabs (facebook, twitter, instagram, netflix, youtube): -0.1
  - Neutral tabs: 0.0
- **Switching rewards** (when changing tabs):
  - Time-based: Leaving useful tab (+0.02 × time_spent), leaving distracting tab (-0.03 × time_spent)
  - Transition: From distracting to useful (+1.0), from useful to distracting (-1.0)

## Advanced Usage

### Connecting to an Existing Server

If you already have a HyperFocusRL environment server running, you can connect directly:

```python
from my_env import MyEnv

# Connect to existing server
env = MyEnv(base_url="<ENV_HTTP_URL_HERE>")

# Use as normal
result = env.reset()
result = env.step(MyAction(switch_tab="leetcode", stay_time=20))
```

Note: When connecting to an existing server, `env.close()` will NOT stop the server.

### Using the Context Manager

The client supports context manager usage for automatic connection management:

```python
from my_env import MyAction, MyEnv

# Connect with context manager (auto-connects and closes)
with MyEnv(base_url="http://localhost:8000") as env:
    result = env.reset()
    print(f"Reset: Current tab: {result.observation.current_tab}")
    # Multiple steps with low latency
    tabs = ["leetcode", "facebook", "home"]
    for tab in tabs:
        result = env.step(MyAction(switch_tab=tab, stay_time=15))
        print(f"Switched to: {result.observation.current_tab}")
```

The client uses WebSocket connections for:
- **Lower latency**: No HTTP connection overhead per request
- **Persistent session**: Server maintains your environment state
- **Efficient for episodes**: Better for many sequential steps

### Concurrent WebSocket Sessions

The server supports multiple concurrent WebSocket connections. To enable this,
modify `server/app.py` to use factory mode:

```python
# In server/app.py - use factory mode for concurrent sessions
app = create_app(
    MyEnvironment,  # Pass class, not instance
    MyAction,
    MyObservation,
    max_concurrent_envs=4,  # Allow 4 concurrent sessions
)
```

Then multiple clients can connect simultaneously:

```python
from my_env import MyAction, MyEnv
from concurrent.futures import ThreadPoolExecutor

def run_episode(client_id: int):
    with MyEnv(base_url="http://localhost:8000") as env:
        result = env.reset()
        total_reward = 0
        for i in range(10):
            result = env.step(MyAction(switch_tab=f"tab_{client_id}", stay_time=i+1))
            total_reward += result.reward
        return client_id, total_reward

# Run 4 episodes concurrently
with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(run_episode, range(4)))
```

## Development & Testing

### Direct Environment Testing

Test the environment logic directly without starting the HTTP server:

```bash
# From the server directory
python3 server/my_env_environment.py
```

This verifies that:
- Environment resets correctly
- Step executes actions properly
- State tracking works
- Rewards are calculated correctly

### Running Locally

Run the server locally for development:

```bash
uvicorn server.app:app --reload
```

## Project Structure

```
my_env/
├── .dockerignore         # Docker build exclusions
├── __init__.py            # Module exports
├── README.md              # This file
├── openenv.yaml           # OpenEnv manifest
├── pyproject.toml         # Project metadata and dependencies
├── uv.lock                # Locked dependencies (generated)
├── client.py              # MyEnv client
├── models.py              # Action and Observation models
└── server/
    ├── __init__.py        # Server module exports
    ├── my_env_environment.py  # Core environment logic
    ├── app.py             # FastAPI application (HTTP + WebSocket endpoints)
    └── Dockerfile         # Container image definition
```
title: HyperFocusRL
emoji: 🚀
colorFrom: red
colorTo: red
sdk: docker
app_port: 8000
tags:
- streamlit
pinned: false
short_description: Simulating an RL browser tab environment
license: apache-2.0
---

