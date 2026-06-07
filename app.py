import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import random

st.set_page_config(page_title="Q-Learning Maze Solver", layout="wide")

st.title("🤖 Q-Learning Maze Solver")

st.write("""
This project demonstrates Reinforcement Learning using Q-Learning.
The agent learns how to reach the goal while avoiding obstacles.
""")

st.subheader("Q-Learning Formula")

st.latex(
    r"Q(s,a)=Q(s,a)+\alpha\left[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\right]"
)


# -------------------------------
# Sidebar Parameters
# -------------------------------

st.sidebar.header("Training Parameters")

alpha = st.sidebar.slider(
    "Learning Rate (α)",
    min_value=0.1,
    max_value=1.0,
    value=0.1,
    step=0.1
)

gamma = st.sidebar.slider(
    "Discount Factor (γ)",
    min_value=0.1,
    max_value=1.0,
    value=0.9,
    step=0.1
)

epsilon = st.sidebar.slider(
    "Exploration Rate (ε)",
    min_value=0.0,
    max_value=1.0,
    value=0.2,
    step=0.05
)

episodes = st.sidebar.slider(
    "Episodes",
    min_value=100,
    max_value=5000,
    value=1000,
    step=100
)

# -------------------------------
# Environment
# -------------------------------

grid_size = 5

goal = (4, 4)

obstacles = [
    (1, 1),
    (2, 2),
    (3, 1)
]

n_states = grid_size * grid_size
n_actions = 4

Q = np.zeros((n_states, n_actions))

# -------------------------------
# Helper Functions
# -------------------------------

def state_to_index(state):
    return state[0] * grid_size + state[1]


def step(state, action):

    row, col = state

    # Up
    if action == 0 and row > 0:
        row -= 1

    # Down
    elif action == 1 and row < grid_size - 1:
        row += 1

    # Left
    elif action == 2 and col > 0:
        col -= 1

    # Right
    elif action == 3 and col < grid_size - 1:
        col += 1

    next_state = (row, col)

    if next_state in obstacles:
        return next_state, -100, True

    if next_state == goal:
        return next_state, 100, True

    return next_state, -1, False


# -------------------------------
# Train Button
# -------------------------------

if st.button("🚀 Train Agent"):

    rewards_per_episode = []

    for ep in range(episodes):

        state = (0, 0)
        done = False
        total_reward = 0

        while not done:

            s = state_to_index(state)

            # Exploration / Exploitation

            if random.uniform(0, 1) < epsilon:
                action = random.randint(0, 3)
            else:
                action = np.argmax(Q[s])

            next_state, reward, done = step(state, action)

            ns = state_to_index(next_state)

            # Q-Learning Update

            Q[s, action] = Q[s, action] + alpha * (
                reward
                + gamma * np.max(Q[ns])
                - Q[s, action]
            )

            state = next_state
            total_reward += reward

        rewards_per_episode.append(total_reward)

    st.success("Training Completed Successfully!")

    # -------------------------------
    # Moving Average Graph
    # -------------------------------

    moving_avg = []

    window = 50

    for i in range(len(rewards_per_episode)):

        start = max(0, i - window)

        avg = np.mean(
            rewards_per_episode[start:i + 1]
        )

        moving_avg.append(avg)

    st.subheader("📈 Learning Progress")

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(moving_avg)

    ax.set_title("Average Reward During Training")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Average Reward")

    st.pyplot(fig)

    # -------------------------------
    # Find Optimal Path
    # -------------------------------

    state = (0, 0)

    path = [state]

    for _ in range(20):

        if state == goal:
            break

        s = state_to_index(state)

        action = np.argmax(Q[s])

        next_state, _, _ = step(state, action)

        if next_state == state:
            break

        path.append(next_state)

        state = next_state

    # -------------------------------
    # Show Path
    # -------------------------------

    st.subheader("🛣 Optimal Path")

    path_text = " → ".join(
        [str(p) for p in path]
    )

    st.code(path_text)

    st.subheader("📍 Step-by-Step Movement")

    for i, p in enumerate(path):
        st.write(f"Step {i}: {p}")

    # -------------------------------
    # Maze Representation
    # -------------------------------

    maze = np.zeros((grid_size, grid_size))

    for obs in obstacles:
        maze[obs] = -1

    for p in path:
        if p != goal:
            maze[p] = 1

    maze[goal] = 2

    st.subheader("🧩 Maze Representation")

    st.write("""
    Legend

    - 0 = Empty Cell
    - 1 = Learned Path
    - -1 = Obstacle
    - 2 = Goal
    """)

    st.dataframe(maze)

    # -------------------------------
    # Q Table
    # -------------------------------

    st.subheader("📋 Learned Q-Table")

    st.dataframe(Q)

    # -------------------------------
    # Training Summary
    # -------------------------------

    st.subheader("📊 Training Summary")

    successful = sum(
        1 for r in rewards_per_episode if r > 0
    )

    failed = episodes - successful

    st.write(f"Total Episodes : {episodes}")
    st.write(f"Successful Runs : {successful}")
    st.write(f"Failed Runs : {failed}")
    st.write(f"Success Rate : {(successful/episodes)*100:.2f}%")