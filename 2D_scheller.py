import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image

# --- 1. CONFIGURATION ---
SIZE = 100
THRESHOLD = 3/8
EMPTY_RATIO = 0.2
MAX_STEPS = 50
MY_COLORS = ListedColormap(['white', 'red', 'blue'])

# --- 2. AGENT LOGIC ---
def get_neighborhood(grid, r, c):
    """Extracts the immediate neighborhood of an agent (3x3 grid)."""
    row_start, row_end = max(0, r-1), min(grid.shape[0], r+2)
    col_start, col_end = max(0, c-1), min(grid.shape[1], c+2)
    return grid[row_start:row_end, col_start:col_end]

def is_satisfied(grid, r, c, threshold):
    """Checks satisfaction: out-of-bounds neighbors and empty cells are treated as 0."""
    agent_type = grid[r, c]
    if agent_type == 0:
        return True

    # Extract neighborhood slice (may be smaller than 3x3 at borders)
    row_start, row_end = max(0, r-1), min(grid.shape[0], r+2)
    col_start, col_end = max(0, c-1), min(grid.shape[1], c+2)
    neighborhood = grid[row_start:row_end, col_start:col_end]

    # Count only actual same-type neighbors on the grid
    same_type = np.sum(neighborhood == agent_type) - 1

    # FIXED DENOMINATOR:
    # Each agent wants a given percentage of neighbors
    # out of 8 possible positions (even if some are outside the grid)
    total_neighbors = 8

    score = same_type / total_neighbors
    return score >= threshold

# --- 3. SYSTEM LOGIC (MOVEMENT AND ANALYSIS) ---
def get_current_statistics(grid, threshold):
    """Analyzes the entire system and returns a list of unsatisfied agents."""
    unsatisfied = []
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            if grid[r, c] != 0 and not is_satisfied(grid, r, c, threshold):
                unsatisfied.append((r, c))
    return unsatisfied

def perform_moves(grid, unsatisfied_list):
    """Moves unsatisfied agents to random empty locations."""
    np.random.shuffle(unsatisfied_list)
    for r, c in unsatisfied_list:
        empty_spots = np.argwhere(grid == 0)
        if len(empty_spots) > 0:
            dest = empty_spots[np.random.choice(len(empty_spots))]
            grid[dest[0], dest[1]] = grid[r, c]
            grid[r, c] = 0
    return grid

# --- 4. VISUALIZATION ---
def refresh_ui(grid, step, unsatisfied_count, total_agents, ax):
    """Renders the plot and updates on-screen statistics."""
    satisfaction_pct = (1 - unsatisfied_count / total_agents) * 100

    ax.clear()
    ax.imshow(grid, cmap=MY_COLORS, vmin=0, vmax=2)
    ax.set_title(
        f"Step: {step} | Overall satisfaction: {satisfaction_pct:.1f}%",
        fontweight='bold',
        fontsize=14
    )
    ax.axis('off')
    plt.draw()
    plt.pause(0.01)

def capture_frame(fig, frames_list):
    """Captures a plot frame compatible with FigureCanvasTkAgg."""
    # Draw the canvas
    fig.canvas.draw()

    # Retrieve RGBA buffer
    rgba_buffer = fig.canvas.buffer_rgba()

    # Convert to numpy array and strip alpha channel
    # to obtain a clean RGB format for Pillow
    image_array = np.asarray(rgba_buffer)[:, :, :3]

    # Append to frame list
    frames_list.append(Image.fromarray(image_array))

def save_gif(frames_list, filename="simulation.gif", fps=10):
    """Saves collected frames as a GIF file."""
    if not frames_list:
        print("No frames to save!")
        return

    frames_list[0].save(
        filename,
        save_all=True,
        append_images=frames_list[1:],
        duration=10000 // fps,  # Frame duration in ms
        loop=0
    )
    print(f"GIF saved as: {filename}")

# --- 5. MAIN LOOP (CONDUCTOR) ---
def main():
    # Initialization
    world = np.random.choice(
        [0, 1, 2],
        size=(SIZE, SIZE),
        p=[EMPTY_RATIO, (1-EMPTY_RATIO)/2, (1-EMPTY_RATIO)/2]
    )
    total_agents = np.sum(world != 0)

    plt.ion()
    fig, ax = plt.subplots(figsize=(7, 7))
    frames = []

    for step in range(MAX_STEPS):
        # STEP 1: Analyze current state
        unsatisfied = get_current_statistics(world, THRESHOLD)

        # STEP 2: Display analysis results
        refresh_ui(world, step, len(unsatisfied), total_agents, ax)
        capture_frame(fig, frames)

        # STEP 3: Check for stability
        if len(unsatisfied) == 0:
            print(f"System stabilized at step {step}")
            break

        # STEP 4: React to dissatisfaction
        world = perform_moves(world, unsatisfied)

    plt.ioff()
    plt.show()

    save_gif(frames, "simulation.gif", fps=15)

if __name__ == "__main__":
    main()
