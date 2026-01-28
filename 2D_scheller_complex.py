import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import math
import joblib
import os
from datetime import datetime

# --- CONFIGURATION ---
SIZE = 30
LAYERS = 6              # Number of features (layers)
THRESHOLD = 3/8        # Average satisfaction threshold across all features
EMPTY_RATIO = 0.2
MAX_STEPS = 40

FEATURE_NAMES = ['Richness', 'Age', 'Education', 'Health', 'Modernity', 'Ideology']

# Color maps for feature layers (0: white, 1: Color_A, 2: Color_B)
MY_CMAPS = [
    ListedColormap(['white', '#ff4d4d', '#b30000']), # Red (Richness)
    ListedColormap(['white', '#4dff4d', '#009900']), # Green (Age)
    ListedColormap(['white', '#4d4dff', '#0000b3']), # Blue (Education)
    ListedColormap(['white', '#ffaa00', '#cc7a00']), # Orange (Health)
    ListedColormap(['white', '#00f2ff', '#00a3ad']), # 
    ListedColormap(['white', '#e066ff', '#8a2be2'])  #
]
SAT_CMAP = 'RdYlGn'

# --- 1. 3D WORLD CREATION ---
def create_world_3d(layers, size, empty_ratio):
    # Generate a mask for empty cells (must be empty across all layers)
    empty_mask = np.random.rand(size, size) < empty_ratio
    
    world = np.zeros((layers, size, size), dtype=int)
    for l in range(layers):
        # Each layer has a random distribution of agent types 1 and 2
        layer_data = np.random.choice([1, 2], size=(size, size))
        layer_data[empty_mask] = 0
        world[l] = layer_data
    return world

# --- 2. MULTI-LAYER SATISFACTION LOGIC ---
def get_agent_scores(world, r, c):
    """Returns a list of satisfaction scores for each layer separately."""
    if world[0, r, c] == 0:
        return [1.0] * LAYERS
    
    layer_scores = []
    for l in range(LAYERS):
        agent_type = world[l, r, c]
        
        # Define neighborhood bounds for the given layer
        row_s, row_e = max(0, r-1), min(SIZE, r+2)
        col_s, col_e = max(0, c-1), min(SIZE, c+2)
        nb = world[l, row_s:row_e, col_s:col_e]
        
        # Count same-type agents (excluding self)
        same_type = np.sum(nb == agent_type) - 1
        total_neighbors = 8  # Fixed denominator (edges treated as empty)
        layer_scores.append(same_type / total_neighbors)
        
    return layer_scores

def is_satisfied_3d(world, r, c, threshold):
    if world[0, r, c] == 0:
        return True
    # Average satisfaction across all layers
    avg_score = np.mean(get_agent_scores(world, r, c))
    return avg_score >= threshold

# --- 3. ANALYSIS AND MOVEMENT ---
def get_unsatisfied_3d(world, threshold):
    unsatisfied = []
    # Matrix used for satisfaction heatmap visualization
    sat_map = np.ones((SIZE, SIZE)) 
    
    for r in range(SIZE):
        for c in range(SIZE):
            if world[0, r, c] != 0:
                score = np.mean(get_agent_scores(world, r, c))
                sat_map[r, c] = score
                if score < threshold:
                    unsatisfied.append((r, c))
            else:
                sat_map[r, c] = np.nan  # Empty cells are not colored on the heatmap
    return unsatisfied, sat_map

def move_agent_3d(world, r, c):
    empty_indices = np.argwhere(world[0] == 0)
    if len(empty_indices) > 0:
        dest = empty_indices[np.random.choice(len(empty_indices))]
        # Move the entire feature stack (all layers together)
        world[:, dest[0], dest[1]] = world[:, r, c]
        world[:, r, c] = 0
    return world

# --- 4. VISUALIZATION ---
def refresh_ui_complex(world, sat_map, step, unsatisfied_count, fig, feature_names=None, cols=3):
    """
    Compact rendering of the 3D model optimized for presentations (GIFs).
    """
    n_layers = world.shape[0]
    total_plots = n_layers + 1
    rows = math.ceil(total_plots / cols)
    
    total_agents = np.sum(world[0] != 0)
    sat_pct = (1 - unsatisfied_count / total_agents) * 100 if total_agents > 0 else 0

    # Clear the figure to avoid axis overlap
    fig.clf()
    
    # Create subplot grid
    axes = fig.subplots(rows, cols)
    axes_flat = axes.flatten() if total_plots > 1 else [axes]

    # 1. Render feature layers (e.g., Age, Wealth, etc.)
    for i in range(n_layers):
        ax = axes_flat[i]
        current_cmap = MY_CMAPS[i % len(MY_CMAPS)]
        ax.imshow(world[i], cmap=current_cmap, vmin=0, vmax=2)
        
        title = feature_names[i] if feature_names and i < len(feature_names) else f"Feature {i}"
        ax.set_title(title, fontweight='bold', fontsize=11, pad=5)
        ax.axis('off')

    # 2. Render Satisfaction Map (key element)
    sat_ax = axes_flat[n_layers]
    sat_ax.imshow(sat_map, cmap=SAT_CMAP, vmin=0, vmax=1)
    
    # Compact title combining step and satisfaction (presentation-friendly)
    sat_title = f"STEP: {step:03d} | SAT: {sat_pct:5.1f}%"
    sat_ax.set_title(sat_title, fontweight='bold', fontsize=12, color='#1A237E', pad=5)
    sat_ax.axis('off')

    # 3. Hide unused grid slots
    for j in range(total_plots, len(axes_flat)):
        axes_flat[j].axis('off')

    # 4. Manual margin tuning (tight & compact)
    fig.subplots_adjust(
        left=0.02, 
        right=0.98, 
        bottom=0.02, 
        top=0.92, 
        wspace=0.15, 
        hspace=0.25
    )
    
    plt.draw()
    plt.pause(0.01)

import numpy as np
from PIL import Image

def capture_frame(fig, frames_list):
    """Captures a plot frame compatible with FigureCanvasTkAgg."""
    fig.canvas.draw()
    rgba_buffer = fig.canvas.buffer_rgba()
    
    # Convert to numpy array and remove alpha channel
    image_array = np.asarray(rgba_buffer)[:, :, :3]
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
        duration=10000 // fps,
        loop=0
    )
    print(f"GIF saved as: {filename}")

def main(plot_ui=True):
    # Initialize the 3D world
    world = create_world_3d(LAYERS, SIZE, EMPTY_RATIO)
    
    fig = None
    if plot_ui:
        plt.ion()
        fig = plt.figure(figsize=(8, 4))

    history = {
        'params': {
            'size': SIZE,
            'layers': LAYERS,
            'threshold': THRESHOLD,
            'empty_ratio': EMPTY_RATIO,
            'max_steps': MAX_STEPS
        },
        'extras': {
            'feature_names': FEATURE_NAMES,
            'colormaps': MY_CMAPS,
            'satisfaction_cmap': SAT_CMAP
        },
        'steps': []
    }

    frames = []
    for step in range(MAX_STEPS):
        # Analysis
        unsatisfied, sat_map = get_unsatisfied_3d(world, THRESHOLD)
        
        if plot_ui:
            refresh_ui_complex(world, sat_map, step, len(unsatisfied), fig, FEATURE_NAMES, cols=4)

        capture_frame(fig, frames)

        if len(unsatisfied) == 0:
            print(f"Stabilization reached at step {step}")
            break
            
        # Movement logic
        np.random.shuffle(unsatisfied)
        for r, c in unsatisfied:
            if world[0, r, c] != 0:
                world = move_agent_3d(world, r, c)
        
        # Save step state
        history['steps'].append({
            'step': step,
            'unsatisfied_count': len(unsatisfied),
            'satisfaction_map': sat_map.copy(),
            'world_state': world.copy()
        })

    if plot_ui:
        plt.ioff()
        plt.show()

    if frames:
        save_gif(frames, "simulation.gif", fps=30)

    return history

def save_simulation(history):
    if not os.path.exists('sims'):
        os.makedirs('sims')

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"sims/sim_{timestamp}.joblib"

    # Compress to reduce disk usage (compression level 3)
    joblib.dump(history, filename, compress=3)
    print(f"Simulation saved to: {filename}")

if __name__ == "__main__":
    # False = batch processing, True = live visualization
    sim_history = main(plot_ui=True)
    save_simulation(sim_history)
    print("End of simulation.")
