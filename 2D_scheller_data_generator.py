import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import math
import joblib
import os
import itertools
from datetime import datetime
from tqdm import tqdm

# --- CONFIGURATION ---
SIZE = [30]
LAYERS = [1, 2, 3, 4, 5, 6]            # Number of features (layers)
THRESHOLD = [round(t, 3) for t in np.arange(0.1, 0.8, 0.05)]
EMPTY_RATIO = [0.2]
MAX_STEPS = 200

FEATURE_NAMES = ['Richness', 'Age', 'Education', 'Health', 'Modernity', 'Ideology']

# Updated color palette for 6 categories
MY_CMAPS = [
    ListedColormap(['white', '#ff4d4d', '#b30000']), # Red (Richness)
    ListedColormap(['white', '#4dff4d', '#009900']), # Green (Age)
    ListedColormap(['white', '#4d4dff', '#0000b3']), # Blue (Education)
    ListedColormap(['white', '#ffaa00', '#cc7a00']), # Orange (Health)
    ListedColormap(['white', '#00f2ff', '#00a3ad']), 
    ListedColormap(['white', '#e066ff', '#8a2be2'])  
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
    num_layers = world.shape[0]
    size_matrix = world.shape[1]
    if world[0, r, c] == 0:
        return [1.0] * num_layers
    
    layer_scores = []
    for l in range(num_layers):
        agent_type = world[l, r, c]
        
        # Define neighborhood bounds for the given layer
        row_s, row_e = max(0, r-1), min(size_matrix, r+2)
        col_s, col_e = max(0, c-1), min(size_matrix, c+2)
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
    size_matrix = world.shape[1]
    sat_map = np.ones((size_matrix, size_matrix)) 
    
    for r in range(size_matrix):
        for c in range(size_matrix):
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
    n_layers = world.shape[0]
    total_plots = n_layers + 1
    rows = math.ceil(total_plots / cols)
    
    total_agents = np.sum(world[0] != 0)
    sat_pct = (1 - unsatisfied_count / total_agents) * 100 if total_agents > 0 else 0

    fig.clf()
    
    # Create a grid with fixed spacing to prevent UI "jumping"
    axes = fig.subplots(rows, cols)
    
    if total_plots > 1:
        axes_flat = axes.flatten()
    else:
        axes_flat = [axes]

    # Render feature layers
    for i in range(n_layers):
        ax = axes_flat[i]
        current_cmap = MY_CMAPS[i % len(MY_CMAPS)]
        ax.imshow(world[i], cmap=current_cmap, vmin=0, vmax=2)
        
        title = feature_names[i] if feature_names and i < len(feature_names) else f"Feature {i}"
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    # Render satisfaction map
    sat_ax = axes_flat[n_layers]
    sat_ax.imshow(sat_map, cmap=SAT_CMAP, vmin=0, vmax=1)
    # Fixed-width formatting for UI stability
    sat_ax.set_title(f"Satisfaction: {sat_pct:>5.1f}%", fontsize=10)
    sat_ax.axis('off')

    # Hide unused grid slots
    for j in range(total_plots, len(axes_flat)):
        axes_flat[j].axis('off')

    fig.suptitle(f"3D Model – Step: {step:03d}", fontsize=14)
    
    # Manual layout control to avoid tight_layout "jumping"
    fig.subplots_adjust(
        left=0.05,
        right=0.95,
        bottom=0.05,
        top=0.85,
        wspace=0.3,
        hspace=0.4
    )
    
    plt.draw()
    plt.pause(0.01)

def main(config, plot_ui=False):
    SIZE, LAYERS, THRESHOLD, EMPTY_RATIO = config
    world = create_world_3d(LAYERS, SIZE, EMPTY_RATIO)
    
    fig = None
    if plot_ui:
        plt.ion()
        fig = plt.figure(figsize=(10, 8))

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

    # --- STEP 0: Initial analysis and first render ---
    unsatisfied, sat_map = get_unsatisfied_3d(world, THRESHOLD)
    
    if plot_ui:
        # Render the initial state before entering the movement loop
        refresh_ui_complex(world, sat_map, 0, len(unsatisfied), fig, FEATURE_NAMES, cols=2)

    for step in range(MAX_STEPS):
        # Re-evaluate satisfaction (after movements from the previous step)
        unsatisfied, sat_map = get_unsatisfied_3d(world, THRESHOLD)
        
        # Save step history
        history['steps'].append({
            'step': step,
            'unsatisfied_count': len(unsatisfied),
            'satisfaction_map': sat_map.copy(),
            'world_state': world.copy()
        })

        if len(unsatisfied) == 0:
            print(f"Stabilization reached at step {step}")
            if plot_ui:
                # Force final refresh with 100% satisfaction before exit
                refresh_ui_complex(world, sat_map, step, 0, fig, FEATURE_NAMES, cols=2)
            break
            
        # Agent movement
        np.random.shuffle(unsatisfied)
        for r, c in unsatisfied:
            if world[0, r, c] != 0:
                world = move_agent_3d(world, r, c)

        if plot_ui:
            refresh_ui_complex(world, sat_map, step, len(unsatisfied), fig, FEATURE_NAMES, cols=2)

    if plot_ui:
        plt.ioff()
        plt.show()  # Keeps the window open after the simulation ends

    return history

def save_simulation(history):
    if not os.path.exists('sims'):
        os.makedirs('sims')

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"sims/sim_{timestamp}.joblib"

    # Compress the file to save disk space (compression level 3)
    joblib.dump(history, filename, compress=3)
    print(f"Simulation saved to: {filename}")

if __name__ == "__main__":
    # Generate all parameter combinations
    configs = list(itertools.product(SIZE, LAYERS, THRESHOLD, EMPTY_RATIO))

    for config in tqdm(configs, desc="Simulations", unit="config"):
        # False = batch processing, True = live visualization
        sim_history = main(config, plot_ui=False)
        save_simulation(sim_history)
        print("End of simulation.")
