import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

def load_all_simulations(folder='sims'):
    """Loads metadata of all simulations into a DataFrame."""
    all_data = []
    
    if not os.path.exists(folder):
        print("Folder does not exist!")
        return pd.DataFrame()

    files = [f for f in os.listdir(folder) if f.endswith('.joblib')]
    
    for file in files:
        path = os.path.join(folder, file)
        # Load only parameters (without the heavy 'steps' data upfront)
        sim = joblib.load(path)
        
        # Create a dict with parameters and the file path
        entry = {
            'filename': file,
            'full_path': path,
            **sim['params'],  # Unpacks size, layers, threshold, empty_ratio
            'final_step': len(sim['steps']),
            'was_stabilized': sim['steps'][-1]['unsatisfied_count'] == 0 if sim['steps'] else False
        }
        all_data.append(entry)
        
    return pd.DataFrame(all_data)

def get_filtered_sims(df, filters):
    """Filters the DataFrame based on a dict (e.g., {'layers': 3})."""
    query = " & ".join([f"{k} == {v}" for k, v in filters.items()])
    return df.query(query)

def plot_layers_comparison(db, filters):
    """
    Plots satisfaction evolution for a fixed threshold across different layer counts.
    
    Args:
        db (pd.DataFrame): Database containing simulation metadata.
        filters (dict): Dictionary of filters (e.g., {'threshold': 0.4, 'size': 30}).
    """
    # 1. Apply initial filters (usually fixing the threshold here)
    selected_sims = get_filtered_sims(db, filters)
    if selected_sims.empty:
        print(f"No simulations found for filters: {filters}")
        return

    unique_layers = sorted(db['layers'].unique())
    plt.figure(figsize=(10, 6))

    for l_val in unique_layers:
        match = selected_sims[selected_sims['layers'] == l_val]
        if not match.empty:
            row = match.iloc[0]
            sim_data = joblib.load(row['full_path'])
            total_agents = (row['size']**2) * (1 - row['empty_ratio'])
            
            if len(sim_data['steps']) > 0:
                steps = [s['step'] for s in sim_data['steps']]
                satisfied_counts = [total_agents - s['unsatisfied_count'] for s in sim_data['steps']]
                normalized_satisfied = [val / total_agents for val in satisfied_counts]
                plt.plot(steps, normalized_satisfied, label=f"Layers: {l_val}", linewidth=3)
            else:
                plt.plot([0], [1.0], 'o', label=f"Layers: {l_val} (Instant)", markersize=8)
        else:
            plt.plot([], [], label=f"Layers: {l_val} (No Data)", linestyle='--', alpha=0.3)

    # PRESENTATION-FRIENDLY STYLING
    plt.ylim(0, 1.05)
    current_threshold = filters.get('threshold', 'N/A')
    plt.title(
        f"Satisfaction Evolution (Fixed Threshold: {current_threshold})",
        fontweight='bold',
        fontsize=16,
        pad=15
    )
    
    plt.xlabel("Step", fontweight='bold', fontsize=14)
    plt.ylabel("Satisfaction Rate", fontweight='bold', fontsize=14)
    
    # Axis tick label sizes
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    
    # Legend
    plt.legend(
        title="Complexity",
        title_fontsize=12,
        fontsize=11,
        bbox_to_anchor=(1.05, 1),
        loc='upper left',
        frameon=True
    )
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_satisfaction_evolution(db, filters):
    """
    Plots satisfaction evolution for simulations matching the given filters.
    
    Args:
        db (pd.DataFrame): Database containing simulation metadata.
        filters (dict): Dictionary of filters (e.g., {'layers': 2, 'size': 30}).
    """
    # 1. Apply filters
    selected_sims = get_filtered_sims(db, filters)
    
    if selected_sims.empty:
        print(f"No simulations found for filters: {filters}")
        return

    # 2. Identify all unique thresholds in the dataset for a consistent legend
    unique_thresholds = sorted(db['threshold'].unique())
    plt.figure(figsize=(10, 6))

    for t_val in unique_thresholds:
        match = selected_sims[selected_sims['threshold'] == t_val]
        if not match.empty:
            row = match.iloc[0]
            sim_data = joblib.load(row['full_path'])
            total_agents = (row['size']**2) * (1 - row['empty_ratio'])
            
            if len(sim_data['steps']) > 0:
                steps = [s['step'] for s in sim_data['steps']]
                satisfied_counts = [total_agents - s['unsatisfied_count'] for s in sim_data['steps']]
                normalized_satisfied = [val / total_agents for val in satisfied_counts]
                plt.plot(steps, normalized_satisfied, label=f"T={t_val:.4f}", linewidth=3)  # Thicker line
            else:
                plt.plot([0], [1.0], 'o', label=f"T={t_val:.4f} (Instant)", markersize=8)
        else:
            plt.plot([], [], label=f"T={t_val:.4f} (No Data)", linestyle='--', alpha=0.3)

    # PRESENTATION-FRIENDLY STYLING
    plt.ylim(0, 1.05)
    plt.title(
        f"Satisfaction Evolution (Layers: {filters.get('layers', 'N/A')})",
        fontweight='bold',
        fontsize=16,
        pad=15
    )
    plt.xlabel("Step", fontweight='bold', fontsize=14)
    plt.ylabel("Satisfaction Rate", fontweight='bold', fontsize=14)
    
    # Axis tick label sizes
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    
    # Legend
    plt.legend(
        title="Thresholds",
        title_fontsize=12,
        fontsize=11,
        bbox_to_anchor=(1.05, 1),
        loc='upper left',
        frameon=True
    )
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# --- USAGE EXAMPLE ---

# 1. Load the database of all simulations
db = load_all_simulations()

# 2. Select a specific subset (e.g., all simulations with 3 layers)
my_filters = {'layers': 3}
selected_sims = get_filtered_sims(db, my_filters)
plot_satisfaction_evolution(db, my_filters)

my_filter = {'threshold': 0.5}
plot_layers_comparison(db, my_filter)
