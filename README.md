# Multi-Layer Schelling Segregation Model

This repository contains a **course project developed as part of the PhD course  
*Modeling of Social Behavior***.

The project extends the classic **Schelling segregation model** to agents described by **multiple independent social features**, and investigates how increasing social complexity affects segregation, convergence, and satisfaction.

Author: **Kamil Kalinowski**  
PhD program — Modeling of Social Behavior

---

## Project Context

This project was created as a **final assignment for the doctoral-level course
*Modeling of Social Behavior***.

The goal was to:
- reproduce the core dynamics of **Schelling’s original model**,
- demonstrate how **local individual preferences** can lead to **global segregation patterns**,
- and explore how these dynamics change when agents are described by **multiple identity dimensions** instead of a single binary attribute.

The implementation and experiments were directly used in a **course presentation and analysis**.

---

## Core Idea

Each agent occupies a cell on a 2D grid and is characterized by:
- a **fixed spatial position**,
- one or more **independent categorical features** (layers), such as:
  - wealth (rich / poor),
  - age (young / old),
  - education (skilled / unskilled),
  - health (healthy / ailing),
  - modernity (modern / traditional),
  - ideology (progressive / conservative).

Agents evaluate their **local neighborhood (Moore neighborhood, up to 8 neighbors)** and compute satisfaction based on the **fraction of similar neighbors**.

In the multi-layer model, satisfaction is computed **separately for each feature**, and then **averaged across all layers**.

Agents that are not satisfied relocate to a random empty cell, carrying **all their features together**.

---

## Model Variants

### 1. Classic 2D Schelling Model
File: `2D_scheller.py`

- Single categorical feature
- Binary agent types + empty space
- Fixed neighborhood size
- Demonstrates classical segregation effects for different thresholds

Used as a baseline and reference point.

---

### 2. Multi-Layer (Feature-Stacked) Model
File: `2D_scheller_complex.py`

- Agents have multiple independent features (layers)
- Satisfaction is computed per layer and averaged
- Produces:
  - per-layer spatial visualizations,
  - a global satisfaction heatmap
- Full simulation histories are stored using `joblib`

This is the **main experimental extension**.

---

### 3. Batch Simulation & Data Generation
File: `2D_scheller_data_generator.py`

- Systematic parameter sweeps over:
  - number of layers,
  - satisfaction thresholds,
  - grid size and empty ratio
- Designed for:
  - batch execution,
  - reproducibility,
  - statistical analysis

Each simulation is saved as a compressed `.joblib` file.

---

## Data Analysis & Visualization

File: `analize_data.py`

Provides tools to:
- load all simulation metadata into a Pandas DataFrame,
- filter simulations by parameters,
- visualize:
  - satisfaction evolution for fixed layer counts,
  - satisfaction evolution across different layer counts for fixed thresholds.

Plots are optimized for **comparative analysis and presentations**.

---

## Key Findings (from the Course Presentation)

The results confirm several well-known properties of Schelling’s model and reveal new effects introduced by multi-dimensional agents:

- **Segregation does not require hostility or coordination**  
  Simple local satisfaction rules are sufficient to produce large-scale spatial segregation.

- **Weak individual bias can lead to strong global segregation**  
  Even low satisfaction thresholds (e.g. 2/8 or 3/8 similar neighbors) can generate pronounced clustering.

- **Increasing the number of identity dimensions reduces unintended segregation**  
  When agents evaluate similarity across multiple features, rigid group boundaries become less stable.

- **Higher social complexity destabilizes strict spatial clusters**  
  Multi-layer agents have more difficulty forming homogeneous regions, even though segregation still emerges.

- **This reduction in segregation comes at a cost**  
  Increasing the number of features generally lowers the **overall achievable satisfaction** of the system.

- **High satisfaction thresholds often prevent convergence**  
  For sufficiently strict thresholds, the system may fail to stabilize, especially for higher numbers of layers.

These results suggest that **social complexity can mitigate spatial segregation**, but not without introducing new forms of systemic tension.

---

## Installation

```bash
pip install .
