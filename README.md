# Arsenic Monitoring System

A scientific framework for adaptive environmental sensing using deep learning. This repository contains the implementation of the **RACER** (Recurrent Attention Convolutional Estimation for Reconstruction) model and the **ACESP** (Adaptive Curvature Estimation Sensor Placement) strategy to efficiently map arsenic contamination with minimal sensor deployment.

## Key Concepts

### The RACER Model
**Recurrent Attention Convolutional Estimation for Reconstruction**

Imagine trying to guess the shape of an invisible hill by only touching a few points on it. RACER is the "brain" that does this. It uses a specialized neural network architecture that combines:
*   **Convolutional Encoders**: To understand local patterns (like a sudden spike in arsenic).
*   **LSTMs & Self-Attention**: To understand the global context (how a spill in one area likely affects a neighbor 100 meters away).

Instead of just interpolating between points, RACER learns the underlying physics of how contamination spreads, allowing it to reconstruct detailed maps from very sparse data.

### The ACESP Strategy
**Adaptive Curvature Estimation Sensor Placement**

If you have a limited number of expensive sensors, where should you put them?
*   **Traditional EPA (Grid)**: It places sensors in a blind, uniform grid, wasting resources on empty fields.
*   **ACESP**: It looks at the map RACER has built so far and calculates the "curvature"; essentially, where the contamination levels are most complex or changing most rapidly. It then places the next sensor where it's most confused.

By targeting the "steep" or "complex" parts of the contamination field, ACESP achieves high accuracy with a fraction of the sensors.

## Visualizations

### 1. Performance Metrics
This figure presents the results of a Monte Carlo simulation (N=20 trials per scenario) evaluating the reconstruction quality as we increase the sensor count from 10 to 1,000. 

**Metrics Explained:**
*   **MSE (Mean Squared Error)**: Measures the average squared difference between the estimated and true values. **Lower is better.**
*   **SSIM (Structural Similarity Index)**: Measures how similar the perceived structure (patterns, edges) of the reconstruction is to the ground truth. **Higher is better.**
*   **EMD (Earth Mover's Distance)**: Measures the "work" needed to transform the predicted distribution into the true one. **Lower is better.**

The results consistently show that ACESP achieves better metrics with fewer sensors compared to the random/EPA baseline.
![Metrics](/fig1_metrics.png)

### 2. Strategy Comparison (Scalability)
This figure visualizes the behavior of the two strategies on a single extensive Gaussian contaminant field, displayed as a contour map.

*   **ACESP (Top Row)**: You can see the sensors (red crosses) naturally clustering around the edges of the plume and areas with high gradients (rapidly changing values). This demonstrates the algorithm's ability to autonomously identify and target areas of high uncertainty.
*   **EPA (Bottom Row)**: The sensors are distributed in a predefined, blind equidistant grid. This approach covers the entire space uniformly but wastes significant resources measuring empty background areas, missing the fine details of the contaminant source.

![Scalability](/fig2_scalability.png)

## Directory Structure
```
src/
├── core/           # RACER Model & Data Generator
├── strategies/     # ACESP logic & EPA baselines
├── engine/         # Simulator & Training loops
├── analysis/       # Figure generation & Metrics
└── utils/          # Device handling & misc tools
```

## How to Use

### Installation
```bash
pip install -r requirements.txt
```

### 1. Train the RACER Model
Train the neural network on synthetic Gaussian fields to learn contamination patterns.
```bash
python main.py train
```

### 2. Run Simulations
Evaluate the full adaptive sensing loop.
```bash
python main.py simulate
```

### 3. Generate Figures
Reproduce the research figures embedded above.
```bash
# Generate Metrics Figure (Fig 1)
python main.py visualize --fig 1

# Generate Scalability Figure (Fig 2)
python main.py visualize --fig 2
```
