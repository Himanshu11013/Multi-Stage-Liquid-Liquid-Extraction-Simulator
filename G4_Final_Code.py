## new updated 


#!/usr/bin/env python3
"""
Production-ready multi-stage liquid–liquid extraction GUI application
with cross/counter current performance metrics.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.optimize import fsolve
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import tensorflow as tf
import random
import joblib
import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns

# ----------------------------------------
# 0. Reproducibility & Config
# ----------------------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)
MODEL_PATH = 'trained_ann_stages.h5'
SCALER_PATH = 'scaler.pkl'

# ----------------------------------------
# 1. Equilibrium Curve
# ----------------------------------------
X_C_RAFFINATE = np.array([0.095, 0.134, 0.196, 0.240, 0.278])
Y_C_EXTRACT   = np.array([0.005, 0.017, 0.038, 0.057, 0.076])
equilib_interp = interp1d(X_C_RAFFINATE, Y_C_EXTRACT, kind='cubic', fill_value='extrapolate')

def eq_curve(x: float) -> float:
    """
    Returns the equilibrium concentration in the extract phase for a given raffinate concentration.
    
    Args:
        x (float): Raffinate concentration
        
    Returns:
        float: Equilibrium extract concentration, clamped between 0.0 and 1.0
    """
    y = equilib_interp(x).item()
    return max(0.0, min(1.0, y))

# ----------------------------------------
# 2. fsolve Helper
# ----------------------------------------
def solve_scalar(func, x0, tol=1e-8) -> float:
    """
    Solves a scalar equation using fsolve with proper error handling.
    
    Args:
        func: The function to solve (should take one argument)
        x0: Initial guess
        tol: Tolerance for convergence
        
    Returns:
        float: Solution to the equation
        
    Raises:
        RuntimeError: If fsolve fails to converge
    """
    sol, _, ier, msg = fsolve(func, x0, full_output=True, xtol=tol)
    if ier != 1:
        raise RuntimeError(f'fsolve failed: {msg}')
    return sol[0]

# ----------------------------------------
# 3. Extraction & Stage Detail Functions
# ----------------------------------------
def crosscurrent_extraction(n, x_feed, F, S) -> float:
    """
    Calculates the extraction efficiency for cross-current configuration.
    
    Args:
        n: Number of stages
        x_feed: Feed concentration in raffinate
        F: Feed flow rate
        S: Solvent flow rate
        
    Returns:
        float: Extraction efficiency as a percentage
    """
    x = x_feed
    for _ in range(n):
        func = lambda xn: F * x - (F * xn + (S / n) * eq_curve(xn))
        x = solve_scalar(func, x * 0.9)
    return 100 * (x_feed - x) / x_feed

def countercurrent_extraction(n, x_feed, F, S) -> float:
    """
    Calculates the extraction efficiency for counter-current configuration.
    
    Args:
        n: Number of stages
        x_feed: Feed concentration in raffinate
        F: Feed flow rate
        S: Solvent flow rate
        
    Returns:
        float: Extraction efficiency as a percentage
        
    Raises:
        RuntimeError: If fsolve fails to converge
    """
    V = S
    def eqs(z):
        x = z[:n]
        y = z[n:]
        res = np.zeros(2 * n)
        for i in range(n):
            res[i] = y[i] - eq_curve(x[i])
        for i in range(n):
            x_prev = x_feed if i == 0 else x[i-1]
            y_next = 0.0 if i == n-1 else y[i+1]
            res[n + i] = F * x_prev + V * y_next - (F * x[i] + V * y[i])
        return res
    guess = np.concatenate([
        np.linspace(x_feed, 0.05, n),
        [eq_curve(xi) for xi in np.linspace(x_feed, 0.05, n)]
    ])
    sol, _, ier, msg = fsolve(eqs, guess, full_output=True)
    if ier != 1:
        raise RuntimeError(f'fsolve failed: {msg}')
    return 100 * (x_feed - sol[n-1]) / x_feed

def crosscurrent_stage_details(n, x_feed, F, S):
    """
    Calculates detailed stage information for cross-current configuration.
    
    Args:
        n: Number of stages
        x_feed: Feed concentration in raffinate
        F: Feed flow rate
        S: Solvent flow rate
        
    Returns:
        tuple: (raffinate concentrations, extract concentrations, removal percentages, overall efficiency)
    """
    xs, ys, rems = [], [], []
    x = x_feed
    flow = S / n
    for _ in range(n):
        func = lambda xn: F * x - (F * xn + flow * eq_curve(xn))
        xn = solve_scalar(func, x * 0.9)
        yi = eq_curve(xn)
        xs.append(xn)
        ys.append(yi)
        rems.append(100 * (x - xn) / x)
        x = xn
    overall = 100 * (x_feed - x) / x_feed
    return xs, ys, rems, overall

def countercurrent_stage_details(n, x_feed, F, S):
    """
    Calculates detailed stage information for counter-current configuration.
    
    Args:
        n: Number of stages
        x_feed: Feed concentration in raffinate
        F: Feed flow rate
        S: Solvent flow rate
        
    Returns:
        tuple: (raffinate concentrations, extract concentrations, removal percentages, overall efficiency)
        
    Raises:
        RuntimeError: If fsolve fails to converge
    """
    V = S
    def eqs(z):
        x = z[:n]
        y = z[n:]
        res = np.zeros(2 * n)
        for i in range(n):
            res[i] = y[i] - eq_curve(x[i])
        for i in range(n):
            x_prev = x_feed if i == 0 else x[i-1]
            y_next = 0.0 if i == n-1 else y[i+1]
            res[n + i] = F * x_prev + V * y_next - (F * x[i] + V * y[i])
        return res
    x0 = np.linspace(x_feed, 0.05, n)
    y0 = [eq_curve(xi) for xi in x0]
    sol, _, ier, msg = fsolve(eqs, np.concatenate([x0, y0]), full_output=True)
    if ier != 1:
        raise RuntimeError(f'fsolve failed: {msg}')
    xs = sol[:n].tolist()
    ys = sol[n:].tolist()
    prev = x_feed
    rems = []
    for xi in xs:
        rems.append(100 * (prev - xi) / prev)
        prev = xi
    overall = 100 * (x_feed - xs[-1]) / x_feed
    return xs, ys, rems, overall

# ----------------------------------------
# 4. Optimal Stage Finder
# ----------------------------------------
def find_optimal_stages(x_feed, F, S, mode, target, max_n=100) -> int:
    """
    Finds the minimum number of stages required to achieve a target removal percentage.
    
    Args:
        x_feed: Feed concentration in raffinate
        F: Feed flow rate
        S: Solvent flow rate
        mode: 0 for cross-current, 1 for counter-current
        target: Target removal percentage
        max_n: Maximum number of stages to consider
        
    Returns:
        int: Minimum number of stages required
    """
    solver = crosscurrent_extraction if mode == 0 else countercurrent_extraction
    for n in range(1, max_n + 1):
        if solver(n, x_feed, F, S) >= target:
            return n
    return max_n

# ----------------------------------------
# 5. Surface Plot Function
# ----------------------------------------
def plot_surface(frame, F, S, mode):
    """
    Generates a 3D surface plot showing removal efficiency across different stages and feed concentrations.
    
    Args:
        frame: Tkinter frame to host the plot
        F: Feed flow rate
        S: Solvent flow rate
        mode: 0 for cross-current, 1 for counter-current
        
    Returns:
        matplotlib Figure object
    """
    Ns = np.arange(1, 11)
    Xs = np.linspace(0.095, 0.278, 50)
    N_grid, X_grid = np.meshgrid(Ns, Xs)
    Z = np.zeros_like(N_grid, float)
    solver = crosscurrent_extraction if mode == 0 else countercurrent_extraction
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            Z[i, j] = solver(int(N_grid[i, j]), X_grid[i, j], F, S)
    fig = plt.Figure(figsize=(5, 4))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(N_grid, X_grid, Z, cmap='viridis')
    ax.set_xlabel('Stages')
    ax.set_ylabel('Feed x_C')
    ax.set_zlabel('Removal (%)')
    return fig

# ----------------------------------------
# 6. GUI Definition
# ----------------------------------------
def launch_gui(model, scaler, history, Xte, yte):
    """
    Launches the GUI application for extraction simulation.
    
    Args:
        model: Trained neural network model
        scaler: Min-Max scaler for feature normalization
        history: Training history object
        Xte: Test features
        yte: Test targets
    """
    root = tk.Tk()
    root.title('Extraction Simulator')
    nb = ttk.Notebook(root)

    # Tab1: Predict Removal
    t1 = ttk.Frame(nb)
    nb.add(t1, text='Predict Removal')
    labs1 = ['Stages', 'Feed Flow Rate (F)', 'Solvent Flow Rate (S)', 'Feed x_C', 'Mode (0=cross,1=counter)']
    inp1 = {}
    for i, lab in enumerate(labs1):
        ttk.Label(t1, text=f"{lab}:").grid(row=i, column=0, sticky='e', pady=2)
        v = tk.StringVar()
        ttk.Entry(t1, textvariable=v).grid(row=i, column=1)
        inp1[lab] = v
    out1 = ttk.Label(t1, text='', justify='left')
    out1.grid(row=6, column=0, columnspan=2, pady=4)
    frm1 = ttk.Frame(t1)
    frm1.grid(row=7, column=0, columnspan=2)
    can1 = None

    def run1():
        nonlocal can1
        try:
            n = int(inp1['Stages'].get())
            F = float(inp1['Feed Flow Rate (F)'].get())
            S = float(inp1['Solvent Flow Rate (S)'].get())
            x = float(inp1['Feed x_C'].get())
            m = int(inp1['Mode (0=cross,1=counter)'].get())
        except ValueError:
            return messagebox.showerror('Error', 'Invalid inputs')
        ann = model.predict(scaler.transform([[n, F, S, x, m]]))[0, 0]
        solver = crosscurrent_extraction if m == 0 else countercurrent_extraction
        sol = solver(n, x, F, S)
        stage_func = crosscurrent_stage_details if m == 0 else countercurrent_stage_details
        xs, ys, rems, _ = stage_func(n, x, F, S)
        out1.config(text=(f"ANN: {ann:.2f}%  Sol: {sol:.2f}%\n"
                          f"Raff x: {[f'{xi:.3f}' for xi in xs]}\n"
                          f"Ext y: {[f'{yi:.3f}' for yi in ys]}"))
        if can1:
            can1.get_tk_widget().destroy()
        f = plt.Figure(figsize=(6, 4))
        ax = f.add_subplot(111)
        ax.bar(range(1, n + 1), rems)
        ax.set_xlabel('Stage')
        ax.set_ylabel('Removal(%)')
        can1 = FigureCanvasTkAgg(f, master=frm1)
        can1.draw()
        can1.get_tk_widget().pack()

    ttk.Button(t1, text='Run', command=run1).grid(row=5, column=0, columnspan=2, pady=4)

    # Tab2: Find Min Stages
    t2 = ttk.Frame(nb)
    nb.add(t2, text='Find Min Stages')
    labs2 = ['Feed Flow Rate (F)', 'Solvent Flow Rate (S)', 'Feed x_C', 'Mode (0=cross,1=counter)', 'Target removal']
    inp2 = {}
    for i, lab in enumerate(labs2):
        ttk.Label(t2, text=f"{lab}:").grid(row=i, column=0, sticky='e', pady=2)
        v = tk.StringVar()
        ttk.Entry(t2, textvariable=v).grid(row=i, column=1)
        inp2[lab] = v
    out2 = ttk.Label(t2, text='', justify='left')
    out2.grid(row=6, column=0, columnspan=2, pady=4)

    def run2():
        try:
            Fv = float(inp2['Feed Flow Rate (F)'].get())
            Sv = float(inp2['Solvent Flow Rate (S)'].get())
            xv = float(inp2['Feed x_C'].get())
            mv = int(inp2['Mode (0=cross,1=counter)'].get())
            tgt = float(inp2['Target removal'].get())
        except ValueError:
            return messagebox.showerror('Error', 'Invalid inputs')
        nopt = find_optimal_stages(xv, Fv, Sv, mv, tgt)
        ann = model.predict(scaler.transform([[nopt, Fv, Sv, xv, mv]]))[0, 0]
        solver = crosscurrent_extraction if mv == 0 else countercurrent_extraction
        sol = solver(nopt, xv, Fv, Sv)
        stage_func = crosscurrent_stage_details if mv == 0 else countercurrent_stage_details
        xs, ys, _, _ = stage_func(nopt, xv, Fv, Sv)
        out2.config(text=(f"Stages: {nopt}\nANN: {ann:.2f}%  Sol: {sol:.2f}%\n"
                          f"Raff x: {[f'{xi:.3f}' for xi in xs]}\n"
                          f"Ext y: {[f'{yi:.3f}' for yi in ys]}"))

    ttk.Button(t2, text='Run', command=run2).grid(row=5, column=0, columnspan=2, pady=4)

    # Tab3: Training History
    t3 = ttk.Frame(nb)
    nb.add(t3, text='Training History')
    f3 = plt.Figure(figsize=(8, 4))
    a3 = f3.add_subplot(111)
    a3.plot(history.history['loss'], label='Train')
    a3.plot(history.history['val_loss'], label='Val')
    a3.set_title('Training')
    a3.set_xlabel('Epoch')
    a3.set_ylabel('MSE')
    a3.legend()
    FigureCanvasTkAgg(f3, master=t3).get_tk_widget().pack()

    # Tab4: Model Performance with Metrics
    t4 = ttk.Frame(nb)
    nb.add(t4, text='Model Performance')
    y_pred = model.predict(Xte)
    f4a = plt.Figure(figsize=(6, 4))
    a4a = f4a.add_subplot(111)
    a4a.scatter(yte, y_pred.flatten(), alpha=0.6)
    a4a.plot([yte.min(), yte.max()], [yte.min(), yte.max()], 'r--')
    a4a.set_title('Actual vs Predicted')
    a4a.set_xlabel('Actual')
    a4a.set_ylabel('Predicted')
    FigureCanvasTkAgg(f4a, master=t4).get_tk_widget().pack()

    f4b = plt.Figure(figsize=(6, 4))
    a4b = f4b.add_subplot(111)
    sns.histplot(yte - y_pred.flatten(), bins=20, kde=True, ax=a4b)
    a4b.set_title('Residuals')
    a4b.axvline(0, linestyle='--')
    FigureCanvasTkAgg(f4b, master=t4).get_tk_widget().pack()

    mse_val = mean_squared_error(yte, y_pred.flatten())
    r2_val = r2_score(yte, y_pred.flatten())
    metrics_frame = ttk.LabelFrame(t4, text='Performance Metrics')
    metrics_frame.pack(pady=6)
    ttk.Label(metrics_frame, text=f'MSE: {mse_val:.3f}').grid(row=0, column=0, padx=10, pady=4)
    ttk.Label(metrics_frame, text=f'R²: {r2_val:.3f}').grid(row=0, column=1, padx=10, pady=4)

    # Tab5: Removal Surface
    t5 = ttk.Frame(nb)
    nb.add(t5, text='Removal Surface')
    ttk.Label(t5, text='F:').grid(row=0, column=0, sticky='e')
    v5 = ttk.Entry(t5, textvariable=tk.StringVar())
    v5.grid(row=0, column=1)
    ttk.Label(t5, text='S:').grid(row=1, column=0, sticky='e')
    v6 = ttk.Entry(t5, textvariable=tk.StringVar())
    v6.grid(row=1, column=1)
    ttk.Label(t5, text='Mode:').grid(row=2, column=0, sticky='e')
    v7 = ttk.Entry(t5, textvariable=tk.StringVar())
    v7.grid(row=2, column=1)
    frm5 = ttk.Frame(t5)
    frm5.grid(row=4, column=0, columnspan=2)
    c5 = None

    def run5():
        nonlocal c5
        try:
            Fv = float(v5.get())
            Sv = float(v6.get())
            mv = int(v7.get())
        except:
            return messagebox.showerror('Error', 'Invalid inputs')
        fig = plot_surface(t5, Fv, Sv, mv)
        if c5:
            c5.get_tk_widget().destroy()
        c5 = FigureCanvasTkAgg(fig, master=frm5)
        c5.draw()
        c5.get_tk_widget().grid(row=0, column=0)

    ttk.Button(t5, text='Plot', command=run5).grid(row=3, column=0, columnspan=2, pady=4)

    nb.pack(expand=True, fill='both')
    root.mainloop()

# ----------------------------------------
# 7. Main: Generate, Train & Launch
# ----------------------------------------
if __name__ == '__main__':
    # Remove existing model and scaler files if they exist
    if os.path.exists(MODEL_PATH):
        os.remove(MODEL_PATH)
    if os.path.exists(SCALER_PATH):
        os.remove(SCALER_PATH)

    # Generate synthetic data
    rows = []
    for n in np.random.randint(1, 11, 2500):
        F = np.random.uniform(0.5, 3.0)
        S = np.random.uniform(0.5, 3.0)
        x = np.random.uniform(0.095, 0.278)
        try:
            # Generate both cross-current and counter-current data points
            rows.append([n, F, S, x, 0, crosscurrent_extraction(n, x, F, S)])
            rows.append([n, F, S, x, 1, countercurrent_extraction(n, x, F, S)])
        except:
            continue

    # Create DataFrame and filter valid removal percentages
    df = pd.DataFrame(rows, columns=['n_stages', 'F', 'S', 'xC_feed', 'mode', 'removal'])
    df = df[(df.removal >= 0) & (df.removal <= 100)]

    # Save synthetic data to CSV
    df.to_csv('synthetic_data.csv', index=False)

    # Load data from CSV for training
    df = pd.read_csv('synthetic_data.csv')

    # Prepare features and targets
    X = df[['n_stages', 'F', 'S', 'xC_feed', 'mode']].values
    y = df['removal'].values

    # Feature scaling
    scaler = MinMaxScaler().fit(X)
    Xs = scaler.transform(X)

    # Train-test split
    Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.2, random_state=SEED)

    # Build and train the neural network model
    # --- Optimized Neural Network Architecture ---
    model = Sequential([
    # Input layer with 5 features
        Dense(32, activation='relu', input_shape=(5,)),  # Increased initial layer nodes
    
    # Hidden layers with dropout regularization
        Dense(64, activation='relu'),  # Added more layers
        Dense(32, activation='relu'),
        Dense(16, activation='relu'),
    
    # Output layer
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    history = model.fit(Xtr, ytr, validation_split=0.2, epochs=50, batch_size=32, verbose=1)

    # Save the model and scaler
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    # Calculate and print performance metrics
    y_pred = model.predict(Xte).flatten()
    modes = Xte[:, 4]

    # Overall metrics
    mse_val = mean_squared_error(yte, y_pred)
    r2_val = r2_score(yte, y_pred)
    print(f"Overall Metrics:")
    print(f"- MSE: {mse_val:.3f}")
    print(f"- R²: {r2_val:.3f}\n")

    # Cross-current metrics
    cross_mask = (modes == 0)
    mse_cross = mean_squared_error(yte[cross_mask], y_pred[cross_mask])
    r2_cross = r2_score(yte[cross_mask], y_pred[cross_mask])
    print(f"Cross-current Metrics:")
    print(f"- MSE: {mse_cross:.3f}")
    print(f"- R²: {r2_cross:.3f}\n")

    # Counter-current metrics
    counter_mask = (modes == 1)
    mse_counter = mean_squared_error(yte[counter_mask], y_pred[counter_mask])
    r2_counter = r2_score(yte[counter_mask], y_pred[counter_mask])
    print(f"Counter-current Metrics:")
    print(f"- MSE: {mse_counter:.3f}")
    print(f"- R²: {r2_counter:.3f}")

    # Launch the GUI application
    launch_gui(model, scaler, history, Xte, yte)