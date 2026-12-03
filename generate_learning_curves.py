"""
generate_learning_curves.py
===========================
Generates learning curves for your report:
  - Phase 1: Bandit cumulative reward curve (averaged over 5 seeds)
  - Phase 2: MDP episode reward curves for Q-learning and SARSA
  - Comparison: 20-episode moving average overlay

Usage:
    python generate_learning_curves.py

Output files:
    - bandit_learning_curve.csv       (Pull, Seed1, Seed2, ..., Average)
    - qlearning_learning_curve.csv    (Episode, Reward, MovingAvg)
    - sarsa_learning_curve.csv        (Episode, Reward, MovingAvg)
    - comparison_learning_curve.csv   (Episode, QL_MA, SARSA_MA)
    - bandit_learning_curve.png       (chart)
    - mdp_learning_curve.png          (chart with both QL and SARSA)
    - comparison_learning_curve.png   (20-ep moving avg overlay)
"""

import numpy as np
import csv
import sys

# Try to import matplotlib; if not available, skip chart generation
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("WARNING: matplotlib not found. Install with: pip install matplotlib")
    print("         CSV files will still be generated.")


def compute_moving_average(rewards, window=20):
    """Compute moving average using convolution."""
    if len(rewards) < window:
        return rewards
    return np.convolve(rewards, np.ones(window) / window, mode="valid").tolist()


def generate_bandit_curve():
    """Generate Phase 1 bandit learning curve."""
    print("\n=== Generating Bandit Learning Curve ===")
    from eval_harness import run_bandit_eval
    from agent import Agent as BanditAgent
    
    # Run bandit evaluation with curve logging
    result = run_bandit_eval(BanditAgent, log_curves=True)
    
    all_curves = result["all_cumulative_curves"]
    n_pulls = len(all_curves[0])
    
    # Compute mean curve
    all_curves_array = np.array(all_curves)
    mean_curve = np.mean(all_curves_array, axis=0).tolist()
    
    # Write to CSV
    csv_path = "bandit_learning_curve.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        
        # Header
        header = ["Pull"] + [f"Seed{i+1}" for i in range(len(all_curves))] + ["Average"]
        writer.writerow(header)
        
        # Data rows
        for pull in range(n_pulls):
            row = [pull + 1]  # 1-indexed
            for seed_idx in range(len(all_curves)):
                row.append(all_curves[seed_idx][pull])
            row.append(mean_curve[pull])
            writer.writerow(row)
    
    print(f"  CSV saved: {csv_path}")
    
    # Generate chart if matplotlib available
    if MATPLOTLIB_AVAILABLE:
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, n_pulls + 1), mean_curve, 'b-', linewidth=2, label='Average (5 seeds)')
        
        # Optionally plot individual seeds in lighter color
        for i, curve in enumerate(all_curves):
            plt.plot(range(1, n_pulls + 1), curve, 'gray', alpha=0.3, linewidth=0.5)
        
        plt.xlabel('Pull', fontsize=12)
        plt.ylabel('Cumulative Reward', fontsize=12)
        plt.title('Phase 1: Bandit Learning Curve (Sliding-Window UCB, window=50, c=0.01)', fontsize=13)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig('bandit_learning_curve.png', dpi=150)
        print(f"  Chart saved: bandit_learning_curve.png")
        plt.close()


def generate_mdp_curve(agent_module_name, csv_filename, png_base_name=None):
    """Generate Phase 2 MDP learning curve for a single agent type."""
    print(f"\n=== Generating MDP Learning Curve ({agent_module_name}) ===")
    
    # Load the agent class from the module
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        agent_module_name,
        f"{agent_module_name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    Agent = module.Agent
    
    from eval_harness import run_mdp_eval
    
    # Run MDP evaluation with curve logging
    result = run_mdp_eval(Agent, log_curves=True)
    
    episode_rewards = result["episode_rewards"]
    n_episodes = len(episode_rewards)
    
    # Compute 20-episode moving average
    moving_avg = compute_moving_average(episode_rewards, window=20)
    
    # Write to CSV
    with open(csv_filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Episode", "Reward", "MovingAverage20"])
        
        for ep in range(n_episodes):
            if ep < n_episodes - 19:  # Moving average starts at episode 20
                writer.writerow([ep + 1, episode_rewards[ep], moving_avg[ep]])
            else:
                writer.writerow([ep + 1, episode_rewards[ep], ""])
    
    print(f"  CSV saved: {csv_filename}")
    
    # Generate individual chart if matplotlib available and png_base_name provided
    if MATPLOTLIB_AVAILABLE and png_base_name:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot individual episodes
        ax.plot(range(1, n_episodes + 1), episode_rewards, 'o-', 
                color='lightblue', markersize=3, linewidth=0.5, alpha=0.6, 
                label='Individual episodes')
        
        # Plot moving average
        ma_x = range(20, n_episodes + 1)  # Moving average starts at episode 20
        ax.plot(ma_x, moving_avg, 'r-', linewidth=2, label='20-episode moving average')
        
        ax.set_xlabel('Training Episode', fontsize=12)
        ax.set_ylabel('Total Episode Reward', fontsize=12)
        
        agent_name = agent_module_name.replace('agent_', '').upper()
        ax.set_title(f'Phase 2: MDP Learning Curve ({agent_name})', fontsize=13)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(png_base_name, dpi=150)
        print(f"  Chart saved: {png_base_name}")
        plt.close()
    
    return episode_rewards


def generate_comparison_curve():
    """Generate a comparison chart for Q-learning vs SARSA."""
    print("\n=== Generating Comparison Learning Curve (Q-learning vs SARSA) ===")
    
    # Generate both curves
    ql_rewards = generate_mdp_curve("agent_qlearning", "qlearning_learning_curve.csv", 
                                     "qlearning_learning_curve.png")
    sarsa_rewards = generate_mdp_curve("agent_sarsa", "sarsa_learning_curve.csv",
                                        "sarsa_learning_curve.png")
    
    # Compute moving averages
    ql_ma = compute_moving_average(ql_rewards, window=20)
    sarsa_ma = compute_moving_average(sarsa_rewards, window=20)
    
    # Write comparison CSV
    comparison_csv = "comparison_learning_curve.csv"
    with open(comparison_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Episode", "QL_MovingAvg20", "SARSA_MovingAvg20"])
        
        n_episodes = len(ql_rewards)
        for ep in range(n_episodes):
            if ep < n_episodes - 19:  # Moving average starts at episode 20
                writer.writerow([ep + 1, ql_ma[ep], sarsa_ma[ep]])
            else:
                writer.writerow([ep + 1, "", ""])
    
    print(f"  Comparison CSV saved: {comparison_csv}")
    
    # Generate comparison chart if matplotlib available
    if MATPLOTLIB_AVAILABLE:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ma_x = range(20, len(ql_rewards) + 1)  # Moving average starts at episode 20
        ax.plot(ma_x, ql_ma, 'b-', linewidth=2, label='Q-learning (20-ep MA)', marker='o', markersize=4)
        ax.plot(ma_x, sarsa_ma, 'r-', linewidth=2, label='SARSA (20-ep MA)', marker='s', markersize=4)
        
        ax.set_xlabel('Training Episode', fontsize=12)
        ax.set_ylabel('Total Episode Reward (20-episode moving average)', fontsize=12)
        ax.set_title('Phase 2: Q-learning vs SARSA Learning Comparison', fontsize=13)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
        fig.tight_layout()
        fig.savefig('comparison_learning_curve.png', dpi=150)
        print(f"  Comparison chart saved: comparison_learning_curve.png")
        plt.close()


def main():
    print("=" * 70)
    print("Learning Curve Generation for RL Trading Arena Report")
    print("=" * 70)
    
    try:
        generate_bandit_curve()
        generate_comparison_curve()
        
        print("\n" + "=" * 70)
        print("DONE! Generated files:")
        print("=" * 70)
        print("  CSV files:")
        print("    - bandit_learning_curve.csv")
        print("    - qlearning_learning_curve.csv")
        print("    - sarsa_learning_curve.csv")
        print("    - comparison_learning_curve.csv")
        if MATPLOTLIB_AVAILABLE:
            print("  PNG charts:")
            print("    - bandit_learning_curve.png")
            print("    - qlearning_learning_curve.png")
            print("    - sarsa_learning_curve.png")
            print("    - comparison_learning_curve.png")
        print("=" * 70)
        
    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
