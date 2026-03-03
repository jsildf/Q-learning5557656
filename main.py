import os
import sys
from game_env import PlatformGameEnv
from q_learning import QLearningAgent
from game_ui import GameUI

def main():
    print("=" * 60)
    print("Q-Learning Platform Game - Ultimate Challenge")
    print("=" * 60)
    print()
    print("Game Rules:")
    print("- 5 layers x 10 columns grid world")
    print("- Collect 3 colored keys (Red, Green, Blue)")
    print("- Reach the matching colored door to win")
    print("- Collect coins for bonus points!")
    print("- Use teleporters for quick travel!")
    print("- Avoid enemies:")
    print("  * Enemy A (Red): Patrols between Layer 1-2")
    print("  * Enemy B (Orange): Chases when you're in vision range")
    print()
    print("Map Elements:")
    print("- Ladders: Green bars for climbing")
    print("- Walls: Brown blocks (cannot pass)")
    print("- Teleporters: Purple circles (instant travel)")
    print()
    print("Rewards:")
    print("- Collect key: +100 points")
    print("- Collect coin: +10 points")
    print("- Use teleporter: +50 points")
    print("- Reach door: +500 points")
    print("- Caught by enemy: -10")
    print("- Time limit: 300 steps")
    print()
    print("=" * 60)
    print()
    
    env = PlatformGameEnv(num_layers=5, num_cols=10)
    
    agent = QLearningAgent(
        env=env,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=0.9,
        epsilon_min=0.01,
        epsilon_decay=0.999
    )
    
    q_table_file = "q_table_ultimate.pkl"
    if os.path.exists(q_table_file):
        print(f"Loading existing Q-table from {q_table_file}...")
        agent.load_q_table(q_table_file)
        print(f"Loaded Q-table with {len(agent.episode_rewards)} training episodes.")
    else:
        print("No existing Q-table found. Starting fresh.")
    
    print()
    print("Starting game UI...")
    print()
    print("Controls:")
    print("- Demo mode: Press SPACE to watch the agent play")
    print("- Manual mode: Use arrow keys to control")
    print("- Train mode: Agent trains automatically")
    print("- Vision button: Toggle enemy vision range display")
    print("- Press R to reset, Q to quit")
    print()
    
    ui = GameUI(env, agent)
    ui.run()
    
    print()
    print("Saving Q-table...")
    agent.save_q_table(q_table_file)
    print("Q-table saved. Goodbye!")

if __name__ == "__main__":
    main()
