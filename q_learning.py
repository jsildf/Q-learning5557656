import numpy as np
import pickle
import os
from typing import Tuple, List, Dict
from game_env import PlatformGameEnv

class QLearningAgent:
    def __init__(self, env: PlatformGameEnv, 
                 learning_rate: float = 0.1,
                 discount_factor: float = 0.95,
                 epsilon: float = 0.9,
                 epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.999):
        
        self.env = env
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        
        self.num_actions = env.get_total_actions()
        
        print(f"Using sparse Q-table (dictionary-based)")
        self.q_table = {}
        
        self.episode_rewards = []
        self.episode_steps = []
        self.episode_outcomes = []
        self.episode_scores = []
        
    def _simplify_state(self, state: Tuple) -> int:
        if len(state) == 7:
            (agent_layer, agent_col, keys_state, enemy_a_layer, enemy_a_col, 
             enemy_b_layer, enemy_b_col) = state
        else:
            (agent_layer, agent_col, keys_state, enemy_a_layer, enemy_a_col, 
             enemy_b_layer, enemy_b_col, _) = state
        
        agent_idx = agent_layer * self.env.num_cols + agent_col
        
        if isinstance(keys_state, tuple):
            keys_idx = keys_state[0] * 4 + keys_state[1] * 2 + keys_state[2]
        else:
            keys_idx = keys_state
        
        enemy_a_idx = enemy_a_layer * self.env.num_cols + enemy_a_col
        
        enemy_b_idx = (enemy_b_layer % 2) * 10 + enemy_b_col
        
        return (agent_idx << 15) | (keys_idx << 12) | (enemy_a_idx << 6) | enemy_b_idx
    
    def get_state_index(self, state: Tuple) -> int:
        return self._simplify_state(state)
    
    def _get_q_values(self, state_idx: int) -> np.ndarray:
        if state_idx not in self.q_table:
            self.q_table[state_idx] = np.zeros(self.num_actions, dtype=np.float32)
        return self.q_table[state_idx]
    
    def choose_action(self, state: Tuple, training: bool = True) -> int:
        state_idx = self._simplify_state(state)
        q_values = self._get_q_values(state_idx)
        
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.num_actions)
        else:
            return np.argmax(q_values)
    
    def choose_action_greedy(self, state: Tuple) -> int:
        state_idx = self._simplify_state(state)
        q_values = self._get_q_values(state_idx)
        return np.argmax(q_values)
    
    def update(self, state: Tuple, action: int, reward: float, next_state: Tuple, done: bool):
        state_idx = self._simplify_state(state)
        next_state_idx = self._simplify_state(next_state)
        
        q_values = self._get_q_values(state_idx)
        next_q_values = self._get_q_values(next_state_idx)
        
        current_q = q_values[action]
        
        if done:
            target_q = reward
        else:
            target_q = reward + self.discount_factor * np.max(next_q_values)
        
        q_values[action] += self.learning_rate * (target_q - current_q)
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def train_episode(self, max_steps: int = 300) -> Tuple[float, int, str]:
        state = self.env.reset()
        total_reward = 0.0
        steps = 0
        outcome = 'running'
        
        while not self.env.done and steps < max_steps:
            action = self.choose_action(state, training=True)
            next_state, reward, done, info = self.env.step(action)
            
            self.update(state, action, reward, next_state, done)
            
            total_reward += reward
            steps += 1
            state = next_state
            
            if done:
                if reward > 0:
                    outcome = 'victory'
                else:
                    outcome = 'defeat'
        
        self.decay_epsilon()
        
        self.episode_rewards.append(total_reward)
        self.episode_steps.append(steps)
        self.episode_outcomes.append(outcome)
        self.episode_scores.append(self.env.score)
        
        return total_reward, steps, outcome
    
    def train(self, num_episodes: int = 20000, max_steps: int = 300,
              verbose: bool = True, print_interval: int = 500) -> Dict:
        victories = 0
        defeats = 0
        
        for episode in range(num_episodes):
            reward, steps, outcome = self.train_episode(max_steps)
            
            if outcome == 'victory':
                victories += 1
            elif outcome == 'defeat':
                defeats += 1
            
            if verbose and (episode + 1) % print_interval == 0:
                recent_rewards = self.episode_rewards[-print_interval:]
                recent_scores = self.episode_scores[-print_interval:]
                recent_victories = sum(1 for o in self.episode_outcomes[-print_interval:] if o == 'victory')
                avg_reward = np.mean(recent_rewards)
                avg_score = np.mean(recent_scores)
                win_rate = recent_victories / print_interval * 100
                print(f"Episode {episode + 1}/{num_episodes} | "
                      f"Avg Reward: {avg_reward:.2f} | "
                      f"Avg Score: {avg_score:.0f} | "
                      f"Win Rate: {win_rate:.1f}% | "
                      f"Epsilon: {self.epsilon:.4f}")
        
        return {
            'total_episodes': num_episodes,
            'victories': victories,
            'defeats': defeats,
            'final_epsilon': self.epsilon,
            'avg_reward': np.mean(self.episode_rewards[-100:]) if len(self.episode_rewards) >= 100 else np.mean(self.episode_rewards),
            'avg_score': np.mean(self.episode_scores[-100:]) if len(self.episode_scores) >= 100 else np.mean(self.episode_scores)
        }
    
    def save_q_table(self, filepath: str):
        data = {
            'q_table': self.q_table,
            'epsilon': self.epsilon,
            'episode_rewards': self.episode_rewards,
            'episode_steps': self.episode_steps,
            'episode_outcomes': self.episode_outcomes,
            'episode_scores': self.episode_scores
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Q-table saved to {filepath} ({len(self.q_table)} states)")
    
    def load_q_table(self, filepath: str) -> bool:
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            self.q_table = data['q_table']
            self.epsilon = data.get('epsilon', self.epsilon_min)
            self.episode_rewards = data.get('episode_rewards', [])
            self.episode_steps = data.get('episode_steps', [])
            self.episode_outcomes = data.get('episode_outcomes', [])
            self.episode_scores = data.get('episode_scores', [])
            print(f"Q-table loaded from {filepath} ({len(self.q_table)} states)")
            return True
        return False
    
    def get_policy(self) -> Dict:
        policy = {}
        for state_idx, q_values in self.q_table.items():
            policy[state_idx] = np.argmax(q_values)
        return policy
    
    def get_q_values(self, state: Tuple) -> np.ndarray:
        state_idx = self._simplify_state(state)
        return self._get_q_values(state_idx)
    
    def get_best_action_value(self, state: Tuple) -> Tuple[int, float]:
        state_idx = self._simplify_state(state)
        q_values = self._get_q_values(state_idx)
        best_action = np.argmax(q_values)
        best_value = q_values[best_action]
        return best_action, best_value
