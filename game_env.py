import numpy as np
from typing import Tuple, Dict, List, Optional

class PlatformGameEnv:
    ACTIONS = {0: 'LEFT', 1: 'RIGHT', 2: 'UP', 3: 'DOWN'}
    ACTION_NAMES = ['LEFT', 'RIGHT', 'UP', 'DOWN']
    
    KEY_COLORS = ['red', 'green', 'blue']
    KEY_POSITIONS = [(0, 2), (2, 7), (4, 2)]
    DOOR_POSITIONS = [(0, 9), (2, 9), (4, 9)]
    
    def __init__(self, num_layers: int = 5, num_cols: int = 10):
        self.num_layers = num_layers
        self.num_cols = num_cols
        
        self.ladders = []
        self.walls = self._create_walls()
        self.teleporters = self._create_teleporters()
        
        self.key_positions = self.KEY_POSITIONS
        self.door_positions = self.DOOR_POSITIONS
        
        self.collected_keys = set()
        
        self.enemy_a_path = self._create_enemy_a_path()
        self.enemy_a_path_idx = 0
        self.enemy_a_pos = self.enemy_a_path[0]
        
        self.enemy_b_pos = (2, 2)
        self.enemy_b_vision_range = 2
        
        self.coin_positions = self._create_coins()
        self.collected_coins = set()
        
        self.agent_pos = (4, 0)
        
        self.done = False
        self.total_reward = 0.0
        self.steps = 0
        self.max_steps = 400
        self.score = 0
        
    def _create_walls(self) -> List[Tuple[int, int]]:
        walls = []
        
        walls.extend([(0, 3), (0, 4)])
        walls.extend([(1, 1), (1, 5)])
        walls.extend([(2, 3), (2, 4)])
        walls.extend([(4, 4), (4, 5)])
        
        return walls
    
    def _create_teleporters(self) -> Dict[Tuple[int, int], Tuple[int, int]]:
        return {
            (0, 1): (4, 1),
            (4, 1): (0, 1),
            (1, 9): (3, 1),
            (3, 1): (1, 9),
        }
    
    def _create_coins(self) -> List[Tuple[int, int]]:
        coins = []
        coins.extend([(0, 2)])
        coins.extend([(1, 4)])
        coins.extend([(2, 7)])
        coins.extend([(3, 4)])
        coins.extend([(4, 6)])
        return coins
    
    def _create_enemy_a_path(self) -> List[Tuple[int, int]]:
        path = []
        for layer in range(self.num_layers):
            for col in range(self.num_cols):
                if (layer, col) not in self.walls:
                    path.append((layer, col))
        return path
    
    def is_ladder(self, layer: int, col: int) -> bool:
        return False
    
    def is_wall(self, layer: int, col: int) -> bool:
        return (layer, col) in self.walls
    
    def is_teleporter(self, layer: int, col: int) -> bool:
        return (layer, col) in self.teleporters
    
    def get_teleport_destination(self, layer: int, col: int) -> Tuple[int, int]:
        return self.teleporters.get((layer, col), (layer, col))
    
    def _calculate_enemy_b_vision(self) -> List[Tuple[int, int]]:
        agent_layer, agent_col = self.agent_pos
        enemy_layer, enemy_col = self.enemy_b_pos
        
        positions = []
        for dl in range(-self.enemy_b_vision_range, self.enemy_b_vision_range + 1):
            for dc in range(-self.enemy_b_vision_range, self.enemy_b_vision_range + 1):
                if abs(dl) + abs(dc) <= self.enemy_b_vision_range:
                    new_layer = enemy_layer + dl
                    new_col = enemy_col + dc
                    if 0 <= new_layer < self.num_layers and 0 <= new_col < self.num_cols:
                        positions.append((new_layer, new_col))
        
        return positions
    
    def _is_agent_in_vision(self) -> bool:
        return self.agent_pos in self._calculate_enemy_b_vision()
    
    def get_state(self) -> Tuple:
        collected_keys_list = [1 if pos in self.collected_keys else 0 
                              for pos in self.key_positions]
        
        return (self.agent_pos[0], self.agent_pos[1],
                tuple(collected_keys_list),
                self.enemy_a_pos[0], self.enemy_a_pos[1],
                self.enemy_b_pos[0], self.enemy_b_pos[1])
    
    def get_state_index(self) -> int:
        return 0
    
    def get_total_states(self) -> int:
        return 1000000
    
    def get_total_actions(self) -> int:
        return 4
    
    def reset(self) -> Tuple:
        self.agent_pos = (4, 0)
        self.collected_keys = set()
        self.collected_coins = set()
        self.enemy_a_path_idx = 0
        self.enemy_a_pos = self.enemy_a_path[0]
        self.enemy_b_pos = (2, 2)
        self.done = False
        self.total_reward = 0.0
        self.steps = 0
        self.score = 0
        return self.get_state()
    
    def _move_enemy_a(self):
        self.enemy_a_path_idx = (self.enemy_a_path_idx + 1) % len(self.enemy_a_path)
        self.enemy_a_pos = self.enemy_a_path[self.enemy_a_path_idx]
    
    def _move_enemy_b(self):
        agent_layer, agent_col = self.agent_pos
        enemy_layer, enemy_col = self.enemy_b_pos
        
        if not self._is_agent_in_vision():
            valid_moves = self._get_valid_moves(enemy_layer, enemy_col)
            if valid_moves:
                self.enemy_b_pos = valid_moves[np.random.randint(len(valid_moves))]
            return
        
        valid_moves = self._get_valid_moves(enemy_layer, enemy_col)
        if valid_moves:
            best_move = min(valid_moves, 
                          key=lambda p: abs(p[0] - agent_layer) + abs(p[1] - agent_col))
            self.enemy_b_pos = best_move
    
    def _get_valid_moves(self, layer: int, col: int) -> List[Tuple[int, int]]:
        moves = []
        for dl, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            new_layer, new_col = layer + dl, col + dc
            if (0 <= new_layer < self.num_layers and 
                0 <= new_col < self.num_cols and 
                not self.is_wall(new_layer, new_col)):
                moves.append((new_layer, new_col))
        return moves
    
    def _check_collision(self) -> bool:
        return self.agent_pos == self.enemy_a_pos or self.agent_pos == self.enemy_b_pos
    
    def step(self, action: int) -> Tuple[Tuple, float, bool, Dict]:
        if self.done:
            return self.get_state(), 0.0, True, {'message': 'Game already finished'}
        
        if self.steps >= self.max_steps:
            self.done = True
            return self.get_state(), -5.0, True, {'message': 'Time up!'}
        
        reward = -0.1
        valid_move = True
        old_pos = self.agent_pos
        layer, col = self.agent_pos
        
        new_pos = None
        if action == 0:
            if col > 0 and not self.is_wall(layer, col - 1):
                new_pos = (layer, col - 1)
            else:
                valid_move = False
                reward -= 0.1
        elif action == 1:
            if col < self.num_cols - 1 and not self.is_wall(layer, col + 1):
                new_pos = (layer, col + 1)
            else:
                valid_move = False
                reward -= 0.1
        elif action == 2:
            if layer > 0 and not self.is_wall(layer - 1, col):
                new_pos = (layer - 1, col)
            else:
                valid_move = False
                reward -= 0.1
        elif action == 3:
            if layer < self.num_layers - 1 and not self.is_wall(layer + 1, col):
                new_pos = (layer + 1, col)
            else:
                valid_move = False
                reward -= 0.1
        
        if new_pos:
            if self.is_teleporter(new_pos[0], new_pos[1]):
                new_pos = self.get_teleport_destination(new_pos[0], new_pos[1])
                reward += 0.5
                self.score += 50
            
            self.agent_pos = new_pos
        
        for i, key_pos in enumerate(self.key_positions):
            if key_pos not in self.collected_keys and self.agent_pos == key_pos:
                self.collected_keys.add(key_pos)
                reward += 5.0
                self.score += 100
        
        for i, coin_pos in enumerate(self.coin_positions):
            if coin_pos not in self.collected_coins and self.agent_pos == coin_pos:
                self.collected_coins.add(coin_pos)
                reward += 1.0
                self.score += 10
        
        if self._check_collision():
            self.done = True
            reward = -10.0
            return self.get_state(), reward, True, {'message': 'Caught by enemy!'}
        
        if self.agent_pos in self.door_positions:
            door_idx = self.door_positions.index(self.agent_pos)
            key_pos = self.key_positions[door_idx]
            if key_pos in self.collected_keys:
                self.done = True
                reward += 20.0
                self.score += 500
                bonus = len(self.collected_coins) * 5
                reward += bonus
                self.score += bonus
                return self.get_state(), reward, True, {'message': f'Victory! Score: {self.score}'}
        
        self._move_enemy_a()
        self._move_enemy_b()
        self.steps += 1
        
        if self._check_collision():
            self.done = True
            reward = -10.0
            return self.get_state(), reward, True, {'message': 'Caught by enemy!'}
        
        self.total_reward += reward
        
        return self.get_state(), reward, False, {
            'message': f'Score: {self.score}',
            'valid_move': valid_move,
            'old_pos': old_pos,
            'new_pos': self.agent_pos
        }
    
    def get_valid_actions(self) -> List[int]:
        valid = []
        layer, col = self.agent_pos
        
        if col > 0 and not self.is_wall(layer, col - 1):
            valid.append(0)
        if col < self.num_cols - 1 and not self.is_wall(layer, col + 1):
            valid.append(1)
        if layer > 0 and not self.is_wall(layer - 1, col):
            valid.append(2)
        if layer < self.num_layers - 1 and not self.is_wall(layer + 1, col):
            valid.append(3)
        
        return valid if valid else [0, 1, 2, 3]
    
    def render_info(self) -> Dict:
        return {
            'agent_pos': self.agent_pos,
            'collected_keys': self.collected_keys,
            'enemy_a_pos': self.enemy_a_pos,
            'enemy_b_pos': self.enemy_b_pos,
            'key_positions': self.key_positions,
            'door_positions': self.door_positions,
            'coin_positions': self.coin_positions,
            'collected_coins': self.collected_coins,
            'ladders': self.ladders,
            'walls': self.walls,
            'teleporters': self.teleporters,
            'done': self.done,
            'total_reward': self.total_reward,
            'steps': self.steps,
            'score': self.score,
            'enemy_vision': self._calculate_enemy_b_vision() if not self._is_agent_in_vision() else []
        }
