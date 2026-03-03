import pygame
import numpy as np
import sys
from typing import Tuple, Optional, List
from game_env import PlatformGameEnv
from q_learning import QLearningAgent

COLORS = {
    'background': (30, 30, 40),
    'platform': (60, 65, 80),
    'ladder': (152, 195, 121),
    'wall': (120, 100, 80),
    'agent': (97, 175, 239),
    'agent_with_key': (255, 215, 0),
    'enemy_a': (224, 108, 117),
    'enemy_b': (255, 165, 0),
    'key_red': (255, 80, 80),
    'key_green': (80, 255, 80),
    'key_blue': (80, 150, 255),
    'door_red': (200, 60, 60),
    'door_green': (60, 200, 60),
    'door_blue': (60, 100, 200),
    'coin': (255, 215, 0),
    'teleporter': (180, 100, 255),
    'vision_range': (255, 165, 0, 50),
    'text': (255, 255, 255),
    'text_highlight': (152, 195, 121),
    'button': (97, 175, 239),
    'button_hover': (130, 200, 255),
    'panel': (40, 44, 52),
    'reward_positive': (152, 195, 121),
    'reward_negative': (224, 108, 117),
    'grid_line': (50, 55, 65)
}

KEY_COLORS = [COLORS['key_red'], COLORS['key_green'], COLORS['key_blue']]
DOOR_COLORS = [COLORS['door_red'], COLORS['door_green'], COLORS['door_blue']]

class GameUI:
    def __init__(self, env: PlatformGameEnv, agent: QLearningAgent,
                 window_width: int = 1000, window_height: int = 800):
        pygame.init()
        pygame.display.set_caption("Q-Learning Platform Game - Ultimate Challenge")
        
        self.window_width = window_width
        self.window_height = window_height
        self.screen = pygame.display.set_mode((window_width, window_height))
        self.clock = pygame.time.Clock()
        
        self.env = env
        self.agent = agent
        
        self.game_area_width = 600
        self.game_area_height = 500
        self.game_area_x = 20
        self.game_area_y = 20
        
        self.cell_width = self.game_area_width // env.num_cols
        self.cell_height = self.game_area_height // env.num_layers
        
        self.font_large = pygame.font.Font(None, 36)
        self.font_medium = pygame.font.Font(None, 28)
        self.font_small = pygame.font.Font(None, 22)
        
        self.mode = 'demo'
        self.paused = False
        self.auto_step = False
        self.step_delay = 300
        self.last_step_time = 0
        
        self.current_reward = 0.0
        self.message = "Welcome! Collect 3 keys, then reach matching door!"
        
        self.training_running = False
        self.training_episodes = 0
        self.target_episodes = 20000
        self.training_speed = 200
        
        self.buttons = self._create_buttons()
        self.show_q_values = False
        self.show_enemy_vision = True
        
    def _create_buttons(self) -> dict:
        button_y = self.game_area_y + self.game_area_height + 20
        button_height = 35
        button_width = 110
        
        buttons = {
            'demo': {'rect': pygame.Rect(20, button_y, button_width, button_height), 
                    'text': 'Demo', 'mode': 'demo'},
            'manual': {'rect': pygame.Rect(140, button_y, button_width, button_height), 
                      'text': 'Manual', 'mode': 'manual'},
            'train': {'rect': pygame.Rect(260, button_y, button_width, button_height), 
                     'text': 'Train', 'mode': 'train'},
            'reset': {'rect': pygame.Rect(380, button_y, button_width, button_height), 
                     'text': 'Reset', 'mode': None},
            'pause': {'rect': pygame.Rect(500, button_y, button_width, button_height), 
                     'text': 'Pause', 'mode': None},
            'vision': {'rect': pygame.Rect(620, button_y, button_width, button_height), 
                      'text': 'Vision', 'mode': None},
        }
        return buttons
    
    def _draw_button(self, button: dict, mouse_pos: Tuple[int, int]):
        rect = button['rect']
        is_hover = rect.collidepoint(mouse_pos)
        
        if button.get('mode') == self.mode:
            color = COLORS['reward_positive']
        elif is_hover:
            color = COLORS['button_hover']
        else:
            color = COLORS['button']
        
        pygame.draw.rect(self.screen, color, rect, border_radius=5)
        pygame.draw.rect(self.screen, COLORS['text'], rect, 2, border_radius=5)
        
        text = self.font_small.render(button['text'], True, COLORS['text'])
        text_rect = text.get_rect(center=rect.center)
        self.screen.blit(text, text_rect)
    
    def _draw_game_area(self):
        pygame.draw.rect(self.screen, COLORS['panel'], 
                        (self.game_area_x, self.game_area_y, 
                         self.game_area_width, self.game_area_height),
                        border_radius=5)
        
        for layer in range(self.env.num_layers):
            y = self.game_area_y + layer * self.cell_height
            pygame.draw.line(self.screen, COLORS['grid_line'],
                           (self.game_area_x, y + self.cell_height),
                           (self.game_area_x + self.game_area_width, y + self.cell_height), 1)
        
        for col in range(self.env.num_cols + 1):
            x = self.game_area_x + col * self.cell_width
            pygame.draw.line(self.screen, COLORS['grid_line'],
                           (x, self.game_area_y),
                           (x, self.game_area_y + self.game_area_height), 1)
        
        for ladder_layer, ladder_col in self.env.ladders:
            x = self.game_area_x + ladder_col * self.cell_width + self.cell_width // 2
            y = self.game_area_y + ladder_layer * self.cell_height
            
            pygame.draw.rect(self.screen, COLORS['ladder'],
                           (x - 8, y + 5, 16, self.cell_height - 10),
                           border_radius=3)
            
            for i in range(3):
                rung_y = y + 10 + i * (self.cell_height - 20) // 3
                pygame.draw.line(self.screen, COLORS['background'],
                               (x - 6, rung_y), (x + 6, rung_y), 2)
        
        for wall_layer, wall_col in self.env.walls:
            x = self.game_area_x + wall_col * self.cell_width + 3
            y = self.game_area_y + wall_layer * self.cell_height + 3
            pygame.draw.rect(self.screen, COLORS['wall'],
                           (x, y, self.cell_width - 6, self.cell_height - 6),
                           border_radius=2)
        
        for teleporter, dest in self.env.teleporters.items():
            t_layer, t_col = teleporter
            x = self.game_area_x + t_col * self.cell_width + self.cell_width // 2
            y = self.game_area_y + t_layer * self.cell_height + self.cell_height // 2
            
            pygame.draw.circle(self.screen, COLORS['teleporter'], (x, y), 12, 2)
            pygame.draw.circle(self.screen, COLORS['teleporter'], (x, y), 8, 1)
    
    def _draw_keys(self):
        for i, key_pos in enumerate(self.env.key_positions):
            if key_pos not in self.env.collected_keys:
                x = self.game_area_x + key_pos[1] * self.cell_width + self.cell_width // 2
                y = self.game_area_y + key_pos[0] * self.cell_height + self.cell_height // 2
                
                color = KEY_COLORS[i]
                pygame.draw.circle(self.screen, color, (x, y), 12)
                pygame.draw.rect(self.screen, color, (x - 2, y + 3, 4, 12))
                pygame.draw.rect(self.screen, color, (x - 6, y + 8, 12, 3))
    
    def _draw_doors(self):
        for i, door_pos in enumerate(self.env.door_positions):
            x = self.game_area_x + door_pos[1] * self.cell_width + 3
            y = self.game_area_y + door_pos[0] * self.cell_height + 3
            
            key_collected = self.env.key_positions[i] in self.env.collected_keys
            
            if key_collected:
                color = DOOR_COLORS[i]
                pygame.draw.rect(self.screen, color, (x, y, self.cell_width - 6, self.cell_height - 6),
                               border_radius=3)
                pygame.draw.rect(self.screen, (255, 255, 255), (x + 5, y + 5, self.cell_width - 15, self.cell_height - 15),
                               border_radius=2)
            else:
                color = DOOR_COLORS[i]
                pygame.draw.rect(self.screen, color, (x, y, self.cell_width - 6, self.cell_height - 6),
                               border_radius=3, width=3)
    
    def _draw_coins(self):
        for i, coin_pos in enumerate(self.env.coin_positions):
            if coin_pos not in self.env.collected_coins:
                x = self.game_area_x + coin_pos[1] * self.cell_width + self.cell_width // 2
                y = self.game_area_y + coin_pos[0] * self.cell_height + self.cell_height // 2
                
                pygame.draw.circle(self.screen, COLORS['coin'], (x, y), 8)
                pygame.draw.circle(self.screen, (255, 255, 200), (x - 2, y - 2), 3)
    
    def _draw_enemy_vision(self):
        if not self.show_enemy_vision:
            return
        
        vision = self.env._calculate_enemy_b_vision()
        enemy_layer, enemy_col = self.env.enemy_b_pos
        
        enemy_center_x = self.game_area_x + enemy_col * self.cell_width + self.cell_width // 2
        enemy_center_y = self.game_area_y + enemy_layer * self.cell_height + self.cell_height // 2
        
        for pos in vision:
            layer, col = pos
            rect = pygame.Rect(
                self.game_area_x + col * self.cell_width + 2,
                self.game_area_y + layer * self.cell_height + 2,
                self.cell_width - 4,
                self.cell_height - 4
            )
            
            s = pygame.Surface((self.cell_width - 4, self.cell_height - 4), pygame.SRCALPHA)
            s.fill(COLORS['vision_range'])
            self.screen.blit(s, (rect.x, rect.y))
    
    def _draw_enemy_a(self):
        enemy_layer, enemy_col = self.env.enemy_a_pos
        x = self.game_area_x + enemy_col * self.cell_width + self.cell_width // 2
        y = self.game_area_y + enemy_layer * self.cell_height + self.cell_height // 2
        
        pygame.draw.circle(self.screen, COLORS['enemy_a'], (x, y), 16)
        pygame.draw.circle(self.screen, (255, 255, 255), (x - 5, y - 4), 3)
        pygame.draw.circle(self.screen, (255, 255, 255), (x + 5, y - 4), 3)
        
        label = self.font_small.render("A", True, COLORS['background'])
        self.screen.blit(label, (x - 5, y - 10))
    
    def _draw_enemy_b(self):
        enemy_layer, enemy_col = self.env.enemy_b_pos
        x = self.game_area_x + enemy_col * self.cell_width + self.cell_width // 2
        y = self.game_area_y + enemy_layer * self.cell_height + self.cell_height // 2
        
        pygame.draw.circle(self.screen, COLORS['enemy_b'], (x, y), 16)
        pygame.draw.circle(self.screen, (255, 255, 255), (x - 5, y - 4), 3)
        pygame.draw.circle(self.screen, (255, 255, 255), (x + 5, y - 4), 3)
        pygame.draw.line(self.screen, (255, 255, 255), (x - 7, y + 4), (x + 7, y + 4), 2)
        
        label = self.font_small.render("B", True, COLORS['background'])
        self.screen.blit(label, (x - 5, y - 10))
    
    def _draw_agent(self):
        agent_layer, agent_col = self.env.agent_pos
        x = self.game_area_x + agent_col * self.cell_width + self.cell_width // 2
        y = self.game_area_y + agent_layer * self.cell_height + self.cell_height // 2
        
        has_any_key = len(self.env.collected_keys) > 0
        color = COLORS['agent_with_key'] if has_any_key else COLORS['agent']
        
        pygame.draw.circle(self.screen, color, (x, y - 5), 12)
        pygame.draw.rect(self.screen, color, (x - 8, y + 5, 16, 18), border_radius=3)
        pygame.draw.rect(self.screen, color, (x - 11, y + 7, 7, 14), border_radius=2)
        pygame.draw.rect(self.screen, color, (x + 4, y + 7, 7, 14), border_radius=2)
        
        pygame.draw.circle(self.screen, (255, 255, 255), (x - 4, y - 6), 2)
        pygame.draw.circle(self.screen, (255, 255, 255), (x + 4, y - 6), 2)
        
        if self.show_q_values:
            self._draw_q_values()
    
    def _draw_q_values(self):
        state = self.env.get_state()
        q_values = self.agent.get_q_values(state)
        
        agent_layer, agent_col = self.env.agent_pos
        base_x = self.game_area_x + agent_col * self.cell_width
        base_y = self.game_area_y + agent_layer * self.cell_height
        
        actions = [(2, (0, -1)), (3, (0, 1)), (0, (-1, 0)), (1, (1, 0))]
        
        for action, (ox, oy) in actions:
            val = q_values[action]
            color = COLORS['reward_positive'] if val >= 0 else COLORS['reward_negative']
            text = self.font_small.render(f"{val:.1f}", True, color)
            x = base_x + self.cell_width // 2 + ox * 25 - text.get_width() // 2
            y = base_y + self.cell_height // 2 + oy * 15 - text.get_height() // 2
            self.screen.blit(text, (x, y))
    
    def _draw_info_panel(self):
        panel_x = self.game_area_x + self.game_area_width + 20
        panel_y = self.game_area_y
        panel_width = self.window_width - panel_x - 20
        panel_height = self.game_area_height
        
        pygame.draw.rect(self.screen, COLORS['panel'], 
                        (panel_x, panel_y, panel_width, panel_height),
                        border_radius=5)
        
        y_offset = panel_y + 15
        line_height = 24
        
        title = self.font_large.render("Game Info", True, COLORS['text_highlight'])
        self.screen.blit(title, (panel_x + 10, y_offset))
        y_offset += line_height + 8
        
        key_status = " ".join([("🔴" if self.env.key_positions[0] in self.env.collected_keys else "⚪") +
                               ("🟢" if self.env.key_positions[1] in self.env.collected_keys else "⚪") +
                               ("🔵" if self.env.key_positions[2] in self.env.collected_keys else "⚪")])
        
        info_lines = [
            f"Mode: {self.mode.upper()}",
            f"Episode: {len(self.agent.episode_rewards) + 1}",
            f"Time: {self.env.steps}/{self.env.max_steps}",
            f"",
            f"Keys: {key_status}",
            f"Score: {self.env.score}",
            f"",
            f"Agent: L{self.env.agent_pos[0]} C{self.env.agent_pos[1]}",
            f"Enemy A: L{self.env.enemy_a_pos[0]} C{self.env.enemy_a_pos[1]}",
            f"Enemy B: L{self.env.enemy_b_pos[0]} C{self.env.enemy_b_pos[1]}",
            f"",
            f"Last Rwd: {self.current_reward:.2f}",
            f"Total: {self.env.total_reward:.2f}",
            f"Epsilon: {self.agent.epsilon:.4f}",
        ]
        
        for line in info_lines:
            if line:
                if "Enemy A" in line:
                    text = self.font_small.render(line, True, COLORS['enemy_a'])
                elif "Enemy B" in line:
                    text = self.font_small.render(line, True, COLORS['enemy_b'])
                else:
                    text = self.font_small.render(line, True, COLORS['text'])
                self.screen.blit(text, (panel_x + 10, y_offset))
            y_offset += line_height
        
        if self.training_running:
            y_offset += 8
            progress = self.training_episodes / self.target_episodes
            bar_width = panel_width - 20
            bar_height = 18
            
            pygame.draw.rect(self.screen, COLORS['background'],
                           (panel_x + 10, y_offset, bar_width, bar_height),
                           border_radius=3)
            pygame.draw.rect(self.screen, COLORS['reward_positive'],
                           (panel_x + 10, y_offset, int(bar_width * progress), bar_height),
                           border_radius=3)
            
            progress_text = self.font_small.render(
                f"Training: {self.training_episodes}/{self.target_episodes}", 
                True, COLORS['text'])
            self.screen.blit(progress_text, (panel_x + 10, y_offset + bar_height + 3))
    
    def _draw_message(self):
        msg_y = self.game_area_y + self.game_area_height + 70
        
        if self.message:
            if 'Victory' in self.message:
                color = COLORS['reward_positive']
            elif 'Caught' in self.message or 'Time' in self.message:
                color = COLORS['reward_negative']
            else:
                color = COLORS['text']
            text = self.font_medium.render(self.message, True, color)
            self.screen.blit(text, (20, msg_y))
        
        controls_y = msg_y + 30
        controls = "Controls: [SPACE] Auto  [R] Reset  [Q] Quit  [V] Vision"
        if self.mode == 'manual':
            controls = "Controls: [Arrows] Move  [R] Reset  [Q] Quit"
        text = self.font_small.render(controls, True, COLORS['text'])
        self.screen.blit(text, (20, controls_y))
        
        legend_y = controls_y + 25
        legend = "🔴🟢🔵=Keys  🚪=Door  ⭐=Coin  🌀=Teleport  🧱=Wall"
        text = self.font_small.render(legend, True, COLORS['text'])
        self.screen.blit(text, (20, legend_y))
    
    def _draw_reward_graph(self):
        if len(self.agent.episode_rewards) < 2:
            return
        
        graph_x = 20
        graph_y = self.window_height - 170
        graph_width = self.window_width - 40
        graph_height = 150
        
        pygame.draw.rect(self.screen, COLORS['panel'],
                        (graph_x, graph_y, graph_width, graph_height),
                        border_radius=5)
        
        title = self.font_small.render("Episode Rewards (Last 100)", True, COLORS['text'])
        self.screen.blit(title, (graph_x + 10, graph_y + 5))
        
        rewards = self.agent.episode_rewards[-100:]
        if len(rewards) > 1:
            max_r = max(rewards) if max(rewards) > 0 else 1
            min_r = min(rewards) if min(rewards) < 0 else 0
            range_r = max_r - min_r if max_r != min_r else 1
            
            points = []
            for i, reward in enumerate(rewards):
                x = graph_x + 10 + (i / (len(rewards) - 1)) * (graph_width - 20)
                y = graph_y + graph_height - 20 - ((reward - min_r) / range_r) * (graph_height - 40)
                points.append((x, y))
            
            if len(points) > 1:
                pygame.draw.lines(self.screen, COLORS['agent'], False, points, 2)
            
            if len(rewards) >= 10:
                avg_points = []
                for i in range(len(rewards) - 9):
                    avg = sum(rewards[i:i+10]) / 10
                    x = graph_x + 10 + ((i + 5) / (len(rewards) - 1)) * (graph_width - 20)
                    y = graph_y + graph_height - 20 - ((avg - min_r) / range_r) * (graph_height - 40)
                    avg_points.append((x, y))
                
                if len(avg_points) > 1:
                    pygame.draw.lines(self.screen, COLORS['reward_positive'], False, avg_points, 2)
        
        recent_avg = np.mean(rewards[-10:]) if len(rewards) >= 10 else np.mean(rewards)
        avg_text = self.font_small.render(f"Avg: {recent_avg:.2f}", True, COLORS['text_highlight'])
        self.screen.blit(avg_text, (graph_x + graph_width - 120, graph_y + 5))
    
    def handle_events(self) -> bool:
        mouse_pos = pygame.mouse.get_pos()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            
            if event.type == pygame.MOUSEBUTTONDOWN:
                for name, button in self.buttons.items():
                    if button['rect'].collidepoint(mouse_pos):
                        if name == 'reset':
                            self._reset_game()
                        elif name == 'pause':
                            self.paused = not self.paused
                            self.buttons['pause']['text'] = 'Resume' if self.paused else 'Pause'
                        elif name == 'vision':
                            self.show_enemy_vision = not self.show_enemy_vision
                        elif button.get('mode'):
                            self.mode = button['mode']
                            self._reset_game()
                            if self.mode == 'train':
                                self.training_running = True
                                self.training_episodes = 0
            
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    return False
                elif event.key == pygame.K_r:
                    self._reset_game()
                elif event.key == pygame.K_v:
                    self.show_enemy_vision = not self.show_enemy_vision
                elif event.key == pygame.K_SPACE:
                    if self.mode in ['demo', 'train'] and not self.env.done:
                        self.auto_step = True
                
                if self.mode == 'manual' and not self.env.done:
                    action = None
                    if event.key == pygame.K_LEFT:
                        action = 0
                    elif event.key == pygame.K_RIGHT:
                        action = 1
                    elif event.key == pygame.K_UP:
                        action = 2
                    elif event.key == pygame.K_DOWN:
                        action = 3
                    
                    if action is not None:
                        self._take_action(action)
        
        return True
    
    def _reset_game(self):
        self.env.reset()
        self.current_reward = 0.0
        self.message = "Game reset! Collect 3 keys, then reach matching door!"
        self.training_running = False
    
    def _take_action(self, action: int):
        state = self.env.get_state()
        next_state, reward, done, info = self.env.step(action)
        
        if self.mode in ['train']:
            self.agent.update(state, action, reward, next_state, done)
        
        self.current_reward = reward
        self.message = info.get('message', '')
        
        if done:
            if self.mode == 'train':
                self.agent.decay_epsilon()
                self.training_episodes += 1
                self.env.reset()
            else:
                if reward > 0:
                    self.message = f"Victory! Final Score: {self.env.score} Press R!"
                else:
                    self.message = f"Game Over! Score: {self.env.score} Press R!"
    
    def update(self):
        current_time = pygame.time.get_ticks()
        
        if self.mode == 'train' and self.training_running and not self.paused:
            if self.training_episodes < self.target_episodes:
                for _ in range(self.training_speed):
                    if self.training_episodes >= self.target_episodes:
                        break
                    
                    if self.env.done:
                        self.env.reset()
                    
                    state = self.env.get_state()
                    action = self.agent.choose_action(state, training=True)
                    next_state, reward, done, info = self.env.step(action)
                    self.agent.update(state, action, reward, next_state, done)
                    
                    if done:
                        self.agent.decay_epsilon()
                        self.agent.episode_rewards.append(self.env.total_reward)
                        self.training_episodes += 1
                        self.env.reset()
                
                self.message = f"Training... Episode {self.training_episodes}/{self.target_episodes}"
            else:
                self.training_running = False
                self.message = "Training complete! Demo mode to see learned policy!"
        
        elif self.mode == 'demo' and self.auto_step and not self.paused and not self.env.done:
            if current_time - self.last_step_time >= self.step_delay:
                state = self.env.get_state()
                action = self.agent.choose_action_greedy(state)
                self._take_action(action)
                self.last_step_time = current_time
                
                if self.env.done:
                    self.auto_step = False
    
    def render(self):
        self.screen.fill(COLORS['background'])
        
        self._draw_game_area()
        self._draw_keys()
        self._draw_doors()
        self._draw_coins()
        self._draw_enemy_vision()
        self._draw_enemy_a()
        self._draw_enemy_b()
        self._draw_agent()
        
        self._draw_info_panel()
        
        mouse_pos = pygame.mouse.get_pos()
        for button in self.buttons.values():
            self._draw_button(button, mouse_pos)
        
        self._draw_message()
        self._draw_reward_graph()
        
        pygame.display.flip()
    
    def run(self):
        running = True
        while running:
            running = self.handle_events()
            self.update()
            self.render()
            self.clock.tick(60)
        
        pygame.quit()
        sys.exit()
