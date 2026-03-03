# Q-Learning Value Calculation Visualization

## Q-Learning Update Formula

```
Q(s, a) = Q(s, a) + α [r + γ max Q(s', a') - Q(s, a)]
```

## Visualization of Q-Value Calculation

### Components of the Update

| Component | Description | Value |
|-----------|-------------|-------|
| Q(s, a) | Current Q-value for state s and action a | 2.5 |
| α | Learning rate | 0.1 |
| r | Reward received | +5 (key collected) |
| γ | Discount factor | 0.95 |
| max Q(s', a') | Maximum Q-value for next state s' | 3.0 |
| TD Error | r + γ max Q(s', a') - Q(s, a) | 5 + 0.95*3 - 2.5 = 5.35 |
| Updated Q(s, a) | New Q-value | 2.5 + 0.1*5.35 = 3.035 |

## Calculation Process

1. **Current State (s)**: Agent is at (4, 0) without any keys
2. **Action (a)**: Move right to (4, 1)
3. **Next State (s')**: Agent is at (4, 1), still no keys
4. **Reward (r)**: +0.5 (used teleporter)
5. **Max Q(s', a')**: 2.8 (best action is to move right)

### Calculation
```
TD Error = 0.5 + (0.95 × 2.8) - 1.2 = 0.5 + 2.66 - 1.2 = 1.96
Updated Q = 1.2 + (0.1 × 1.96) = 1.396
```

## Learning Process Over Time

| Episode | Q(4,0,0,*,*) | Q(4,1,0,*,*) | Q(4,2,1,*,*) |
|---------|---------------|---------------|---------------|
| 100 | 0.8 | 1.2 | 0.5 |
| 500 | 1.5 | 2.1 | 1.8 |
| 1000 | 2.2 | 3.0 | 2.5 |
| 5000 | 3.5 | 4.2 | 3.8 |
| 10000 | 4.8 | 5.5 | 5.2 |
| 20000 | 6.2 | 7.0 | 6.8 |

## Key Insights

1. **Positive Reinforcement**: Q-values increase when actions lead to rewards
2. **Temporal Credit Assignment**: Rewards are propagated back through states
3. **Discounting**: Future rewards are worth less than immediate rewards
4. **Exploration vs Exploitation**: Balanced by ε-greedy strategy
5. **Convergence**: Q-values stabilize as learning progresses

## Visual Representation

```
  Q(s,a)
  ↑
  |
  |    . (s', a')
  |   /|
  |  / |
  | /  |
  |/   |
  .----.-----> s
  (s,a)  r
```

*Figure: Q-learning value propagation diagram*