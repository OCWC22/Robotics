# State of Robot Learning (December 2025) - Explained for Software Engineers

This is a detailed breakdown of Kyle Vedder's article on the current state of robot learning, explained for someone with a software engineering background but no robotics experience.

---

## TL;DR

As of late 2025, almost all robot learning systems use **Behavior Cloning** (BC) — essentially supervised learning where robots learn by copying human demonstrations. While this approach "kind of sucks" according to the article, it's the best we have. The main bottlenecks are data collection speed and quality, not model architecture. Alternatives like reinforcement learning and simulation haven't panned out yet for manipulation tasks.

---

## 1. Behavior Cloning (BC) / Imitation Learning

### What It Is (Software Analogy)

Think of it like training a machine learning model to predict the next token in a sequence (like GPT), but instead of predicting words, you're predicting **robot actions**.

```
Input: [camera images, joint angles, task description]
Output: [predicted actions for next ~1 second]
```

This is pure **supervised learning** — the same paradigm you'd use for image classification or sentiment analysis. You have labeled training data (human demonstrations) and you train a model to minimize prediction error.

### How It Works

1. **Data Collection**: A human operator demonstrates a task (e.g., picking up a cup) while the robot records:
   - Camera images (what the robot sees)
   - Joint angles (proprioception — where the robot's limbs are)
   - The actions the human takes (joint velocities, gripper commands)

2. **Training**: A neural network learns to map `(observation) → (action)` using standard supervised learning

3. **Inference**: Given new observations, the robot predicts what action the human would have taken

### Action Chunking

Rather than predicting a single action, modern systems predict an "action chunk" — typically the next ~1 second of actions at 50Hz (so ~50 actions at once). This is analogous to how language models predict multiple tokens rather than one at a time.

```python
# Pseudocode
def policy(observation):
    # Returns next 50 actions (1 second at 50Hz)
    return model.predict(observation)  # shape: (50, action_dim)
```

### Why BC "Kind of Sucks"

**The Distribution Shift Problem** (crucial to understand):

Imagine training a self-driving model only on data from perfect drivers. The model learns what to do when everything is going right. But what happens when the car drifts slightly off-course? The model has never seen that situation — it wasn't in the training data.

```
Training data:  [optimal states] → [optimal actions]
Real world:     [slightly wrong state] → ??? (never trained on this)
```

Each small error compounds. The robot ends up in states it's never seen, makes worse predictions, ends up in even more unfamiliar states, and so on. This is called **compounding error** or **covariate shift**.

**Software Analogy**: It's like training a chatbot only on successful conversations. When a user says something unexpected, the bot gives a bad response, which confuses the user more, leading to worse responses — a death spiral.

---

## 2. DAgger (Dataset Aggregation) — A Partial Fix

### The Core Idea

DAgger addresses distribution shift by iteratively collecting data from states the robot *actually visits*, not just optimal demonstrations.

### How It Works

```
Round 1:
  1. Human demonstrates task → collect dataset D1
  2. Train policy π1 on D1

Round 2:
  1. Run policy π1 (robot tries the task)
  2. Human labels what they WOULD have done at each state the robot visited
  3. Add this to dataset: D2 = D1 + new_data
  4. Train policy π2 on D2

Round N:
  (repeat, with robot getting progressively better)
```

### The "Data Sommelier" Problem

From the article: training is bottlenecked on the *"hustle (and taste) of the data sommelier doing DAgger"*.

This means:
- Someone needs to monitor the robot's failures
- Identify which states need more demonstrations
- Collect targeted data for those failure cases
- This is manual, tedious, and requires expertise

**Software Analogy**: It's like having a human-in-the-loop for active learning, but instead of labeling images, they're physically demonstrating robot actions. Very slow.

---

## 3. Reinforcement Learning (RL) — The Dream That Hasn't Panned Out

### Why RL Seems Perfect for Robotics

In RL, an agent:
1. Tries random actions (exploration)
2. Receives rewards/penalties based on outcomes
3. Learns to maximize reward through trial and error

For robotics, this would mean:
- Robot can recover from mistakes by exploring
- Can become **super-human** by discovering strategies humans wouldn't
- No need for expensive human demonstrations

### Why It Works for LLMs (RLHF)

LLMs use RL from Human Feedback (RLHF) to improve beyond their supervised training:
- Generate many responses
- Get reward signal from humans or reward model
- Update policy to generate higher-reward responses

The iterations are fast (milliseconds) and cheap (no physical hardware).

### Why It Fails for Physical Robots

| LLM Training | Robot Training |
|--------------|----------------|
| Generate text in milliseconds | Physical movements take seconds |
| Cheap to sample millions of responses | Each physical trial is expensive |
| Errors are harmless | Errors can break hardware, hurt people |
| Easy to reset | Physical reset is slow/impossible |
| Reward is clear (human preference) | What's the reward for "fold laundry"? |

**The Exploration Problem**: A robot randomly flailing around will:
- Break things
- Hurt itself
- Never accidentally do something useful

It's like asking someone to learn piano by randomly pressing keys — they'll never discover music through pure random exploration.

**Software Analogy**: Imagine if every iteration of gradient descent required 10 seconds of real time and cost $1. That's robot RL.

---

## 4. Simulation — Train in Virtual World, Deploy in Real World

### The Appeal

- Infinite data
- Fast iteration (1000x real-time)
- Safe (can crash virtual robots)
- Parallelizable (run millions of simulations)

### The Reality Check: The Sim-to-Real Gap

Policies trained in simulation often fail catastrophically in the real world because:

1. **Visual Differences**: Simulated images don't look like real images (lighting, textures, camera noise)

2. **Physics Differences**: Real-world physics are messy:
   - Friction is complex and variable
   - Contacts are soft and imprecise
   - Objects deform unexpectedly
   - Delays and latencies exist

3. **Unmodeled Phenomena**: Simulators can't model everything (air currents, sensor drift, cable tangling)

```
Simulation:  Perfect physics, perfect sensors, instant reset
Real world:  Noisy sensors, unknown friction, objects slip randomly
```

### Domain Randomization — A Partial Solution

The idea: make simulation so varied that the real world is just "another random variation."

**How It Works**:
```python
# During training, randomize everything
physics_params = {
    'friction': random.uniform(0.1, 1.0),
    'mass': random.uniform(0.5, 2.0) * nominal_mass,
    'motor_delay': random.uniform(0, 50) # milliseconds
}
visual_params = {
    'lighting': random_lighting(),
    'textures': random_textures(),
    'camera_noise': random.uniform(0, 0.1)
}
# Train on this randomized environment
```

If the policy can handle all these variations, it might handle the real world too.

### Where Sim-to-Real Works

- **Locomotion** (walking, running): Physics are well-understood, state is mostly internal (joint angles)
- **Highly structured tasks**: Factory assembly with known objects in fixed positions

### Where It Fails

- **Manipulation**: Grasping, moving objects, tool use — the physics of contact and deformation are too hard to simulate accurately

---

## 5. World Models — Learned Simulators

### The Concept

Instead of hand-engineering a simulator, **learn** one from data.

```
Traditional Simulator:
  Hand-coded physics engine + 3D artists → virtual world

World Model:
  Train neural network on real video → learned dynamics model
```

A world model predicts: given current state + action → what happens next?

### Why This Is Exciting

**Key Insight**: Training a world model is easier than training a policy.

- **Policy** needs to know the *optimal* action at every state
- **World Model** just needs to predict what *happens* given any state-action pair

This means ALL data helps — not just optimal demonstrations. A robot bumping into things still teaches the world model about collision physics.

```python
# World model training
# ANY state-action-next_state tuple is valid training data
for (state, action, next_state) in all_robot_experiences:
    loss = world_model.predict(state, action) - next_state
    world_model.update(loss)
```

### Current State (2025)

World models are an active research area with some promising results:
- Can generate plausible video predictions
- Starting to be used for training policies in imagination
- Not yet reliable enough for complex manipulation

**The Vision**: Train a general-purpose world model on massive amounts of video, then use it to:
1. Generate training data for policies (synthetic demonstrations)
2. Allow policies to "practice" in imagination before acting
3. Evaluate counterfactuals ("what if I had grasped differently?")

---

## 6. The Current State Summary

| Approach | Status | Bottleneck |
|----------|--------|------------|
| Behavior Cloning | **Current standard** | Data collection speed, distribution shift |
| DAgger | Incremental improvement | Manual expert intervention required |
| RL from scratch | Doesn't work | Exploration, sample efficiency |
| Pure simulation | Only works for locomotion | Sim-to-real gap |
| World models | Promising research | Not mature enough yet |

### The Honest Assessment

From the article: the 2025 BC stack "kind of sucks" because:

1. **Data collection is slow**: Humans can only demonstrate so fast
2. **Distribution shift persists**: Robots still fail in novel states
3. **The data sommelier bottleneck**: Fixing failures requires manual expert intervention
4. **No automatic improvement**: Unlike LLMs that can self-improve through RL, robots are stuck

### What This Means for the Future

The field is searching for ways to:
- Scale data collection (multiple robots, better teleoperation)
- Enable automatic improvement (robot RL that actually works)
- Build better world models (learned simulators that capture real physics)
- Combine approaches (BC for initialization, RL for improvement)

---

## Glossary for Software Engineers

| Robotics Term | Software Equivalent |
|---------------|---------------------|
| Policy | Model/function that outputs actions |
| State | Input features (images, sensor data) |
| Action | Output (motor commands) |
| Episode | One complete task attempt |
| Rollout | Running the policy to generate a trajectory |
| Trajectory | Sequence of (state, action) pairs |
| Proprioception | Internal state sensing (joint angles) |
| End-effector | The robot's "hand" or tool tip |
| Teleoperation | Remote control by human |

---

## Sources

- [State of Robot Learning, December 2025 - Kyle Vedder](https://vedder.io/misc/state_of_robot_learning_dec_2025.html)
- [Imitation Learning - MIT Underactuated Robotics](https://underactuated.mit.edu/imitation.html)
- [Stanford CS237B - Imitation Learning Lecture](https://web.stanford.edu/class/cs237b/pdfs/lecture/lecture_10111213.pdf)
- [DAgger Algorithm - Imitation Library](https://imitation.readthedocs.io/en/latest/algorithms/dagger.html)
- [Domain Randomization for Sim2Real Transfer - Lilian Weng](https://lilianweng.github.io/posts/2019-05-05-domain-randomization/)
- [Sim-to-Real Transfer Survey](https://arxiv.org/abs/2009.13303)
- [World Models in Robotics - Learning to Simulate Robot Worlds](https://simulatingrobotworlds.github.io/)
- [Robotic World Model - ETH Zurich](https://arxiv.org/abs/2501.10100)
- [World Models Explained - Built In](https://builtin.com/articles/ai-world-models-explained)
