This is my attempt at rearchitecting the sim/ folder to make it more organised and easier to follow. also want to make it easier to extend to more tasks, actions, algorithmns, and libraries (Stable-Baselines3 vs MuJoCo MJX/JAX)

### General Requirements for Project

- Simulator - Mujoco, Gymnasium
  - General
    - The environemnt where the policy / agent acts to learn through trial and error
    - Rendering table, rods, ball, players
    - Run physics equations based on policy actions
    - Return next state based on policy actions in envs
    - Use Gym to set, reset, step in sim
    - Share a single table physics definition across CPU and GPU simulation

- Training
  - General
    - Support different libraries (Stable-Baselines3 on CPU and MuJoCo MJX/JAX on GPU)
    - Support different algos
    - Generate a model file (.sb3, or .pkl etc)
    - Update weights and biases of model file during training
    - Input environment state and update reward function
    - Define tasks, actions, events
      - Tasks are ball dribbling, passing ball, 
      - Actions are driving foosball rods linearly and rotationally
      - Events are players hitting the ball, scoring goals etc.
    - Monitor events
      - Keep policy observations and simulator events separate: observations stay purely physical kinematics measurable on the real table, while simulator-detected events stay separate for rewards, constraints, and logging.

### Software Organisation

- Separate responsibilities into decoupled modules: table physics, simulation environments, event detection, rewards/constraints, swappable action spaces, classical baseline, training, evaluation, and hardware interface boundaries.
- Support swappable control representations (classical AI, direct velocity, position/angle control, hybrid skills, and discrete macro-actions) over the same table so policies are directly comparable.
