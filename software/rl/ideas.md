This is my attempt at rearchitecting the sim/ folder to make it more organised and easier to follow. also want to make it easier to extend to more tasks, actions, algorithmns, and libraries (stabe base 3 vs rllib)

### General Requirements for Project

- Simulator - Mujoco, Gymnasium
  - General
    - The environemnt where the policy / agent acts to learn through trial and error
    - Rendering table, rods, ball, players
    - Run physics equations based on policy actions
    - Return next state based on policy actions in envs
    - Use Gym to set, reset, step in sim

- Training
  - General
    - Support different libraries (stable base and rllib)
    - Support different algos
    - Generate a model file (.sb3, or .pkl etc)
    - Update weights and biases of model file during training
    - Input environment state and update reward function
    - Define tasks, actions, events
      - Tasks are ball dribbling, passing ball, 
      - Actions are driving foosball rods linearly and rotationally
      - Events are players hitting the ball, scoring goals etc.
    - Monitor events 
      - (so we need more inputs than environment state or just extend the environment state object to include more info?)

### Software Organisation

- 

