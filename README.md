# A1-MuJoCo

[Open in Colab](https://colab.research.google.com/github/xiaoa5/A1-MuJoCo/blob/main/A1_Colab.ipynb) · [A1 model license](a1_repro/LICENSE-A1)

A CPU-first reconstruction of a 2021 Unitree A1 experiment. A convex MPC supplies stance forces, a Raibert planner supplies swing targets, and a PPO policy learns 12 additive corrections. The forward speed command is 3.6 m/s. Achieving that speed remains an experimental question.

## Run in Colab

Use a fresh CPU runtime. The notebook runs the tests, measures zero-residual locomotion and trains 512 + 512 transitions with a checkpoint reload in between. No Drive access is needed for that test. Use the final opt-in cell to train on four environments and persist checkpoints in your own Drive. A restart restores model, optimizer and observation moments and starts new episodes. It does not preserve the parallel simulators or their RNG streams.

For another Linux runtime with PyTorch already installed, run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m a1_repro.train --output-dir runs/demo --total-steps 1024 --n-envs 2 --n-steps 128 --checkpoint-steps 512 --eval-episodes 2
```

## Experiment contract

| Component | Setting |
|---|---|
| A1 | FR, FL, RR, RL with abduction, thigh and calf in each leg |
| Reset | Base height 0.28–0.33 m, 500 settling steps with joint PD |
| Physics | 1 ms, gravity −10 m/s², 5 substeps per policy decision |
| Gait | 150 ms stance, 60% duty, initial phases 0, 0.25, 0.5, 0.25 |
| Stance | Replan every 5 ms, 10 prediction intervals of 25 ms, contact constraints, OSQP |
| Swing | Raibert foot placement, analytic leg IK, Kp 100, Kd 1/2/2 |
| Observation | 12 torque flags, 12 base commands, xyz position, world velocity, xyzw orientation, world angular velocity. Clip to ±20 before normalization |
| Action | ±0.3 N·m in torque mode or ±0.3 radians in swing mode |
| Episode | Height outside [0.15, 0.8] m ends the episode. The historical pre-increment counter times out at 2,502 decisions |
| PPO | ReLU, two shared 256-wide layers and separate 256-wide actor and critic heads, observation normalization only |
| Secondary experiment | SAC with a replay buffer. Use a separate run directory and one environment |

The reward combines forward speed, lateral/vertical speed, tilt, survival and the squared residual penalty from the 2021 experiment. Compare episode length, speed error and fall rate on paired seeds. An increase in reward alone does not demonstrate speed tracking.

## Scope of the reproduction

The archived PPO used Stable-Baselines3 1.0. The optional conversion tool imports numeric policy tensors and observation moments, checks actor and critic outputs on 16 observations, and starts a fresh optimizer. Only use trusted files. No user weights or run data are included. Keep checkpoints outside the source tree. The training archive includes a replay buffer for SAC. Use a separate directory for each configuration.

This port retains the historical MPC terminal convention by default. MuJoCo uses an explicit heading frame, analytic IK, foot sphere contacts, a different inertial/contact model and 33.5 N·m actuator limits. Passive joint damping and dry friction are disabled to avoid duplicating the controller. Visual meshes are omitted. These differences prevent exact PyBullet trajectory matching. The simulator is intended for research in simulation only.

## Sources

- [MuJoCo Menagerie Unitree A1](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_a1) supplies the unmodified MJCF under the included BSD-3-Clause license. The code adapts the XML in memory.
- [motion-imitation 0.0.2](https://pypi.org/project/motion-imitation/0.0.2/) and its [controller implementation](https://github.com/erwincoumans/motion_imitation/tree/master/mpc_controller) are the reference for the gait, swing trajectory and single-rigid-body model. This project implements the optimization in Python with OSQP.
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) provides PPO, SAC and VecNormalize.

The separate GPU/MJX implementation is planned for phase B.
