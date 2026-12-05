# Go1 backflip in simulation

The IBISC internship explored a standing backflip on the Unitree Go1 alongside the [walking controller](../README.md).

| Environment | Result |
| --- | --- |
| Isaac Lab | The policy completed a full backward rotation reliably in the reported experiments. Landing was partially refined. |
| MuJoCo, default actuator limits | The policy failed to launch cleanly under the model's actuator torque cap. |
| MuJoCo, adjusted actuator settings | Increasing the simulated torque limit and adjusting the control gains allowed the manoeuvre to proceed. |
| Physical Unitree Go1 | No backflip trials were conducted. |

## Demonstration

[Watch the Go1 backflip in simulation](results/go1_backflip_simulation.mp4). This clip shows the manoeuvre in Isaac Gym.

## Isaac Lab training

The task used staged reward shaping for standing, crouching, jumping, rotating in the air, and landing. The walking rewards were disabled for this experiment. The episode was tuned for a single flip and landing.

![Five-stage Isaac Lab backflip sequence from the internship report](results/backflip_stages.jpg)

## MuJoCo transfer check

The internship report identifies launch torque as the limiting factor. The MuJoCo model capped hip and thigh torque at approximately 23.7 N·m in the reported experiment. The adjusted-setting result shows how sensitive the manoeuvre was to the actuator model. The report does not establish a landing success rate or performance under hardware actuator limits.

The repository's MuJoCo quick start evaluates the walking policy.

## Source

Muhammad Mubeen Rubbani, M2 internship report, IBISC laboratory, Université d’Évry Paris-Saclay, August 2026. See Chapter 7 and Sections 8.5 and 8.10.
