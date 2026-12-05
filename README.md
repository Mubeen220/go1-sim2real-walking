# Unitree Go1 · Simulation to hardware

**[Watch the walking demo · 75 seconds](docs/results/videos/walking_sim_to_real.mp4)**

<p align="justify">
  M2 research internship by <strong>Muhammad Mubeen Rubbani</strong> at IBISC, Université d’Évry Paris-Saclay (2026).
</p>

## Walking in three stages

| Isaac Lab training | MuJoCo forward walking | Real Go1 forward walking |
| --- | --- | --- |
| ![Parallel Go1 training][isaac-lab-loop] | ![Go1 walking forward in MuJoCo][mujoco-loop] | ![Physical Go1 walking forward][hardware-loop] |

```mermaid
flowchart LR
  A["Isaac Lab: Train and export"] --> B["MuJoCo: Speed sweep and six directions"]
  B -->|Checks pass| C["Go1: Suspended joint check"]
  C -->|Motion verified| D["Go1: Ground test"]
```

<p align="justify">
  The MuJoCo evaluator and robot runner share the observation builder, joint mappings, and NumPy inference. In MuJoCo, check the forward-speed sweep and responses in all six commanded directions.
  Verify joint motion during the suspended test before ground trials.
</p>

[Full validation and deployment procedure](docs/WORKFLOW_REPORT.md).

<p align="justify">
  <strong>My contribution.</strong> I trained and compared three Go1 walking policies, built a shared NumPy inference path for MuJoCo and the robot, and took Policy A through suspended and ground tests.
</p>

## Walking results

<p align="center">
  <img src="docs/images/mujoco_speed_sweep.png" width="900" alt="MuJoCo speed sweep showing Policy A tracking and Policy C dead zone and overshoot">
</p>

<p align="justify">
  <strong>Policy A</strong> walked forward and backward on hardware. <strong>Policy C</strong> had the strongest training metrics, then showed a low-speed dead zone and high-speed overshoot in MuJoCo.
</p>

[Archived sweep values](docs/thesis_numerical_results.txt) · [All three policies](docs/POLICY_REFERENCE.md) · [Plots, data, and videos](docs/GALLERY.md)

## Backflip in simulation

**[Watch the Go1 backflip · 6.5 seconds](docs/results/go1_backflip_simulation.mp4)**

<p align="center">
  <a href="docs/results/go1_backflip_simulation.mp4"><img src="docs/images/go1_backflip_loop.gif" width="520" alt="Go1 completing a backflip in Isaac Gym"></a>
</p>

### Five stages in Isaac Lab

<p align="center">
  <img src="docs/results/backflip_stages.jpg" width="678" alt="Five stages: stand, sit, jump, rotate in the air, and land">
</p>

[Read the Isaac Lab and MuJoCo findings](docs/BACKFLIP.md)

## What transferred

| Task | Isaac Lab | MuJoCo | Physical Go1 |
| --- | --- | --- | --- |
| Walking | PPO policies trained and evaluated | Policy A passed the transfer check | Forward and backward walking. Turning and low-speed tracking were weaker. |
| Backflip | Full backward rotation | Default actuator limits prevented a clean launch. The manoeuvre proceeded with adjusted settings. | No trials |

## Run the MuJoCo demo

<p align="justify">
  Use Git and a Python environment that supports the project dependencies. The evaluation uses the included Policy A weights and Go1 model.
</p>

```bash
git clone https://github.com/Mubeen220/go1-sim2real-walking.git
cd go1-sim2real-walking
python -m pip install -r requirements.txt
python -m pytest tests/
python mujoco_sim2sim/deploy_sim_test.py
```

| Reproduction check | Reference |
| --- | --- |
| Policy weights | `exported_policies/go1_deploy_proven/policy_weights.npz` |
| MuJoCo output | At a 0.50 m/s command, Policy A achieved 0.465 m/s in the [archived sweep](docs/thesis_numerical_results.txt). |

[Isaac Lab setup](isaaclab/README.md) · [Training configs](isaaclab/run_configs) · [Deployment guide](docs/WORKFLOW_REPORT.md) · [Exported policies](exported_policies)

## Cite this project

```text
Rubbani, Muhammad Mubeen. (2026). Unitree Go1 locomotion and simulation transfer. M2 internship project, IBISC. https://github.com/Mubeen220/go1-sim2real-walking
```

<p align="justify">
  The bundled Go1 model uses the <a href="mujoco_sim2sim/mujoco_menagerie/unitree_go1/LICENSE">BSD-3-Clause license</a>. The internship code license is pending.
</p>

[isaac-lab-loop]: docs/images/walking_isaac_lab.gif
[mujoco-loop]: docs/images/walking_mujoco.gif
[hardware-loop]: docs/images/walking_real_go1.gif
