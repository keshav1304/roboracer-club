# Penn RoboRacer Club

Autonomous racing, in simulation and on real cars.

## Projects

| Project | What it is | Status |
|---|---|---|
| [roboracer-playground](roboracer-playground/) | Run and tune racing algorithms in the browser: map a track, optimize a raceline, race it | Ready |
| [roboracer-sim-competitions](roboracer-sim-competitions/) | Our entries for the AutoDRIVE sim racing leagues at ICRA 2026 (9th overall) and IROS 2026 | Ready |
| [rl-racer](rl-racer/) | A neural network that learns to race, trained with reinforcement learning | Ready |
| [neoracer](neoracer/) | Map a track, draw a raceline and race it on our Jetson car | Not yet retested on the car |
| [waveshare-donkeycar](waveshare-donkeycar/) | Camera-only driving on a small Raspberry Pi car | Not yet retested on the car |
| [roboracer-website](roboracer-website/) | The club website | Ready |

## Where work happens

`main` holds projects that are ready to show. Drafts and experiments live on branches:

| Branch | What's there |
|---|---|
| `env-v2`, `rl-pod`, `rl-pod-autodrive`, `rl-pod-env`, `foundationRL` | The work behind `rl-racer` |
| `physical-car` | The work behind `neoracer` |
| `Decision-Models` | Choosing when to overtake, brake or avoid, and the overtaking models |
| `cv_test` | An early snapshot of `main`, including the first RL trial (`rl-test`) |

Want to contribute? Read [CONTRIBUTING.md](CONTRIBUTING.md).
