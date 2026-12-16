# Waveshare DonkeyCar

Autonomous driving with only a camera, on a [Waveshare PiRacer Pro](https://www.waveshare.com/piracer-pro.htm)
and a Raspberry Pi, using [Donkeycar](https://github.com/autorope/donkeycar).

**Watch:** [line following](https://www.youtube.com/watch?v=U_DXo-ofhXc) ·
[lane keeping](https://www.youtube.com/watch?v=HCT4SYDuZ0k)

## Two ways to drive

| Driver | How it works | Status |
|---|---|---|
| Classic vision | Finds the lane lines by color and steers between them with a PID controller | Works on the car (videos above) |
| Learned | A neural network copies how a person drove | Trained. Comparison with classic vision still to do |

## Run it

On the car, with Donkeycar installed:

```bash
cd waveshare-donkeycar/mycar
python manage.py drive                                        # classic vision
python train.py --tubs data/ --model models/mypilot.h5        # train on your own driving
python manage.py drive --model models/mypilot.h5              # learned driver
```

Calibrate steering and throttle first, with the wheels off the ground. See
[PWM tuning](docs/DOCUMENTATION.md#pwm-tuning).

Driving data and trained models are not in Git.

## What's here

| Folder | What's in it |
|---|---|
| [mycar/](mycar/) | The code that runs on the car. Settings are in `myconfig.py` |
| [mycar/teleop/](mycar/teleop/teleop.md) | Driving with a gamepad, and motor tests |
| [mysim/](mysim/) | The same setup for the Donkey simulator |
| [docs/](docs/DOCUMENTATION.md) | Hardware setup, how each driver works, tuning |

## Built by

- **Keshav Mohta**: car setup, line following, lane keeping, documentation
- **[@MLN-MNJ](https://github.com/MLN-MNJ)**: gamepad driving and motor tests

Missing or wrong? Please fix this list in a PR.
