# Waveshare DonkeyCar

Autonomous driving with only a camera, on a [Waveshare PiRacer Pro](https://www.waveshare.com/piracer-pro.htm)
and a Raspberry Pi, using [Donkeycar](https://github.com/autorope/donkeycar).

**Watch:** [line following](https://www.youtube.com/watch?v=U_DXo-ofhXc) ·
[lane keeping](https://www.youtube.com/watch?v=HCT4SYDuZ0k)

## Three ways to drive

| Approach | How it works | Code | Status |
|---|---|---|---|
| [Line following](docs/DOCUMENTATION.md#line-following) | Finds one colored line and steers to keep it in the same place in the image | `cv_parts/line_follower.py` | Works on the car ([video](https://www.youtube.com/watch?v=U_DXo-ofhXc)) |
| [Lane keeping](docs/DOCUMENTATION.md#lane-keeping) | Finds the left and right lines and steers to the middle | `cv_parts/lane_keeper.py` | Works on the car ([video](https://www.youtube.com/watch?v=HCT4SYDuZ0k)) |
| [Imitation learning](docs/DOCUMENTATION.md#imitation-learning) | A neural network learns to steer from recordings of a person driving | `train.py`, `models/mypilot.tflite` | Trained. Comparison with the other two still to do |

## Run it

On the car, with Donkeycar installed. Calibrate steering and throttle first, with the wheels off the ground. See
[PWM tuning](docs/DOCUMENTATION.md#pwm-tuning).

```bash
cd waveshare-donkeycar/mycar

# Lane keeping (the default in myconfig.py) or line following
python manage.py drive

# Imitation learning, with the model in this repo
python manage.py drive --model models/mypilot.tflite --type tflite_linear

# Imitation learning, trained on your own driving
python train.py --tubs data/ --model models/mypilot.h5
python manage.py drive --model models/mypilot.h5
```

To switch from lane keeping to line following, change `CV_CONTROLLER_MODULE` and `CV_CONTROLLER_CLASS` in
`myconfig.py`.

Driving recordings are not in Git.

## What's here

| Folder | What's in it |
|---|---|
| [mycar/](mycar/) | The code that runs on the car. Settings are in `myconfig.py` |
| [mycar/models/](mycar/models/) | The trained imitation learning model |
| [mycar/teleop/](mycar/teleop/teleop.md) | Driving with a gamepad, and motor tests |
| [mysim/](mysim/) | The same setup for the Donkey simulator |
| [docs/](docs/DOCUMENTATION.md) | Hardware setup, how each driver works, tuning |
