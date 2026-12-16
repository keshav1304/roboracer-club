# Headless RL training image: f1tenth_gym (v1.0.0 branch) + stable-baselines3 PPO, CPU only.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SDL_VIDEODRIVER=dummy

# git: clone f1tenth_gym; libgl1/libglib2.0-0: required by opencv-python (a f1tenth_gym dependency)
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Pinned to the v1.0.0 branch head (Gymnasium API). `main` is the legacy
# 0.2.x release that pins gym==0.19 / numpy<=1.22 and won't install here.
ARG F1TENTH_GYM_COMMIT=5a301bd0ae1ceaf7dec653e7549c8d099db58a6b
RUN git clone https://github.com/f1tenth/f1tenth_gym /opt/f1tenth_gym \
    && git -C /opt/f1tenth_gym checkout ${F1TENTH_GYM_COMMIT}

# Newer pip: the base image's pip rejects some package metadata on the PyTorch index.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch==2.3.1 \
        --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
COPY requirements.txt /tmp/requirements.txt
# Editable install: f1tenth_gym stores downloaded tracks in /opt/f1tenth_gym/maps.
RUN pip install --no-cache-dir -r /tmp/requirements.txt -e /opt/f1tenth_gym

# Bake tracks into the image so training never depends on the track server.
ARG TRACKS="Spielberg Monza Silverstone Austin"
COPY f110_rl/tracks.py /tmp/tracks.py
RUN python /tmp/tracks.py ${TRACKS}

WORKDIR /workspace
COPY . /workspace
