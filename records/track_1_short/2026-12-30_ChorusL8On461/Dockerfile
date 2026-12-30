# The node image: #461's stack on top of the repository's image (`docker build -t modded-nanogpt .` from this tree's
# root: CUDA 13.1, Python 3.12, torch 2.10.0+cu128, requirements.txt with quack-kernels and nvidia-cutlass-dsl).
#   sudo docker build -t modded-nanogpt . && sudo docker build -t chorus461 -f records/track_1_short/2026-12-30_ChorusL8On461/Dockerfile .
# An image built from an older tree lacks QuACK and CUTLASS DSL: they are installed here too, with torch held at the
# pinned build. polar-switch goes where #461's ozl_polar.py looks for it (/opt/polar-switch, commit 6f382f1e).
FROM modded-nanogpt
RUN pip install -q quack-kernels==0.6.5 nvidia-cutlass-dsl==4.8.0 torch==2.10.0 scipy && \
    git clone -q https://github.com/zhehangdu/polar-switch.git /opt/polar-switch && \
    git -C /opt/polar-switch checkout -q 6f382f1e && \
    python -c "import torch, quack, cutlass; assert torch.__version__ == '2.10.0+cu128', torch.__version__"
ENV PYTHONPATH=/opt/polar-switch
