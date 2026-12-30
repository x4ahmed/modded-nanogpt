# The node image: #461's stack on top of the repository's image (`docker build -t modded-nanogpt .` from this tree's
# root: CUDA 13.1, Python 3.12, torch 2.10.0+cu128, requirements.txt with quack-kernels and nvidia-cutlass-dsl).
#   sudo docker build -t modded-nanogpt . && sudo docker build -t chorus461 -f records/track_1_short/2026-12-30_ChorusL8On461/Dockerfile .
# An image built from an older tree (#422's) lacks QuACK and CUTLASS DSL: both go in here at #461's exact versions
# (its installed-v1.txt), with torch held at the pinned build. polar-switch goes where #461's ozl_polar.py looks for
# it (/opt/polar-switch, commit 6f382f1e). The build has no GPU: node.sh imports what ozl_polar.py imports.
FROM modded-nanogpt
RUN pip install -q quack-kernels==0.6.5 nvidia-cutlass-dsl==4.8.0 nvidia-cutlass-dsl-libs-base==4.8.0 \
        nvidia-cutlass-dsl-libs-cu12==4.8.0 apache-tvm-ffi==0.1.16 torch-c-dlpack-ext==0.1.5 einops==0.8.2 \
        scipy==1.18.1 torch==2.10.0 && \
    git clone -q https://github.com/zhehangdu/polar-switch.git /opt/polar-switch && \
    git -C /opt/polar-switch checkout -q 6f382f1e4583804c62a2ebaa44917995bea8111f && \
    python -c "import torch; assert torch.__version__ == '2.10.0+cu128', torch.__version__"
ENV PYTHONPATH=/opt/polar-switch
