# Use devel image for CUDA toolkit (nvcc) + build tools - required for StyleGAN2 JIT compilation
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-devel

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

WORKDIR /workspace

# Build tools for dlib and PyTorch CUDA extensions
RUN ln -fs /usr/share/zoneinfo/$TZ /etc/localtime \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        tzdata \
        build-essential \
        cmake \
        ninja-build \
        wget \
        git \
        bzip2 \
    && dpkg-reconfigure --frontend noninteractive tzdata \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip

COPY requirements.txt .
RUN pip install -r requirements.txt

CMD ["bash"]
