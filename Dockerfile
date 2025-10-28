# ---------- build stage ----------
FROM ubuntu:22.04 AS builder
ENV DEBIAN_FRONTEND=noninteractive

# Install LLVM 17 toolchain + basics
RUN apt-get update && apt-get install -y wget gnupg lsb-release software-properties-common \
 && wget https://apt.llvm.org/llvm.sh -O /tmp/llvm.sh \
 && chmod +x /tmp/llvm.sh && /tmp/llvm.sh 17 all \
 && apt-get install -y build-essential ninja-build python3 python3-pip

# after installing LLVM with llvm.sh
RUN apt-get update && apt-get install -y clang-17 llvm-17-dev lld-17

# Tell your script which binaries to use
ENV LLVM_CONFIG=llvm-config-17
ENV CXX=clang++-17

# Put your pass sources + build script in /work/pass
WORKDIR /work/pass
COPY opt-driver/*.cpp /work/pass/
COPY opt-driver/build.sh /work/pass/

# Make sure build.sh is executable; export llvm-config for convenience
ENV LLVM_VERSION=17
ENV LLVM_CONFIG=llvm-config-17

# Run your script; it should create dist/libMyPass.so
RUN chmod +x ./build.sh && ./build.sh

# ---------- runtime stage ----------
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive

# Only the minimal LLVM tools (opt/clang optional) + Python to run scripts
RUN apt-get update && apt-get install -y wget gnupg lsb-release software-properties-common \
 && wget https://apt.llvm.org/llvm.sh -O /tmp/llvm.sh \
 && chmod +x /tmp/llvm.sh && /tmp/llvm.sh 17 llvm-toolchain \
 && apt-get install -y python3 python3-pip \
 && rm -rf /var/lib/apt/lists/*

# Copy the built plugin from the builder stage
COPY --from=builder /work/pass/dist /opt/mypass
ENV LD_LIBRARY_PATH=/opt/mypass:${LD_LIBRARY_PATH}
ENV PATH=/usr/lib/llvm-17/bin:${PATH}

# Your Python runner (unchanged from before)
WORKDIR /app
COPY ll/ /app/ll
COPY opt-driver/driver.py /app/
CMD ["python3", "driver.py"]
