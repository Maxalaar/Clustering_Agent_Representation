#!/usr/bin/env bash
set -e

echo "Installing Craftium on Ubuntu/Debian Linux"

# 1. Update system and install basic tools
sudo apt update
sudo apt install -y git python3 python3-pip libpython3-dev

# 2. Clone the Craftium repository with submodules
git clone --recurse-submodules https://github.com/mikelma/craftium.git
cd craftium

# 3. Install system dependencies required by Luanti (C++ engine)
sudo apt install -y \
  g++ make libc6-dev cmake libpng-dev libjpeg-dev libgl1-mesa-dev \
  libsqlite3-dev libogg-dev libvorbis-dev libopenal-dev \
  libcurl4-gnutls-dev libfreetype6-dev zlib1g-dev libgmp-dev \
  libjsoncpp-dev libzstd-dev libluajit-5.1-dev gettext libsdl2-dev

# 4. Update setuptools
pip install --upgrade setuptools

# 5. Install Craftium
pip install .

# 6. Install gymnasium and ale-py
pip install "gymnasium>=1.1.0"
pip install "ale-py>=0.11.1"

echo "Craftium installation completed successfully."