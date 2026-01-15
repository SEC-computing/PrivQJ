#!/bin/bash

# This script automates the setup and build process for the FIT_test project.

# Check and install required packages
REQUIRED_PKGS=(g++ cmake make libgmp-dev libssl-dev)
MISSING_PKGS=()

# Check g++ version
if command -v g++ >/dev/null 2>&1; then
    GPP_VER=$(g++ -dumpversion | cut -d. -f1)
    if [ "$GPP_VER" -lt 8 ]; then
        MISSING_PKGS+=("g++")
    fi
else
    MISSING_PKGS+=("g++")
fi

# Check other packages
for pkg in cmake make; do
    command -v "$pkg" >/dev/null 2>&1 || MISSING_PKGS+=("$pkg")
done
for pkg in libgmp-dev libssl-dev; do
    dpkg -s "$pkg" >/dev/null 2>&1 || MISSING_PKGS+=("$pkg")
done

if [ ${#MISSING_PKGS[@]} -ne 0 ]; then
    echo "Installing missing packages: ${MISSING_PKGS[*]}"
    sudo apt-get update
    sudo apt-get install -y "${MISSING_PKGS[@]}"
else
    echo "-- All required packages are already installed."
fi


# Check and install SEAL 3.3.2
if [ ! -d "SEAL" ]; then
    echo "Installing Microsoft SEAL 3.3.2..."
    git clone https://github.com/microsoft/SEAL.git
    cd SEAL || exit
    git checkout 3.3.2
    cd native/src
    # Ensure <mutex> is included after <shared_mutex> in seal/util/locks.h
    LOCKS_H="seal/util/locks.h"
    if [ -f "$LOCKS_H" ]; then
        if ! grep -q '#include <mutex>' "$LOCKS_H"; then
            if grep -q '#include <shared_mutex>' "$LOCKS_H"; then
                sed -i '/#include <shared_mutex>/a #include <mutex>' "$LOCKS_H"
                echo "Inserted #include <mutex> into $LOCKS_H"
            else
                # fallback: prepend include if shared_mutex not found
                sed -i '1i #include <mutex>' "$LOCKS_H"
                echo "Prepended #include <mutex> to $LOCKS_H"
            fi
        else
            echo "-- $LOCKS_H already contains #include <mutex>"
        fi
    else
        echo "Warning: $LOCKS_H not found"
    fi
    cmake .
    make
    sudo make install
    cd ../../..
fi

# Check and install Eigen 3.3
if [ ! -d "eigen" ]; then
    echo "Installing Eigen 3.3..."
    wget https://gitlab.com/libeigen/eigen/-/archive/3.3/eigen-3.3.tar.gz
    tar -xzf eigen-3.3.tar.gz
    mv eigen-3.3 eigen
    rm eigen-3.3.tar.gz
    cd eigen
    mkdir build
    cd build || exit
    cmake ..
    sudo make install
    cd ../..
else
    echo "-- Eigen 3.3 already detected."
fi

# Create a build directory if it doesn't exist
if [ ! -d "build" ]; then
    mkdir build
fi

# Navigate to the build directory
cd build || exit

# Run cmake and make
cmake ..
make
