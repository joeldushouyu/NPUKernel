mkdir -p build
cd build
cmake ..
#cmake --build . --target shared_kernel
#cmake --build . --target all_hosts

cmake --build . --target shared_kernel -- -j4 # -j$(nproc)
cmake --build . --target all_hosts -- -j4 # -j$(nproc)
