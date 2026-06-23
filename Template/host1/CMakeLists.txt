cmake_minimum_required(VERSION 3.13)
project(HOST1_Project)

# ========== Host-Specific Configuration ==========
set(DEVICE "npu2" CACHE STRING "Device target: npu1 or npu2")
set(TRACE_SIZE "0" CACHE STRING "Trace size parameter")
set(ENABLE_CHESSCC ON CACHE BOOL "Enable CHESSCC compiler (slow)")
set(HOME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "Project home directory")
set(HOST_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

# ========== Derived Configurations ==========
set(IRON_ARGS ${DEVICE} ${TRACE_SIZE})

# ========== Load Modules ==========
# NOTE: kernel.cmake is handled by root CMakeLists.txt for shared kernel
include(${HOME_DIR}/makefiles/common.cmake)
# include(${HOME_DIR}/makefiles/kernel.cmake)  # Commented out - using shared kernel
include(${HOME_DIR}/makefiles/bitstream.cmake)
include(${HOME_DIR}/makefiles/mlir_bitstream.cmake)

# Set HOST_NAME for host.cmake
get_filename_component(HOST_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)
include(${HOME_DIR}/makefiles/host.cmake)

# ========== ${HOST_NAME}-Specific Targets ==========

# Get host-specific prefix for target names
get_filename_component(HOST_PREFIX ${CMAKE_CURRENT_SOURCE_DIR} NAME)
# Find all .xclbin and .bin files in the source directory
file(GLOB XCLBIN_FILES "${HOST_DIR}/*.xclbin")
file(GLOB BIN_FILES "${HOST_DIR}/*.bin")
# Use a custom command to copy the files using the correct "copy" subcommand
add_custom_command(
  OUTPUT ${HOST_NAME}_copied_files.stamp
  COMMAND ${CMAKE_COMMAND} -E copy ${XCLBIN_FILES} ${CMAKE_CURRENT_BINARY_DIR}
  COMMAND ${CMAKE_COMMAND} -E copy ${BIN_FILES} ${CMAKE_CURRENT_BINARY_DIR}
  COMMAND ${CMAKE_COMMAND} -E touch ${HOST_NAME}_copied_files.stamp
  DEPENDS ${XCLBIN_FILES} ${BIN_FILES}
  COMMENT "Copying bitstream files for ${HOST_NAME}"
)

# Add a custom target to trigger the copy command
add_custom_target(${HOST_NAME}_copy_bitstreams ALL
  DEPENDS ${HOST_NAME}_copied_files.stamp
)

# Add a c
# ${HOST_NAME} executable (unique to this host)
add_custom_target(${HOST_NAME}_host)
add_dependencies(${HOST_NAME}_host npu_common ${HOST_C_TARGET} )

# Main ${HOST_NAME} target - depends on ${HOST_NAME}-specific builds
# Note: shared_kernel dependency is handled at root level
add_custom_target(${HOST_NAME}_all)
add_dependencies(${HOST_NAME}_all  ${HOST_NAME}_host ${HOST_NAME}_copy_bitstreams)

# ========== Clean Target Configuration ==========
# Find all files starting with 'trace' in the build directory
file(GLOB_RECURSE TRACE_FILES "trace*")
file(GLOB_RECURSE LOG_FILES "*.log")
file(GLOB_RECURSE EXE_FILES "*.exe")

# Combine the lists into one
set(EXTRA_CLEAN_FILES
  ${TRACE_FILES}
  ${LOG_FILES}
  ${EXE_FILES}
)
set_directory_properties(PROPERTIES
  ADDITIONAL_MAKE_CLEAN_FILES "${EXTRA_CLEAN_FILES}"
)

# ========== ${HOST_NAME} run target ==========
add_custom_target(${HOST_NAME}_run
  COMMAND ${CMAKE_COMMAND} -E chdir ${CMAKE_CURRENT_BINARY_DIR} ./${HOST_C_TARGET} | tee out.log
)
add_dependencies(${HOST_NAME}_run ${HOST_NAME}_all)

