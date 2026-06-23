cmake_minimum_required(VERSION 3.13)
project(Template_Project)

# Set default build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ========== Shared Configuration ==========
# These should be consistent across all hosts
set(DEVICE "npu2" CACHE STRING "Device target: npu1 or npu2")
set(TRACE_SIZE "0" CACHE STRING "Trace size parameter")
set(ENABLE_CHESSCC ON CACHE BOOL "Enable CHESSCC compiler (slow)")
set(HOME_DIR "${CMAKE_CURRENT_SOURCE_DIR}" CACHE PATH "Project home directory")

# ========== Host Configuration ==========
# User can specify which hosts to build (e.g., -DENABLED_HOSTS="host1;host3")
set(ENABLED_HOSTS "host1;host2;host10;host11;hostMXFP4Dequant;hostMVM_MXFP4_RUNTIME;host14;hostGPTOSSDecode;hostReadShimtileBufferVirtualAddress;hostGPTOSSPrefillHelp;hostQwen3VLPrefillHelp" CACHE STRING "List of hosts to build (semicolon separated)")

# ========== Shared Kernel Build ==========
# Build kernel once at root level to be shared by all hosts
set(KERNEL_DIR "${HOME_DIR}/kernel")
set(KERNEL_O_DIR "${CMAKE_BINARY_DIR}/kernel")

# Recursively collect all .cc and .h files in kernel and its subdirectories
file(GLOB_RECURSE KERNEL_SRCS "${KERNEL_DIR}/*.cc")
file(GLOB_RECURSE KERNEL_HEADERS "${KERNEL_DIR}/*.h")
include(${HOME_DIR}/makefiles/common.cmake)
include(${HOME_DIR}/makefiles/kernel.cmake)

# Build common library once at root level to be shared by all hosts
add_subdirectory(${HOME_DIR}/common ${CMAKE_BINARY_DIR}/common)

# Add safetensors-cpp library once at root level to be shared by all hosts
# Enable C++ exceptions for safetensors-cpp to be compatible with existing code
set(SAFETENSORS_CPP_CXX_EXCEPTIONS ON)
add_subdirectory(${CMAKE_SOURCE_DIR}/../SubModules/safetensors-cpp ${CMAKE_BINARY_DIR}/safetensors-cpp)

# Add GGML library once at root level to be shared by all hosts
add_subdirectory(${CMAKE_SOURCE_DIR}/../SubModules/ggml ${CMAKE_BINARY_DIR}/ggml)

# Add gemma3_common library once at root level to be shared by all hosts
add_subdirectory(${CMAKE_SOURCE_DIR}/../cpp_code/ggml_to_tensor ${CMAKE_BINARY_DIR}/gemma3_common)

# Create shared kernel target
add_custom_target(shared_kernel DEPENDS ${KERNEL_OBJS}
    COMMENT "Building shared kernel objects"
)

# ========== Dynamic Host Project Targets ==========

set(HOST_BUILD_TARGETS "")
set(HOST_RUN_TARGETS "")


foreach(HOST_NAME ${ENABLED_HOSTS})
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${HOST_NAME})
        message(STATUS "Configuring host: ${HOST_NAME}")
        
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${HOST_NAME}/CMakeLists.txt)
            # Host has CMakeLists.txt - add as subdirectory
            add_subdirectory(${HOST_NAME})
            
            # The subdirectory will create targets like host1_run, host1_all, etc.
            # We can't add dependencies to targets defined in subdirectories
            # from the parent, so the host CMakeLists.txt should handle this
            
            # Create convenient aliases at root level
            add_custom_target(${HOST_NAME}
            DEPENDS ${HOST_NAME}_all shared_kernel
            COMMENT "Building ${HOST_NAME} project with shared kernel"
            )
            
            add_custom_target(run_${HOST_NAME}
            DEPENDS ${HOST_NAME}_run shared_kernel
            COMMENT "Running ${HOST_NAME} project with shared kernel"
            )
            
        else()
            message(WARNING "Host ${HOST_NAME} does not have CMakeLists.txt, skipping...")
        endif()
        
        # Collect targets for convenience targets
        list(APPEND HOST_BUILD_TARGETS ${HOST_NAME})
        list(APPEND HOST_RUN_TARGETS run_${HOST_NAME})

        
    else()
        message(WARNING "Host directory ${HOST_NAME} does not exist, skipping...")
    endif()
endforeach()

# ========== Convenience Targets ==========

# Build all enabled projects (similar to 'make all')
add_custom_target(all_hosts
    DEPENDS ${HOST_BUILD_TARGETS} shared_kernel
    COMMENT "Building all enabled host projects: ${ENABLED_HOSTS}"
)

# Run all enabled projects
add_custom_target(run_all
    DEPENDS ${HOST_RUN_TARGETS}
    COMMENT "Running all enabled host projects: ${ENABLED_HOSTS}"
)

# Clean all enabled projects
add_custom_target(clean_all
    COMMENT "Cleaning all enabled host projects: ${ENABLED_HOSTS}"
)
foreach(HOST_NAME ${ENABLED_HOSTS})
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${HOST_NAME})
        add_custom_target(clean_${HOST_NAME}
            COMMAND ${CMAKE_COMMAND} -E remove_directory ${CMAKE_BINARY_DIR}/${HOST_NAME}
            COMMAND ${CMAKE_COMMAND} -E echo "Cleaned ${HOST_NAME} build directory"
            COMMENT "Cleaning ${HOST_NAME} project"
        )
        add_dependencies(clean_all clean_${HOST_NAME})
    endif()
endforeach()

add_custom_target(clean_shared_kernel
    COMMAND ${CMAKE_COMMAND} -E remove_directory ${CMAKE_BINARY_DIR}/kernel
    COMMAND ${CMAKE_COMMAND} -E echo "Cleaned shared kernel objects"
    COMMENT "Cleaning shared kernel objects"
)
add_dependencies(clean_all clean_shared_kernel)

add_custom_target(clean_common
    COMMAND ${CMAKE_COMMAND} -E remove_directory ${CMAKE_BINARY_DIR}/common
    COMMAND ${CMAKE_COMMAND} -E echo "Cleaned common library objects"
    COMMENT "Cleaning common library objects"
)
add_dependencies(clean_all clean_common)


# Default target
add_custom_target(default_target ALL
    DEPENDS all_hosts
    COMMENT "Default build target"
)

# ========== Status Information ==========
message(STATUS "Template Project Configuration:")
message(STATUS "  Device: ${DEVICE}")
message(STATUS "  Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  Binary Dir: ${CMAKE_BINARY_DIR}")
message(STATUS "  Enabled Hosts: ${ENABLED_HOSTS}")
message(STATUS "  Shared kernel will be built in: ${CMAKE_BINARY_DIR}/kernel")
message(STATUS "  gemma3_common library will be built as shared component")
message(STATUS "")
message(STATUS "Host Configuration:")
foreach(HOST_NAME ${ENABLED_HOSTS})
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${HOST_NAME})
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${HOST_NAME}/CMakeLists.txt)
            message(STATUS "  ${HOST_NAME}: CMake project (outputs in ${CMAKE_BINARY_DIR}/${HOST_NAME}/)")
        else()
            message(STATUS "  ${HOST_NAME}: Makefile project (outputs in ${HOST_NAME}/ directory)")
        endif()
    else()
        message(STATUS "  ${HOST_NAME}: MISSING DIRECTORY")
    endif()
endforeach()
message(STATUS "")
message(STATUS "Available targets:")
message(STATUS "  shared_kernel - Build shared kernel objects")
foreach(HOST_NAME ${ENABLED_HOSTS})
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${HOST_NAME})
        message(STATUS "  ${HOST_NAME} - Build ${HOST_NAME} with shared kernel")
        message(STATUS "  run_${HOST_NAME} - Run ${HOST_NAME} project")
        message(STATUS "  ${HOST_NAME}_all, ${HOST_NAME}_run - Direct host targets")
        message(STATUS "  clean_${HOST_NAME} - Clean ${HOST_NAME} build directory")
    endif()
endforeach()
message(STATUS "  all_hosts - Build all enabled projects")
message(STATUS "  run_all - Run all enabled projects")
message(STATUS "  clean_all - Clean all projects (hosts + shared components)")
message(STATUS "  clean_shared_kernel - Clean shared kernel objects only")
message(STATUS "  clean_common - Clean common library objects only")
message(STATUS "")
message(STATUS "To customize hosts: cmake -DENABLED_HOSTS=\"host1;host3\" ..") 