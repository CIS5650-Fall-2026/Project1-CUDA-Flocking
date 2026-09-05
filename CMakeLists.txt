cmake_minimum_required(VERSION 3.18)
project(cis5650_boids LANGUAGES CUDA CXX)

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

set(CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake" ${CMAKE_MODULE_PATH})

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Enable C++17 for host code
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Set a default build type if none was specified
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    SET(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
    # Set the possible values of build type for cmake-gui
    SET_PROPERTY(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

find_package(OpenGL REQUIRED)

if(UNIX)
    include_directories("${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")
    find_package(glfw3 REQUIRED)
    find_package(GLEW REQUIRED)
    set(GL_LIBRARIES glfw ${GLEW_LIBRARIES} ${OPENGL_LIBRARIES})
else(UNIX)
    set(EXTERNAL "${CMAKE_SOURCE_DIR}/external")

    set(GLFW_ROOT_DIR ${EXTERNAL})
    set(GLFW_USE_STATIC_LIBS ON)
    find_package(GLFW REQUIRED)

    set(GLEW_ROOT_DIR ${EXTERNAL})
    set(GLEW_USE_STATIC_LIBS ON)
    find_package(GLEW REQUIRED)

    add_definitions(${GLEW_DEFINITIONS})
    include_directories(${GLEW_INCLUDE_DIR} ${GLFW_INCLUDE_DIR})
    set(GL_LIBRARIES ${GLEW_LIBRARY} ${GLFW_LIBRARY} ${OPENGL_LIBRARY})
endif(UNIX)

set(GLM_ROOT_DIR "${CMAKE_SOURCE_DIR}/external")
find_package(GLM REQUIRED)
include_directories(${GLM_INCLUDE_DIRS})

find_package(CCCL REQUIRED)
find_package(CUDAToolkit REQUIRED)

set(headers
    src/cudaMat4.hpp
    src/glslUtility.hpp
    src/kernel.h
    src/main.hpp
    src/visualBenchmark.hpp
    src/utilityCore.hpp
    )

set(sources
    src/glslUtility.cpp
    src/kernel.cu
    src/main.cpp
    src/visualBenchmark.cpp
    src/utilityCore.cpp
    )

list(SORT headers)
list(SORT sources)

source_group(Headers FILES ${headers})
source_group(Sources FILES ${sources})

add_executable(${CMAKE_PROJECT_NAME} ${sources} ${headers})
target_link_libraries(${CMAKE_PROJECT_NAME} ${GL_LIBRARIES} CCCL::Thrust)
target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE BOIDS_VIEWER_BUILD_CONFIG="$<CONFIG>")
if(CMAKE_VERSION VERSION_LESS "3.23.0")
    set_target_properties(${CMAKE_PROJECT_NAME} PROPERTIES CUDA_ARCHITECTURES OFF)
elseif(CMAKE_VERSION VERSION_LESS "3.24.0")
    set_target_properties(${CMAKE_PROJECT_NAME} PROPERTIES CUDA_ARCHITECTURES all-major)
else()
    set_target_properties(${CMAKE_PROJECT_NAME} PROPERTIES CUDA_ARCHITECTURES native)
endif()
target_compile_options(${CMAKE_PROJECT_NAME} PRIVATE "$<$<AND:$<CONFIG:Debug,RelWithDebInfo>,$<COMPILE_LANGUAGE:CUDA>>:-G>")
# Optional overrides apply to both executables. Empty values use kernel.cu defaults.
set(BOIDS_BLOCK_SIZE "" CACHE STRING "Override CUDA block size (1-1024; empty uses source default)")
set(BOIDS_GRID_NEIGHBOR_COUNT "" CACHE STRING "Override neighboring cells (8 or 27; empty uses source default)")
set(BOIDS_GRID_LOOPING "0" CACHE STRING "Dynamic distance-based grid search (0 or 1)")
set(BOIDS_GRID_CELL_WIDTH "" CACHE STRING "Dynamic grid cell width (positive number; empty uses twice the rule radius)")
if(NOT "${BOIDS_GRID_LOOPING}" STREQUAL "0" AND NOT "${BOIDS_GRID_LOOPING}" STREQUAL "1")
    message(FATAL_ERROR "BOIDS_GRID_LOOPING must be 0 or 1")
endif()
if(NOT "${BOIDS_GRID_CELL_WIDTH}" STREQUAL "")
    if(NOT "${BOIDS_GRID_LOOPING}" STREQUAL "1")
        message(FATAL_ERROR "BOIDS_GRID_CELL_WIDTH requires BOIDS_GRID_LOOPING=1")
    endif()
    if(NOT BOIDS_GRID_CELL_WIDTH MATCHES "^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$" OR NOT BOIDS_GRID_CELL_WIDTH GREATER 0)
        message(FATAL_ERROR "BOIDS_GRID_CELL_WIDTH must be a positive decimal number")
    endif()
    # Integer-looking widths must remain decimal C++ literals (e.g. 08 -> 08.0).
    if(BOIDS_GRID_CELL_WIDTH MATCHES "^[0-9]+$")
        set(BOIDS_GRID_CELL_WIDTH "${BOIDS_GRID_CELL_WIDTH}.0")
    endif()
endif()
if(NOT "${BOIDS_BLOCK_SIZE}" STREQUAL "")
    if(NOT BOIDS_BLOCK_SIZE MATCHES "^[1-9][0-9]*$" OR BOIDS_BLOCK_SIZE GREATER 1024)
        message(FATAL_ERROR "BOIDS_BLOCK_SIZE must be an integer between 1 and 1024")
    endif()
endif()
if(NOT "${BOIDS_GRID_NEIGHBOR_COUNT}" STREQUAL "" AND
   NOT "${BOIDS_GRID_NEIGHBOR_COUNT}" STREQUAL "8" AND
   NOT "${BOIDS_GRID_NEIGHBOR_COUNT}" STREQUAL "27")
    message(FATAL_ERROR "BOIDS_GRID_NEIGHBOR_COUNT must be 8 or 27")
endif()

set(BOIDS_COHERENT_KERNEL "0" CACHE STRING "Coherent kernel: 0 original global, 1 grouped global, 2 grouped shared")
set(BOIDS_SHARED_TILE_SIZE "32" CACHE STRING "Shared neighbor tile size: 32, 64, or 128")
if(NOT BOIDS_COHERENT_KERNEL MATCHES "^[012]$")
    message(FATAL_ERROR "BOIDS_COHERENT_KERNEL must be 0, 1, or 2")
endif()
if(NOT BOIDS_SHARED_TILE_SIZE MATCHES "^(32|64|128)$")
    message(FATAL_ERROR "BOIDS_SHARED_TILE_SIZE must be 32, 64, or 128")
endif()
if(BOIDS_COHERENT_KERNEL GREATER 0)
    if(NOT "${BOIDS_GRID_LOOPING}" STREQUAL "0" OR NOT "${BOIDS_GRID_NEIGHBOR_COUNT}" STREQUAL "27")
        message(FATAL_ERROR "Grouped Coherent kernels require BOIDS_GRID_LOOPING=0 and BOIDS_GRID_NEIGHBOR_COUNT=27")
    endif()
    if(NOT "${BOIDS_BLOCK_SIZE}" STREQUAL "")
        math(EXPR BOIDS_WARP_REMAINDER "${BOIDS_BLOCK_SIZE} % 32")
        if(NOT BOIDS_WARP_REMAINDER EQUAL 0)
            message(FATAL_ERROR "Grouped Coherent kernels require block size divisible by 32")
        endif()
    endif()
endif()

if(BOIDS_COHERENT_KERNEL EQUAL 2)
    set(BOIDS_EFFECTIVE_BLOCK_SIZE 128)
    if(NOT "${BOIDS_BLOCK_SIZE}" STREQUAL "")
        set(BOIDS_EFFECTIVE_BLOCK_SIZE ${BOIDS_BLOCK_SIZE})
    endif()
    math(EXPR BOIDS_STATIC_SHARED_BYTES "(${BOIDS_EFFECTIVE_BLOCK_SIZE} / 32) * 6 * ${BOIDS_SHARED_TILE_SIZE} * 4")
    if(BOIDS_STATIC_SHARED_BYTES GREATER 49152)
        message(FATAL_ERROR "Shared Coherent kernel exceeds 48 KiB static shared memory; reduce block size or tile size")
    endif()
endif()

# Headless measurement: link the same simulation source, with no viewer/GL library.
add_executable(cis5650_boids_benchmark
    src/benchmark.cpp
    src/kernel.cu
    src/kernel.h
    src/utilityCore.hpp
    src/cudaMat4.hpp
    )
target_link_libraries(cis5650_boids_benchmark PRIVATE CCCL::Thrust CUDA::cudart_static)
get_target_property(BOIDS_CUDA_ARCHITECTURES ${CMAKE_PROJECT_NAME} CUDA_ARCHITECTURES)
set_target_properties(cis5650_boids_benchmark PROPERTIES CUDA_ARCHITECTURES "${BOIDS_CUDA_ARCHITECTURES}" CUDA_RUNTIME_LIBRARY Static)
target_compile_options(cis5650_boids_benchmark PRIVATE "$<$<AND:$<CONFIG:Debug,RelWithDebInfo>,$<COMPILE_LANGUAGE:CUDA>>:-G>")
target_compile_definitions(cis5650_boids_benchmark PRIVATE BOIDS_BENCHMARK_BUILD_CONFIG="$<CONFIG>")

set(BOIDS_COMPILE_SETTINGS BOIDS_BLOCK_SIZE BOIDS_GRID_NEIGHBOR_COUNT BOIDS_GRID_LOOPING BOIDS_GRID_CELL_WIDTH BOIDS_COHERENT_KERNEL BOIDS_SHARED_TILE_SIZE)
foreach(BOIDS_TARGET IN ITEMS ${CMAKE_PROJECT_NAME} cis5650_boids_benchmark)
    foreach(BOIDS_SETTING IN LISTS BOIDS_COMPILE_SETTINGS)
        if(NOT "${${BOIDS_SETTING}}" STREQUAL "")
            target_compile_definitions(${BOIDS_TARGET} PRIVATE ${BOIDS_SETTING}=${${BOIDS_SETTING}})
        endif()
    endforeach()
endforeach()

set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT ${CMAKE_PROJECT_NAME})

add_custom_command(
    TARGET ${CMAKE_PROJECT_NAME}
    PRE_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/shaders
        ${CMAKE_BINARY_DIR}/shaders
    )

# Optional numerical checks compile the actual simulation source in a test TU.
option(BOIDS_BUILD_VALIDATION "Build the numerical grid-search validation executable" OFF)
if(BOIDS_BUILD_VALIDATION)
    add_subdirectory(tests)
endif()
