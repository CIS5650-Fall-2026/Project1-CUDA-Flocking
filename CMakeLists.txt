cmake_minimum_required(VERSION 3.18)

# CUDA architecture discovery happens while the CUDA language is enabled by
# project(). Pick our default first so CMake cannot silently replace it with a
# compiler default. Explicit cache/preset values win; a toolchain file is also
# left in control of architecture selection.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND
   NOT DEFINED CMAKE_TOOLCHAIN_FILE AND
   "$ENV{CMAKE_TOOLCHAIN_FILE}" STREQUAL "" AND
   "$ENV{CUDAARCHS}" STREQUAL "")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING
            "CUDA architectures (defaults to the build host GPU)")
    else()
        set(CMAKE_CUDA_ARCHITECTURES 60 70 75 80 86 CACHE STRING
            "CUDA architectures (portable fallback for CMake before 3.24)")
    endif()
endif()

project(cis5650_boids LANGUAGES CXX CUDA)

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
        Debug Release RelWithDebInfo MinSizeRel)
endif()

option(BOIDS_BUILD_VIEWER "Build the CUDA/OpenGL viewer" ON)
option(BOIDS_BUILD_TESTS "Build project tests" ON)

find_package(CUDAToolkit REQUIRED)
find_package(CCCL CONFIG REQUIRED)

# Prefer a system GLM package and never add external/include globally: that
# directory also contains bundled legacy GLFW/GLEW headers. All include paths
# below are target scoped, and the selected GLM path is added BEFORE viewer
# dependency paths.
find_package(glm CONFIG QUIET)
if(TARGET glm::glm)
    set(BOIDS_GLM_TARGET glm::glm)
    get_target_property(BOIDS_GLM_INCLUDE_DIR glm::glm INTERFACE_INCLUDE_DIRECTORIES)
    if(NOT BOIDS_GLM_INCLUDE_DIR)
        find_path(BOIDS_GLM_INCLUDE_DIR
            NAMES glm/glm.hpp
            PATHS /usr /usr/local /opt/homebrew /opt/local
            PATH_SUFFIXES include)
    endif()
endif()

if(NOT BOIDS_GLM_TARGET)
    find_path(BOIDS_GLM_INCLUDE_DIR
        NAMES glm/glm.hpp
        PATHS /usr /usr/local /opt/homebrew /opt/local
        PATH_SUFFIXES include
        NO_DEFAULT_PATH)
    if(NOT BOIDS_GLM_INCLUDE_DIR)
        find_path(BOIDS_GLM_INCLUDE_DIR NAMES glm/glm.hpp)
    endif()
    if(BOIDS_GLM_INCLUDE_DIR STREQUAL
       "${CMAKE_CURRENT_SOURCE_DIR}/external/include")
        unset(BOIDS_GLM_INCLUDE_DIR CACHE)
        unset(BOIDS_GLM_INCLUDE_DIR)
    endif()
    if(NOT BOIDS_GLM_INCLUDE_DIR AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/include/glm/glm.hpp")
        # Do not expose external/include: it also contains old GLFW/GLEW
        # headers that can shadow the selected system viewer dependencies.
        set(BOIDS_BUNDLED_GLM_ROOT "${CMAKE_BINARY_DIR}/generated/glm-include")
        file(MAKE_DIRECTORY "${BOIDS_BUNDLED_GLM_ROOT}")
        file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/external/include/glm"
             DESTINATION "${BOIDS_BUNDLED_GLM_ROOT}")
        set(BOIDS_GLM_INCLUDE_DIR "${BOIDS_BUNDLED_GLM_ROOT}")
    endif()
    if(NOT BOIDS_GLM_INCLUDE_DIR)
        message(FATAL_ERROR "GLM was not found. Install a system GLM development package.")
    endif()
    add_library(boids_glm INTERFACE)
    target_include_directories(boids_glm INTERFACE "${BOIDS_GLM_INCLUDE_DIR}")
    set(BOIDS_GLM_TARGET boids_glm)
endif()

if(NOT DEFINED BOIDS_GIT_COMMIT)
    execute_process(
        COMMAND git rev-parse --verify HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE BOIDS_GIT_RESULT
        OUTPUT_VARIABLE BOIDS_DETECTED_GIT_COMMIT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(BOIDS_GIT_RESULT EQUAL 0 AND NOT "${BOIDS_DETECTED_GIT_COMMIT}" STREQUAL "")
        set(BOIDS_GIT_COMMIT "${BOIDS_DETECTED_GIT_COMMIT}")
    else()
        set(BOIDS_GIT_COMMIT "unknown")
    endif()
endif()
string(REPLACE "\"" "'" BOIDS_GIT_COMMIT "${BOIDS_GIT_COMMIT}")

set(BOIDS_COMPILER_VERSION
    "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} / ${CMAKE_CUDA_COMPILER_ID} CUDA ${CMAKE_CUDA_COMPILER_VERSION}")
string(REPLACE "\"" "'" BOIDS_COMPILER_VERSION "${BOIDS_COMPILER_VERSION}")

function(boids_target_common target)
    target_compile_features(${target} PUBLIC cxx_std_17)
    if(BOIDS_GLM_INCLUDE_DIR)
        target_include_directories(${target} BEFORE PUBLIC "${BOIDS_GLM_INCLUDE_DIR}")
    endif()
    target_include_directories(${target} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
endfunction()

add_library(boids_simulation STATIC src/kernel.cu)
boids_target_common(boids_simulation)
target_link_libraries(boids_simulation
    PUBLIC ${BOIDS_GLM_TARGET} CUDA::cudart
    PRIVATE CCCL::Thrust)
target_compile_options(boids_simulation PRIVATE
    "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>"
    "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RelWithDebInfo>>:-lineinfo>")
set_target_properties(boids_simulation PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF)

add_library(boids_options STATIC src/options.cpp)
boids_target_common(boids_options)
target_link_libraries(boids_options PUBLIC ${BOIDS_GLM_TARGET})

add_library(boids_benchmark_support STATIC src/benchmark.cpp)
boids_target_common(boids_benchmark_support)
target_link_libraries(boids_benchmark_support
    PUBLIC boids_options boids_simulation CUDA::cudart)
target_compile_definitions(boids_benchmark_support PRIVATE
    BOIDS_GIT_COMMIT="${BOIDS_GIT_COMMIT}"
    BOIDS_COMPILER_VERSION="${BOIDS_COMPILER_VERSION}")

add_executable(boids_benchmark src/benchmark_main.cpp)
boids_target_common(boids_benchmark)
target_link_libraries(boids_benchmark PRIVATE boids_benchmark_support)

if(BOIDS_BUILD_VIEWER)
    find_package(OpenGL REQUIRED)

    # Prefer imported system targets, with the repository's Windows libraries
    # retained as a practical fallback for the original starter project.
    find_package(glfw3 CONFIG QUIET)
    if(TARGET glfw)
        set(BOIDS_GLFW_TARGET glfw)
    elseif(TARGET glfw3::glfw)
        set(BOIDS_GLFW_TARGET glfw3::glfw)
    else()
        list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
        if(WIN32)
            set(GLFW_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external")
            set(GLFW_USE_STATIC_LIBS ON)
        endif()
        find_package(GLFW REQUIRED)
        add_library(boids_glfw INTERFACE)
        target_include_directories(boids_glfw INTERFACE "${GLFW_INCLUDE_DIRS}")
        target_link_libraries(boids_glfw INTERFACE "${GLFW_LIBRARIES}")
        set(BOIDS_GLFW_TARGET boids_glfw)
    endif()

    find_package(GLEW CONFIG QUIET)
    if(TARGET GLEW::GLEW)
        set(BOIDS_GLEW_TARGET GLEW::GLEW)
    elseif(TARGET GLEW::glew)
        set(BOIDS_GLEW_TARGET GLEW::glew)
    else()
        list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
        if(WIN32)
            set(GLEW_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external")
            set(GLEW_USE_STATIC_LIBS ON)
        endif()
        find_package(GLEW REQUIRED)
        add_library(boids_glew INTERFACE)
        target_include_directories(boids_glew INTERFACE "${GLEW_INCLUDE_DIRS}")
        target_compile_options(boids_glew INTERFACE "${GLEW_DEFINITIONS}")
        target_link_libraries(boids_glew INTERFACE "${GLEW_LIBRARIES}")
        set(BOIDS_GLEW_TARGET boids_glew)
    endif()

    add_executable(cis5650_boids src/main.cpp src/main.hpp)
    boids_target_common(cis5650_boids)
    target_link_libraries(cis5650_boids PRIVATE
        boids_benchmark_support
        ${BOIDS_GLEW_TARGET}
        ${BOIDS_GLFW_TARGET}
        OpenGL::GL
        CUDA::cudart)
    file(TO_CMAKE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/shaders" BOIDS_SHADER_DIR)
    target_compile_definitions(cis5650_boids PRIVATE
        BOIDS_SHADER_DIR="${BOIDS_SHADER_DIR}")
    if(WIN32)
        target_compile_definitions(cis5650_boids PRIVATE NOMINMAX)
    endif()
    set_property(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        PROPERTY VS_STARTUP_PROJECT cis5650_boids)
endif()

if(BOIDS_BUILD_TESTS)
    enable_testing()

    add_executable(boids_cli_tests tests/cli_tests.cpp)
    boids_target_common(boids_cli_tests)
    target_link_libraries(boids_cli_tests PRIVATE boids_options)
    add_test(NAME boids_cli_tests COMMAND boids_cli_tests)

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/simulation_tests.cpp")
        add_executable(boids_tests tests/simulation_tests.cpp)
        boids_target_common(boids_tests)
        target_link_libraries(boids_tests PRIVATE boids_simulation CUDA::cudart)
        add_test(NAME boids_simulation_tests COMMAND boids_tests)
    else()
        message(WARNING
            "tests/simulation_tests.cpp is not present; boids_tests will be registered once it exists")
    endif()
endif()
