# The validation translation unit includes the actual production kernel source
# to inspect its grid buffers and compare all three public stepping functions.
add_executable(cis5650_boids_validation grid_looping_validation.cu)
target_link_libraries(cis5650_boids_validation PRIVATE CCCL::Thrust CUDA::cudart_static)
foreach(BOIDS_SETTING IN LISTS BOIDS_COMPILE_SETTINGS)
    if(NOT "${${BOIDS_SETTING}}" STREQUAL "")
        target_compile_definitions(cis5650_boids_validation PRIVATE
            ${BOIDS_SETTING}=${${BOIDS_SETTING}})
    endif()
endforeach()
set_target_properties(cis5650_boids_validation PROPERTIES
    CUDA_ARCHITECTURES "${BOIDS_CUDA_ARCHITECTURES}"
    CUDA_RUNTIME_LIBRARY Static)
target_compile_options(cis5650_boids_validation PRIVATE
    "$<$<AND:$<CONFIG:Debug,RelWithDebInfo>,$<COMPILE_LANGUAGE:CUDA>>:-G>")
