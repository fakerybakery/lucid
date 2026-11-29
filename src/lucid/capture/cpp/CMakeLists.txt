set(TARGET llama-ablate-capture)
add_executable(${TARGET} ablate-capture.cpp)
install(TARGETS ${TARGET} RUNTIME)
# Current llama.cpp exposes the CLI helpers (arg.h/common.h, common_* symbols)
# through the llama-common target, not the old `common` target.
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# The transitive libggml-cuda.so has unresolved CUDA driver API imports; the
# driver stubs provide them at executable link time.
if (GGML_CUDA)
    find_library(HERETIC_CUDA_DRIVER_LIB cuda
        PATHS /usr/local/cuda/lib64/stubs
        NO_DEFAULT_PATH)
    if (HERETIC_CUDA_DRIVER_LIB)
        target_link_libraries(${TARGET} PRIVATE ${HERETIC_CUDA_DRIVER_LIB})
    endif()
endif()
