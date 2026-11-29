set(TARGET llama-ablate-capture)
add_executable(${TARGET} ablate-capture.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (GGML_CUDA)
    find_library(LUCID_CUDA_DRIVER_LIB cuda
        PATHS /usr/local/cuda/lib64/stubs
        NO_DEFAULT_PATH)
    if (LUCID_CUDA_DRIVER_LIB)
        target_link_libraries(${TARGET} PRIVATE ${LUCID_CUDA_DRIVER_LIB})
    endif()
endif()
