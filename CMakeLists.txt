cmake_minimum_required(VERSION 3.24)
project(sonic LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(SONIC_CUDA_FLAGS
    --use_fast_math
    --expt-relaxed-constexpr
    --expt-extended-lambda
    -lineinfo
)

if(MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/O2;/W3;/EHsc;/bigobj;/utf-8;/DNOMINMAX;/DWIN32_LEAN_AND_MEAN>")
    list(APPEND SONIC_CUDA_FLAGS -Xcompiler=/O2,/EHsc,/utf-8,/DNOMINMAX,/DWIN32_LEAN_AND_MEAN)
else()
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-march=native>")
    list(APPEND SONIC_CUDA_FLAGS -O3 -Xcompiler=-O3,-fPIC)
endif()

# Core inference library sources (populated by engine workers)
file(GLOB SONIC_ENGINE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/*.cu"
)

if(SONIC_ENGINE_SOURCES)
    add_library(sonic_core STATIC ${SONIC_ENGINE_SOURCES})
    target_include_directories(sonic_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/engine/include")
    target_compile_options(sonic_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SONIC_CUDA_FLAGS}>)
    target_link_libraries(sonic_core PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt Threads::Threads)
    if(WIN32)
        target_link_libraries(sonic_core PUBLIC ws2_32 windowscodecs ole32)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/cli/sonic_server.cpp")
        add_executable(sonic-server engine/cli/sonic_server.cpp)
        target_link_libraries(sonic-server PRIVATE sonic_core)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/cli/sonic_cli.cpp")
        add_executable(sonic-cli engine/cli/sonic_cli.cpp)
        target_link_libraries(sonic-cli PRIVATE sonic_core)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/cli/sonic_bench.cpp")
        add_executable(sonic-bench engine/cli/sonic_bench.cpp)
        target_link_libraries(sonic-bench PRIVATE sonic_core)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/cli/sonic_convert.cpp")
        add_executable(sonic-convert engine/cli/sonic_convert.cpp)
        target_link_libraries(sonic-convert PRIVATE sonic_core)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/cli/sonic_eagle_train.cpp")
        add_executable(sonic-eagle-train engine/cli/sonic_eagle_train.cpp)
        target_link_libraries(sonic-eagle-train PRIVATE sonic_core)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/test_engine.cu")
        enable_testing()
        add_executable(sonic_tests engine/tests/test_engine.cu)
        target_compile_options(sonic_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SONIC_CUDA_FLAGS}>)
        target_link_libraries(sonic_tests PRIVATE sonic_core)
        add_test(NAME sonic_tests COMMAND sonic_tests)
    endif()
endif()
