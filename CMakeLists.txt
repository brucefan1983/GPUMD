cmake_minimum_required(VERSION 3.24)

set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA compute capability (e.g. native, 75, 80, 90)")
project(GPUMD LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# MSVC host compiler flags: /utf-8 for Unicode source, /Zc:preprocessor for standards-conforming preprocessor.
if(MSVC)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler /utf-8 -Xcompiler /Zc:preprocessor")
endif()

# --- gpumd ---
file(GLOB GPUMD_SOURCES
    src/main_gpumd/*.cu
    src/multigpu/*.cu
    src/minimize/*.cu
    src/phonon/*.cu
    src/integrate/*.cu
    src/integrate/*/*.cu
    src/mc/*.cu
    src/force/*.cu
    src/force/*/*.cu
    src/measure/*.cu
    src/measure/*/*.cu
    src/model/*.cu
    src/utilities/*.cu
    src/utilities/*/*.cu)
add_executable(gpumd ${GPUMD_SOURCES})
target_include_directories(gpumd PRIVATE src)
target_link_libraries(gpumd PRIVATE CUDA::cublas CUDA::cusolver CUDA::cufft Threads::Threads)

# --- nep ---
file(GLOB NEP_SOURCES
    src/main_nep/*.cu
    src/main_nep/*/*.cu
    src/utilities/*.cu
    src/utilities/*/*.cu)
add_executable(nep ${NEP_SOURCES})
target_include_directories(nep PRIVATE src)
target_link_libraries(nep PRIVATE CUDA::cublas CUDA::cusolver CUDA::cufft)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.5")
        # CMake 3.24 does not provide the NVRTC static imported targets.
        # Find archives in the selected toolkit, not another CUDA installation.
        find_library(NEP_NVRTC_STATIC NAMES nvrtc_static
            HINTS "${CUDAToolkit_LIBRARY_DIR}" "${CUDAToolkit_TARGET_DIR}/lib"
            NO_DEFAULT_PATH REQUIRED NO_CACHE)
        find_library(NEP_NVRTC_BUILTINS_STATIC NAMES nvrtc-builtins_static
            HINTS "${CUDAToolkit_LIBRARY_DIR}" "${CUDAToolkit_TARGET_DIR}/lib"
            NO_DEFAULT_PATH REQUIRED NO_CACHE)
        find_library(NEP_NVPTXCOMPILER_STATIC NAMES nvptxcompiler_static
            HINTS "${CUDAToolkit_LIBRARY_DIR}" "${CUDAToolkit_TARGET_DIR}/lib"
            NO_DEFAULT_PATH REQUIRED NO_CACHE)
        target_link_libraries(nep PRIVATE
            "${NEP_NVRTC_STATIC}" "${NEP_NVRTC_BUILTINS_STATIC}" "${NEP_NVPTXCOMPILER_STATIC}"
            CUDA::cuda_driver Threads::Threads ${CMAKE_DL_LIBS} rt)

        add_executable(nep_jit_embed EXCLUDE_FROM_ALL src/main_nep/common/embed_nep_jit.cpp)
        set(NEP_JIT_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/src/main_nep/common/nep_jit_sources.txt")
        set(NEP_JIT_HEADER "${CMAKE_CURRENT_BINARY_DIR}/nep_jit_sources_generated.cuh")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${NEP_JIT_MANIFEST}")
        file(STRINGS "${NEP_JIT_MANIFEST}" NEP_JIT_FILES)
        list(TRANSFORM NEP_JIT_FILES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/src/")
        add_custom_command(OUTPUT "${NEP_JIT_HEADER}"
            COMMAND $<TARGET_FILE:nep_jit_embed> "${CMAKE_CURRENT_SOURCE_DIR}/src"
                "${NEP_JIT_MANIFEST}" "${NEP_JIT_HEADER}"
            DEPENDS nep_jit_embed "${NEP_JIT_MANIFEST}" ${NEP_JIT_FILES}
            VERBATIM)
        target_sources(nep PRIVATE "${NEP_JIT_HEADER}")
        target_include_directories(nep BEFORE PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
endif()

# --- nesk ---
file(GLOB NESK_SOURCES src/main_nesk/*.cu)
add_executable(nesk ${NESK_SOURCES}
    src/utilities/error.cu
    src/utilities/main_common.cu)
target_include_directories(nesk PRIVATE src)
target_link_libraries(nesk PRIVATE CUDA::cublas CUDA::cusolver)

# --- gnep (optional, build with: cmake --build . --target gnep) ---
file(GLOB GNEP_SOURCES
    src/main_gnep/*.cu
    src/utilities/*.cu
    src/utilities/*/*.cu)
add_executable(gnep EXCLUDE_FROM_ALL ${GNEP_SOURCES})
target_include_directories(gnep PRIVATE src)
target_link_libraries(gnep PRIVATE CUDA::cublas CUDA::cusolver CUDA::cufft Threads::Threads)
option(GNEP_TEST_DIAGNOSTICS "Export deterministic GNEP training diagnostics" OFF)
if(GNEP_TEST_DIAGNOSTICS)
    target_compile_definitions(gnep PRIVATE GNEP_TEST_DIAGNOSTICS)
endif()
option(GNEP_TEST_FIXED_SCALER "Keep the GNEP descriptor scaler fixed for gradient tests" OFF)
if(GNEP_TEST_FIXED_SCALER)
    target_compile_definitions(gnep PRIVATE USE_FIXED_SCALER)
endif()


# --- NNAP support (enable with -D PKG_NNAP=yes) ---
option(PKG_NNAP "Enable NNAP support" OFF)
if(PKG_NNAP)
    find_package(JNI REQUIRED)
    target_include_directories(gpumd PRIVATE ${JNI_INCLUDE_DIRS})
    target_link_libraries(gpumd PRIVATE ${JNI_LIBRARIES})
    target_compile_definitions(gpumd PRIVATE USE_NNAP)
    
    # delay load jvm.dll on windows
    if(WIN32 AND MSVC)
        target_link_libraries(gpumd PRIVATE delayimp)
        target_link_options(gpumd PRIVATE "/DELAYLOAD:jvm.dll")
        string(REPLACE "\\" "/" JSE_JVM_LIB_PATH_DEF "$ENV{JVM_LIB_PATH}")
        add_definitions(-DJVM_LIB_PATH="${JSE_JVM_LIB_PATH_DEF}")
    endif()

    string(REPLACE "\\" "/" JSE_JAR_PATH_DEF "$ENV{JSE_JAR_PATH}")
    target_compile_definitions(gpumd PRIVATE JVM_CLASS_PATH="-Djava.class.path=${JSE_JAR_PATH_DEF}")
endif()
