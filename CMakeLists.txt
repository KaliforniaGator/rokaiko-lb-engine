# Rokaiko LB Engine: LittleBit inference. Metal on Apple Silicon; a portable CPU
# backend on macOS, Linux and Windows (arm64 with NEON, x86-64 with AVX2+FMA, or
# scalar). On Windows, build with clang-cl (both architectures; llama.cpp needs
# it on arm64) or MSVC (x86-64), with the Ninja generator from a VS dev shell.
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
#   ctest --test-dir build --output-on-failure
#
# The core library (lb-engine) needs only nlohmann/json, plus Apple system
# frameworks on macOS. On Linux, LB_BLAS=openblas uses OpenBLAS for prefill;
# the default (builtin) needs nothing. The tools (rokaiko-lb-run, rokaiko-lb-convert) and the ggml cross-check test also
# need llama.cpp/ggml: set LB_LLAMA_DIR to a checkout, or let CMake fetch the
# pinned release. Turn them off with -DLB_BUILD_TOOLS=OFF.
cmake_minimum_required(VERSION 3.24)

# macOS only: elsewhere these must stay unset, because ggml reads
# CMAKE_OSX_ARCHITECTURES to pick its target CPU (an arm64 value on x86-64
# Linux built the ARM kernels as well and broke the link).
if(CMAKE_HOST_APPLE)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "13.0" CACHE STRING "Minimum macOS version")
  set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Target architecture")
endif()

project(rokaiko_lb_engine VERSION 0.1.0 LANGUAGES C CXX)

if(APPLE)
  option(LB_METAL "Build the Metal backend" ON)
  set(LB_BLAS "accelerate" CACHE STRING "Dense GEMM for the CPU backend: accelerate, openblas or builtin")
else()
  set(LB_METAL OFF)
  set(LB_BLAS "builtin" CACHE STRING "Dense GEMM for the CPU backend: openblas or builtin")
endif()
# x86-64: AVX2+FMA kernels (Haswell, 2013, and later). OFF gives the scalar kernels.
option(LB_X86_AVX2 "Use AVX2 and FMA on x86-64" ON)
option(LB_SIMD_SCALAR "Use the scalar CPU kernels even where SIMD is available (testing)" OFF)
# Vulkan GPU backend (LB-9): Windows and Linux GPUs; on macOS through MoltenVK for development.
# Needs glslangValidator (fetched and built if not installed); the Vulkan loader is opened at run time.
option(LB_VULKAN "Build the Vulkan backend" OFF)
# Release downloads: no C++ runtime to install. Linux still uses the system's glibc.
option(LB_STATIC_RUNTIME "Link the C++ runtime into the tools (Windows and Linux)" OFF)
if(LB_STATIC_RUNTIME AND WIN32)
  set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
if(LB_METAL)
  enable_language(OBJC OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LB_BUILD_TOOLS "Build rokaiko-lb-run, rokaiko-lb-convert and the ggml cross-check test (needs llama.cpp)" ON)
option(LB_BUILD_TESTS "Build the unit tests" ON)
set(LB_LLAMA_DIR "" CACHE PATH "Existing llama.cpp checkout (empty: fetch the pinned release)")
# llama.cpp v1.1.0, the release the engine is tested against.
set(LB_LLAMA_COMMIT "171527522610996f5f0acf12334e185156ca8f44")

include(FetchContent)

# --- llama.cpp (tools only) ---
if(LB_BUILD_TOOLS)
  set(BUILD_SHARED_LIBS        OFF CACHE BOOL "" FORCE)
  set(GGML_METAL               ${LB_METAL} CACHE BOOL "" FORCE)
  set(GGML_METAL_EMBED_LIBRARY ${LB_METAL} CACHE BOOL "" FORCE)
  set(GGML_NATIVE              OFF CACHE BOOL "" FORCE)
  set(GGML_BLAS                OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP              OFF CACHE BOOL "" FORCE)
  set(GGML_CCACHE              OFF CACHE BOOL "" FORCE)
  set(LLAMA_OPENSSL            OFF CACHE BOOL "" FORCE)
  set(LLAMA_CURL               OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TESTS        OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TOOLS        OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_EXAMPLES     OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_SERVER       OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_APP          OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_UI           OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_COMMON       OFF CACHE BOOL "" FORCE)
  if(LB_LLAMA_DIR)
    add_subdirectory("${LB_LLAMA_DIR}" llama.cpp EXCLUDE_FROM_ALL)
  else()
    FetchContent_Declare(llama_cpp
      GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
      GIT_TAG        ${LB_LLAMA_COMMIT}
      GIT_SHALLOW    FALSE
      EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(llama_cpp)
  endif()
endif()

# --- nlohmann/json (header only) ---
if(NOT TARGET vendor::nlohmann)
  FetchContent_Declare(nlohmann_json
    URL      https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
    EXCLUDE_FROM_ALL)
  FetchContent_MakeAvailable(nlohmann_json)
  add_library(vendor::nlohmann ALIAS nlohmann_json)
endif()

# --- the engine ---
find_package(Threads REQUIRED)
add_library(lb-engine STATIC
  src/lb_platform.cpp src/lb_safetensors.cpp src/lb_sha256.cpp src/lb_gguf.cpp src/lb_kernels.cpp src/lb_quant.cpp
  src/lb_model.cpp)
target_include_directories(lb-engine PUBLIC src)
if(MSVC)  # cl and clang-cl
  # Sources are UTF-8; the CRT's "use the _s functions" warnings are noise here.
  target_compile_options(lb-engine PUBLIC /utf-8)
  target_compile_definitions(lb-engine PUBLIC _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(lb-engine PRIVATE -O3)
endif()
target_link_libraries(lb-engine PUBLIC vendor::nlohmann Threads::Threads)
# The target CPU: on macOS the architecture being built for, not the host's.
set(LB_TARGET_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
  set(LB_TARGET_ARCH "${CMAKE_OSX_ARCHITECTURES}")
endif()
if(LB_TARGET_ARCH MATCHES ";")
  message(FATAL_ERROR "Build one architecture at a time (CMAKE_OSX_ARCHITECTURES=${LB_TARGET_ARCH})")
endif()
if(LB_TARGET_ARCH MATCHES "x86_64|AMD64|amd64" AND LB_X86_AVX2 AND NOT LB_SIMD_SCALAR)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    target_compile_options(lb-engine PRIVATE /arch:AVX2)  # includes FMA
  elseif(MSVC)  # clang-cl
    target_compile_options(lb-engine PRIVATE /clang:-mavx2 /clang:-mfma)
  else()
    target_compile_options(lb-engine PRIVATE -mavx2 -mfma)
  endif()
endif()
if(LB_SIMD_SCALAR)
  target_compile_definitions(lb-engine PRIVATE LB_SIMD_SCALAR=1)
endif()

if(LB_BLAS STREQUAL "accelerate")
  if(NOT APPLE)
    message(FATAL_ERROR "LB_BLAS=accelerate needs macOS")
  endif()
  target_link_libraries(lb-engine PUBLIC "-framework Accelerate")
elseif(LB_BLAS STREQUAL "openblas")
  set(BLA_VENDOR OpenBLAS)
  find_package(BLAS REQUIRED)
  find_path(LB_CBLAS_INCLUDE cblas.h PATH_SUFFIXES openblas REQUIRED)
  target_include_directories(lb-engine PRIVATE "${LB_CBLAS_INCLUDE}")
  target_compile_definitions(lb-engine PRIVATE LB_BLAS_CBLAS=1)
  target_link_libraries(lb-engine PUBLIC BLAS::BLAS)
elseif(LB_BLAS STREQUAL "builtin")
  target_compile_definitions(lb-engine PRIVATE LB_BLAS_BUILTIN=1)
else()
  message(FATAL_ERROR "LB_BLAS must be accelerate, openblas or builtin")
endif()

if(LB_METAL)
  # The Metal kernels are compiled at load time from source embedded in the
  # library, so the build needs no Metal toolchain and ships no loose .metal files.
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/lb_kernels.metal" LB_METAL_SRC)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/lb_kernels_tensor.metal" LB_METAL_TENSOR_SRC)
  configure_file(src/lb_metal_source.h.in "${CMAKE_CURRENT_BINARY_DIR}/lb_gen/lb_metal_source.h" @ONLY)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               src/lb_kernels.metal src/lb_kernels_tensor.metal)
  target_sources(lb-engine PRIVATE src/lb_metal.mm)
  target_include_directories(lb-engine PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/lb_gen")
  set_source_files_properties(src/lb_metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
  target_compile_definitions(lb-engine PUBLIC LB_HAVE_METAL=1)
  target_link_libraries(lb-engine PUBLIC "-framework Metal" "-framework Foundation")
endif()

if(LB_VULKAN)
  # Vulkan headers: installed ones, else the pinned Khronos release.
  find_path(LB_VULKAN_INCLUDE vulkan/vulkan.h)
  if(NOT LB_VULKAN_INCLUDE)
    FetchContent_Declare(vulkan_headers
      GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
      GIT_TAG        27673755cc88467e5d201001df7152475275a97f  # v1.4.371
      EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(vulkan_headers)
    set(LB_VULKAN_INCLUDE "${vulkan_headers_SOURCE_DIR}/include")
  endif()
  # Shader compiler: an installed glslangValidator, else glslang built from the pinned release.
  find_program(LB_GLSLANG glslangValidator)
  if(LB_GLSLANG)
    set(LB_GLSLANG_CMD "${LB_GLSLANG}")
    set(LB_GLSLANG_DEP "")
  else()
    set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
    set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
    set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(ENABLE_GLSLANG_BINARIES ON CACHE BOOL "" FORCE)
    set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
    set(ENABLE_HLSL OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(glslang
      GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git
      GIT_TAG        d1af4663be4afac702c852479b233a93272165b9  # 16.7.0
      EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(glslang)
    set(LB_GLSLANG_CMD "$<TARGET_FILE:glslang-standalone>")
    set(LB_GLSLANG_DEP glslang-standalone)
  endif()

  # Each kernel variant becomes a SPIR-V array in a generated header (lbvk_<name>),
  # listed in lb_vk_shaders.h as kLbVkShaders.
  set(LB_VK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/vk")
  set(LB_VK_GEN "${CMAKE_CURRENT_BINARY_DIR}/lb_gen")
  set(LB_VK_INCLUDES "${LB_VK_DIR}/common.glsl" "${LB_VK_DIR}/quant.glsl" "${LB_VK_DIR}/reduce.glsl")
  # name[:source:-DA=1,-DB=2]
  set(LB_VK_VARIANTS rms swiglu rope attn attn_prefill attn_split attn_merge
      "stage1_mm:binmm:-DSTAGE=1" "stage2_mm:binmm:-DSTAGE=2"
      "stage1_cm:binmm_cm:-DSTAGE=1" "stage2_cm:binmm_cm:-DSTAGE=2"  # *_cm: only where the device has them
      "stage1_cme:binmm_cm:-DSTAGE=1,-DCM_EMULATE=1" "stage2_cme:binmm_cm:-DSTAGE=2,-DCM_EMULATE=1")  # tests
  foreach(nt 1 4 8)
    list(APPEND LB_VK_VARIANTS "stage1_${nt}:binmv:-DSTAGE=1,-DNT=${nt}u" "stage2_${nt}:binmv:-DSTAGE=2,-DNT=${nt}u"
         "glu_${nt}:binmv:-DSTAGE=3,-DNT=${nt}u")
  endforeach()
  foreach(t 0 1 2 3)
    list(APPEND LB_VK_VARIANTS "embed_${t}:embed:-DWTYPE=${t}" "wmat_${t}_1:wmat:-DWTYPE=${t},-DNT=1u"
                               "wmat_${t}_8:wmat:-DWTYPE=${t},-DNT=8u" "wmm_${t}:wmm:-DWTYPE=${t}")
  endforeach()
  set(LB_VK_HEADERS "")
  set(LB_VK_TABLE "")
  set(LB_VK_INCLUDE_LINES "")
  foreach(v ${LB_VK_VARIANTS})
    string(REPLACE ":" ";" parts "${v}")
    list(LENGTH parts np)
    list(GET parts 0 name)
    set(src "${name}")
    set(defs "")
    if(np GREATER 1)
      list(GET parts 1 src)
      list(GET parts 2 defs)
      string(REPLACE "," ";" defs "${defs}")
    endif()
    set(out "${LB_VK_GEN}/lbvk_${name}.h")
    add_custom_command(OUTPUT "${out}"
      COMMAND ${LB_GLSLANG_CMD} -V --target-env vulkan1.2 ${defs} --vn lbvk_${name} -o "${out}" "${LB_VK_DIR}/${src}.comp"
      DEPENDS "${LB_VK_DIR}/${src}.comp" ${LB_VK_INCLUDES} ${LB_GLSLANG_DEP}
      COMMENT "SPIR-V ${name}" VERBATIM)
    list(APPEND LB_VK_HEADERS "${out}")
    string(APPEND LB_VK_INCLUDE_LINES "#include \"lbvk_${name}.h\"\n")
    string(APPEND LB_VK_TABLE "    {\"${name}\", lbvk_${name}, sizeof(lbvk_${name})},\n")
  endforeach()
  file(GENERATE OUTPUT "${LB_VK_GEN}/lb_vk_shaders.h" CONTENT
"// Generated by CMake from src/vk/*.comp.
#pragma once
#include <cstddef>
#include <cstdint>
${LB_VK_INCLUDE_LINES}
struct LbVkShader {
    const char *     name;
    const uint32_t * code;
    size_t           bytes;
};
static const LbVkShader kLbVkShaders[] = {
${LB_VK_TABLE}};
")
  target_sources(lb-engine PRIVATE src/lb_vulkan.cpp ${LB_VK_HEADERS})
  target_include_directories(lb-engine PRIVATE "${LB_VK_GEN}" "${LB_VULKAN_INCLUDE}")
  target_compile_definitions(lb-engine PUBLIC LB_HAVE_VULKAN=1)
  target_link_libraries(lb-engine PUBLIC ${CMAKE_DL_LIBS})
endif()

if(LB_BUILD_TOOLS)
  add_executable(rokaiko-lb-run tools/lb_run.cpp)
  target_link_libraries(rokaiko-lb-run PRIVATE lb-engine llama)

  add_executable(rokaiko-lb-convert tools/lb_convert.cpp)
  target_link_libraries(rokaiko-lb-convert PRIVATE lb-engine ggml)
  if(WIN32)
    target_sources(rokaiko-lb-run PRIVATE tools/utf8.manifest)
    target_sources(rokaiko-lb-convert PRIVATE tools/utf8.manifest)
    target_link_libraries(rokaiko-lb-run PRIVATE psapi)
  endif()
  foreach(tool rokaiko-lb-run rokaiko-lb-convert)
    target_compile_definitions(${tool} PRIVATE LB_VERSION="${PROJECT_VERSION}")
    if(LB_STATIC_RUNTIME AND NOT WIN32 AND NOT APPLE)
      target_link_options(${tool} PRIVATE -static-libstdc++ -static-libgcc)
    endif()
  endforeach()

  # The release download: cmake --install build --component lb-tools --prefix DIR
  install(TARGETS rokaiko-lb-run rokaiko-lb-convert RUNTIME DESTINATION . COMPONENT lb-tools)
  install(FILES LICENSE NOTICE packaging/THIRD-PARTY-NOTICES.txt DESTINATION . COMPONENT lb-tools)
  install(FILES packaging/README.txt DESTINATION . COMPONENT lb-tools)
endif()

if(LB_BUILD_TESTS)
  enable_testing()
  add_executable(lb-gguf-test tests/lb_gguf_test.cpp)
  target_link_libraries(lb-gguf-test PRIVATE lb-engine)
  add_test(NAME lb_gguf COMMAND lb-gguf-test)

  add_executable(lb-kernels-test tests/lb_kernels_test.cpp)
  target_link_libraries(lb-kernels-test PRIVATE lb-engine)
  add_test(NAME lb_kernels COMMAND lb-kernels-test)

  if(LB_VULKAN)
    add_executable(lb-vulkan-test tests/lb_vulkan_test.cpp)
    target_link_libraries(lb-vulkan-test PRIVATE lb-engine)
    add_test(NAME lb_vulkan_kernels COMMAND lb-vulkan-test)
  endif()

  if(LB_METAL)
    add_executable(lb-metal-test tests/lb_metal_test.cpp)
    target_link_libraries(lb-metal-test PRIVATE lb-engine)
    add_test(NAME lb_metal_kernels COMMAND lb-metal-test)
  endif()

  if(LB_BUILD_TOOLS)
    add_executable(lb-quant-test tests/lb_quant_test.cpp)
    target_link_libraries(lb-quant-test PRIVATE lb-engine ggml)
    add_test(NAME lb_quant COMMAND lb-quant-test)
  endif()

  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(NAME lbfmt_python COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_lbfmt.py")
endif()
