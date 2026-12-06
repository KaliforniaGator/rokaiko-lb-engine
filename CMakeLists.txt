# Rokaiko LB Engine: LittleBit inference on Apple Silicon (CPU reference + Metal).
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
#   ctest --test-dir build --output-on-failure
#
# The core library (lb-engine) needs only nlohmann/json and Apple system
# frameworks. The tools (rokaiko-lb-run, rokaiko-lb-convert) and the ggml cross-check test also
# need llama.cpp/ggml: set LB_LLAMA_DIR to a checkout, or let CMake fetch the
# pinned release. Turn them off with -DLB_BUILD_TOOLS=OFF.
cmake_minimum_required(VERSION 3.24)

set(CMAKE_OSX_DEPLOYMENT_TARGET "13.0" CACHE STRING "Minimum macOS version")
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Target architecture")

project(rokaiko_lb_engine VERSION 0.1.0 LANGUAGES C CXX OBJC OBJCXX)

if(NOT APPLE)
  message(FATAL_ERROR "The LB Engine needs macOS on Apple Silicon (Metal, Accelerate).")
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
  set(GGML_METAL               ON  CACHE BOOL "" FORCE)
  set(GGML_METAL_EMBED_LIBRARY ON  CACHE BOOL "" FORCE)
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
# The Metal kernels are compiled at load time from source embedded in the
# library, so the build needs no Metal toolchain and ships no loose .metal files.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/lb_kernels.metal" LB_METAL_SRC)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/lb_kernels_tensor.metal" LB_METAL_TENSOR_SRC)
configure_file(src/lb_metal_source.h.in "${CMAKE_CURRENT_BINARY_DIR}/lb_gen/lb_metal_source.h" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             src/lb_kernels.metal src/lb_kernels_tensor.metal)

add_library(lb-engine STATIC
  src/lb_safetensors.cpp src/lb_gguf.cpp src/lb_kernels.cpp src/lb_quant.cpp
  src/lb_model.cpp src/lb_metal.mm)
target_include_directories(lb-engine PUBLIC src PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/lb_gen")
target_compile_options(lb-engine PRIVATE -O3)
set_source_files_properties(src/lb_metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_link_libraries(lb-engine PUBLIC vendor::nlohmann
  "-framework Accelerate" "-framework Metal" "-framework Foundation")

if(LB_BUILD_TOOLS)
  add_executable(rokaiko-lb-run tools/lb_run.cpp)
  target_link_libraries(rokaiko-lb-run PRIVATE lb-engine llama)

  add_executable(rokaiko-lb-convert tools/lb_convert.cpp)
  target_link_libraries(rokaiko-lb-convert PRIVATE lb-engine ggml)
endif()

if(LB_BUILD_TESTS)
  enable_testing()
  add_executable(lb-gguf-test tests/lb_gguf_test.cpp)
  target_link_libraries(lb-gguf-test PRIVATE lb-engine)
  add_test(NAME lb_gguf COMMAND lb-gguf-test)

  add_executable(lb-kernels-test tests/lb_kernels_test.cpp)
  target_link_libraries(lb-kernels-test PRIVATE lb-engine)
  add_test(NAME lb_kernels COMMAND lb-kernels-test)

  add_executable(lb-metal-test tests/lb_metal_test.cpp)
  target_link_libraries(lb-metal-test PRIVATE lb-engine)
  add_test(NAME lb_metal_kernels COMMAND lb-metal-test)

  if(LB_BUILD_TOOLS)
    add_executable(lb-quant-test tests/lb_quant_test.cpp)
    target_link_libraries(lb-quant-test PRIVATE lb-engine ggml)
    add_test(NAME lb_quant COMMAND lb-quant-test)
  endif()

  add_test(NAME lbfmt_python COMMAND python3 -I "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_lbfmt.py")
endif()
