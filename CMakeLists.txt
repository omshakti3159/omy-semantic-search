cmake_minimum_required(VERSION 3.15)
project(SemanticSearchEngine VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Workaround for broken Command Line Tools installation where C++ headers are missing from toolchain
# but present in SDK.
if (APPLE)
    execute_process(COMMAND xcrun --show-sdk-path OUTPUT_VARIABLE SDK_PATH OUTPUT_STRIP_TRAILING_WHITESPACE)
    include_directories(SYSTEM "${SDK_PATH}/usr/include/c++/v1")
endif()

# ─── Dependencies via FetchContent ────────────────────────────────────────────

include(FetchContent)

# Crow - Lightweight C++ HTTP server
FetchContent_Declare(
    crow
    GIT_REPOSITORY https://github.com/CrowCpp/Crow.git
    GIT_TAG        v1.3.0
    GIT_SHALLOW    TRUE
)

# nlohmann/json - Modern JSON for C++
FetchContent_Declare(
    json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

FetchContent_MakeAvailable(crow json)

# ─── Project Sources ──────────────────────────────────────────────────────────

set(SOURCES
    src/main.cpp
    src/server.cpp
    src/engine.cpp
    src/embeddings/embedding_model.cpp
    src/embeddings/onnx_embedding_model.cpp
)

add_executable(${PROJECT_NAME} ${SOURCES})

target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# ─── ONNX Runtime ─────────────────────────────────────────────────────────────
set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/external/onnxruntime")
include_directories(SYSTEM "${ONNXRUNTIME_ROOT}/include")

# Explicitly link the dylib to avoid search path issues
target_link_libraries(${PROJECT_NAME} PRIVATE
    Crow::Crow
    nlohmann_json::nlohmann_json
    "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.dylib"
)

# Ensure the dylib is found at runtime (RPATH)
set_target_properties(${PROJECT_NAME} PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
    INSTALL_RPATH "${ONNXRUNTIME_ROOT}/lib"
)

# Test Intent executable
add_executable(test_intent src/test_intent.cpp src/embeddings/onnx_embedding_model.cpp src/embeddings/embedding_model.cpp)
target_include_directories(test_intent PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(test_intent PRIVATE 
    "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.dylib"
)
set_target_properties(test_intent PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
)
