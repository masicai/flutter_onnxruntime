# The Flutter tooling requires that developers have CMake 3.10 or later installed. You should not increase this version,
# as doing so will cause the plugin to fail to compile for some customers of the plugin.
cmake_minimum_required(VERSION 3.10)

# Set policy for FetchContent timestamp handling
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

# Project-level configuration.
set(PROJECT_NAME "flutter_onnxruntime")
project(${PROJECT_NAME} LANGUAGES CXX)

# This value is used when generating builds using this plugin, so it must not be changed.
set(PLUGIN_NAME "flutter_onnxruntime_plugin")

# === ONNX Runtime Configuration ===
# Option 1: Use pre-installed ONNX Runtime (preferred for system packages)
option(USE_SYSTEM_ONNXRUNTIME "Use system-installed ONNX Runtime" ON)

if(USE_SYSTEM_ONNXRUNTIME)
  # Try to find ONNX Runtime using pkg-config
  find_package(PkgConfig)
  if(PkgConfig_FOUND)
    # Not the ONNXRUNTIME prefix: pkg_check_modules clears <prefix>_VERSION even when the module is not found, which
    # would wipe an ONNXRUNTIME_VERSION override set by the app.
    pkg_check_modules(ONNXRUNTIME_PC onnxruntime)
    if(ONNXRUNTIME_PC_FOUND)
      set(ONNXRUNTIME_FOUND TRUE)
      set(ONNXRUNTIME_LIBRARIES ${ONNXRUNTIME_PC_LIBRARIES})
      set(ONNXRUNTIME_INCLUDE_DIRS ${ONNXRUNTIME_PC_INCLUDE_DIRS})
    endif()
  endif()

  # If pkg-config didn't find it, try to find it manually
  if(NOT ONNXRUNTIME_FOUND)
    # Specify custom paths where ONNX Runtime might be installed
    set(ONNXRUNTIME_ROOT_DIR
        ""
        CACHE PATH "ONNX Runtime root directory")

    # Look for the library
    find_library(
      ONNXRUNTIME_LIBRARY
      NAMES onnxruntime
      PATHS ${ONNXRUNTIME_ROOT_DIR}/lib
      DOC "ONNX Runtime library")

    # Look for the include directory
    find_path(
      ONNXRUNTIME_INCLUDE_DIR
      NAMES onnxruntime_cxx_api.h
      PATHS ${ONNXRUNTIME_ROOT_DIR}/include
      DOC "ONNX Runtime include directory")

    if(ONNXRUNTIME_LIBRARY AND ONNXRUNTIME_INCLUDE_DIR)
      set(ONNXRUNTIME_FOUND TRUE)
      set(ONNXRUNTIME_LIBRARIES ${ONNXRUNTIME_LIBRARY})
      set(ONNXRUNTIME_INCLUDE_DIRS ${ONNXRUNTIME_INCLUDE_DIR})
      message(STATUS "Found ONNX Runtime: ${ONNXRUNTIME_LIBRARY}")
    else()
      set(ONNXRUNTIME_FOUND FALSE)
    endif()
  endif()

  if(NOT ONNXRUNTIME_FOUND)
    message(STATUS "System ONNX Runtime not found. Falling back to downloaded version.")
    set(USE_SYSTEM_ONNXRUNTIME OFF)
  endif()
endif()

# Option 2: Download ONNX Runtime if not using system installed version
if(NOT USE_SYSTEM_ONNXRUNTIME)
  include(FetchContent)

  # ONNX Runtime version to download. The app can override it by setting ONNXRUNTIME_VERSION before the plugins are
  # added, plus ONNXRUNTIME_URL for a version the mirror below doesn't publish. The default is deliberately not a cache
  # variable, so a new default in a later plugin version takes effect without `flutter clean`.
  if("${ONNXRUNTIME_VERSION}" STREQUAL "")
    set(ONNXRUNTIME_VERSION "1.28.0")
  endif()

  # Debug output
  message(STATUS "ONNX Runtime version set to: ${ONNXRUNTIME_VERSION}")

  # Determine platform and architecture for download URL
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(ONNXRUNTIME_PLATFORM "linux")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
      set(ONNXRUNTIME_ARCH "x64")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
      set(ONNXRUNTIME_ARCH "aarch64")
    else()
      message(FATAL_ERROR "Unsupported architecture: ${CMAKE_SYSTEM_PROCESSOR}")
    endif()
  else()
    message(FATAL_ERROR "Unsupported platform: ${CMAKE_SYSTEM_NAME}")
  endif()

  set(ONNXRUNTIME_ARCHIVE_NAME "onnxruntime-${ONNXRUNTIME_PLATFORM}-${ONNXRUNTIME_ARCH}-${ONNXRUNTIME_VERSION}")

  # Microsoft's GitHub release downloads have been gone since November 2026 (#80), so the archive comes from
  # masicai/onnxruntime-binaries, which repackages Microsoft's signed NuGet package in the same layout. The app can
  # download from elsewhere by setting ONNXRUNTIME_URL and pin that archive with ONNXRUNTIME_SHA256, the same way as
  # ONNXRUNTIME_VERSION. The archive must hold a top-level ${ONNXRUNTIME_ARCHIVE_NAME} directory, as Microsoft's do.
  set(ONNXRUNTIME_KNOWN_SHA256_onnxruntime-linux-x64-1.28.0
      "604a71d53433a5b5e0351d5f055cd66e16df823516e86bd3220c93d2ed51ded9")
  set(ONNXRUNTIME_KNOWN_SHA256_onnxruntime-linux-aarch64-1.28.0
      "42d66c6b5fdb217e56cfb146bf755c4af9e2c960511de8dc21fd016db8c13de1")
  if("${ONNXRUNTIME_URL}" STREQUAL "")
    set(ONNXRUNTIME_URL
        "https://github.com/masicai/onnxruntime-binaries/releases/download/v${ONNXRUNTIME_VERSION}/${ONNXRUNTIME_ARCHIVE_NAME}.tgz"
    )
    if("${ONNXRUNTIME_SHA256}" STREQUAL "")
      set(ONNXRUNTIME_SHA256 "${ONNXRUNTIME_KNOWN_SHA256_${ONNXRUNTIME_ARCHIVE_NAME}}")
    endif()
  endif()

  set(ONNXRUNTIME_DOWNLOAD_DIR "${CMAKE_CURRENT_BINARY_DIR}/onnxruntime")
  set(ONNXRUNTIME_EXTRACT_DIR "${ONNXRUNTIME_DOWNLOAD_DIR}/${ONNXRUNTIME_ARCHIVE_NAME}")

  # Download, verify and extract the archive, unless an earlier configure already extracted it
  if(NOT EXISTS "${ONNXRUNTIME_EXTRACT_DIR}/include/onnxruntime_cxx_api.h")
    message(STATUS "Downloading ONNX Runtime from: ${ONNXRUNTIME_URL}")
    file(MAKE_DIRECTORY ${ONNXRUNTIME_DOWNLOAD_DIR})
    set(ONNXRUNTIME_ARCHIVE "${ONNXRUNTIME_DOWNLOAD_DIR}/onnxruntime.tgz")
    file(
      DOWNLOAD ${ONNXRUNTIME_URL} ${ONNXRUNTIME_ARCHIVE}
      STATUS ONNXRUNTIME_DOWNLOAD_STATUS
      SHOW_PROGRESS)
    list(GET ONNXRUNTIME_DOWNLOAD_STATUS 0 ONNXRUNTIME_DOWNLOAD_CODE)
    if(NOT ONNXRUNTIME_DOWNLOAD_CODE EQUAL 0)
      list(GET ONNXRUNTIME_DOWNLOAD_STATUS 1 ONNXRUNTIME_DOWNLOAD_ERROR)
      file(REMOVE ${ONNXRUNTIME_ARCHIVE})
      message(
        FATAL_ERROR
          "Failed to download ONNX Runtime ${ONNXRUNTIME_VERSION} from ${ONNXRUNTIME_URL}: "
          "${ONNXRUNTIME_DOWNLOAD_ERROR}. If that version isn't published there, set ONNXRUNTIME_URL "
          "to an archive of it (see the flutter_onnxruntime README).")
    endif()

    file(SHA256 ${ONNXRUNTIME_ARCHIVE} ONNXRUNTIME_DOWNLOADED_SHA256)
    if("${ONNXRUNTIME_SHA256}" STREQUAL "")
      message(WARNING "Not verifying the ONNX Runtime download from ${ONNXRUNTIME_URL}, because no SHA-256 is known "
                      "for it. Set ONNXRUNTIME_SHA256 to ${ONNXRUNTIME_DOWNLOADED_SHA256} to pin this archive.")
    else()
      string(TOLOWER "${ONNXRUNTIME_SHA256}" ONNXRUNTIME_EXPECTED_SHA256)
      if(NOT "${ONNXRUNTIME_DOWNLOADED_SHA256}" STREQUAL "${ONNXRUNTIME_EXPECTED_SHA256}")
        file(REMOVE ${ONNXRUNTIME_ARCHIVE})
        message(FATAL_ERROR "The ONNX Runtime download from ${ONNXRUNTIME_URL} has SHA-256 "
                            "${ONNXRUNTIME_DOWNLOADED_SHA256}, expected ${ONNXRUNTIME_EXPECTED_SHA256}.")
      endif()
    endif()

    message(STATUS "Extracting ONNX Runtime...")
    execute_process(
      COMMAND ${CMAKE_COMMAND} -E tar xf ${ONNXRUNTIME_ARCHIVE}
      WORKING_DIRECTORY ${ONNXRUNTIME_DOWNLOAD_DIR}
      RESULT_VARIABLE ONNXRUNTIME_EXTRACT_RESULT)
    file(REMOVE ${ONNXRUNTIME_ARCHIVE})
    if(NOT ONNXRUNTIME_EXTRACT_RESULT EQUAL 0)
      message(FATAL_ERROR "Failed to extract the ONNX Runtime archive downloaded from ${ONNXRUNTIME_URL}")
    endif()
  endif()

  # Verify the directory exists
  if(NOT EXISTS ${ONNXRUNTIME_EXTRACT_DIR})
    message(FATAL_ERROR "ONNX Runtime extraction directory doesn't exist: ${ONNXRUNTIME_EXTRACT_DIR}")
  endif()

  # Set include and library directories
  set(ONNXRUNTIME_INCLUDE_DIRS "${ONNXRUNTIME_EXTRACT_DIR}/include")

  # Log directory contents to help with debugging
  message(STATUS "ONNX Runtime extract directory: ${ONNXRUNTIME_EXTRACT_DIR}")
  file(GLOB_RECURSE ONNXRUNTIME_FILES "${ONNXRUNTIME_EXTRACT_DIR}/*")
  foreach(FILE ${ONNXRUNTIME_FILES})
    message(STATUS "Found file: ${FILE}")
  endforeach()

  # Find the library files
  if(EXISTS "${ONNXRUNTIME_EXTRACT_DIR}/lib/libonnxruntime.so")
    set(ONNXRUNTIME_LIBRARY "${ONNXRUNTIME_EXTRACT_DIR}/lib/libonnxruntime.so")
  else()
    # Try to find the library in case the structure changed
    file(GLOB_RECURSE ONNXRUNTIME_LIB_CANDIDATES
         "${ONNXRUNTIME_EXTRACT_DIR}/*onnxruntime*${CMAKE_SHARED_LIBRARY_SUFFIX}")

    if(ONNXRUNTIME_LIB_CANDIDATES)
      list(GET ONNXRUNTIME_LIB_CANDIDATES 0 ONNXRUNTIME_LIBRARY)
      message(STATUS "Found ONNX Runtime library: ${ONNXRUNTIME_LIBRARY}")
    else()
      message(FATAL_ERROR "Could not find ONNX Runtime library in extracted files")
    endif()
  endif()

  set(ONNXRUNTIME_LIBRARIES ${ONNXRUNTIME_LIBRARY})

  # Add to bundled libraries
  set(flutter_onnxruntime_bundled_libraries ${ONNXRUNTIME_LIBRARY})
endif()

# Any new source files that you add to the plugin should be added here.
list(
  APPEND
  PLUGIN_SOURCES
  "src/flutter_onnxruntime_plugin.cc"
  "src/session_manager.cc"
  "src/value_conversion.cc"
  "src/tensor_manager.cc"
  "src/serial_worker.cc")

# Define the plugin library target. Its name must not be changed (see comment on PLUGIN_NAME above).
add_library(${PLUGIN_NAME} SHARED ${PLUGIN_SOURCES})

# Apply a standard set of build settings that are configured in the application-level CMakeLists.txt. This can be
# removed for plugins that want full control over build settings.
apply_standard_settings(${PLUGIN_NAME})

# Symbols are hidden by default to reduce the chance of accidental conflicts between plugins. This should not be
# removed; any symbols that should be exported should be explicitly exported with the FLUTTER_PLUGIN_EXPORT macro.
set_target_properties(${PLUGIN_NAME} PROPERTIES CXX_VISIBILITY_PRESET hidden)
target_compile_definitions(${PLUGIN_NAME} PRIVATE FLUTTER_PLUGIN_IMPL)

# Enable C++17 features (required for ONNX Runtime 1.22.0+)
target_compile_features(${PLUGIN_NAME} PRIVATE cxx_std_17)

# Source include directories and library dependencies. Add any plugin-specific dependencies here.
target_include_directories(
  ${PLUGIN_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${FLUTTER_EPHEMERAL_DIR}"
                         "${FLUTTER_EPHEMERAL_DIR}/cpp_client_wrapper/include" "${ONNXRUNTIME_INCLUDE_DIRS}")

# Install debugging message
message(STATUS "Include directories: ${CMAKE_CURRENT_SOURCE_DIR}/include")
message(STATUS "Binary directory: ${CMAKE_CURRENT_BINARY_DIR}/include")
message(STATUS "This file: ${CMAKE_CURRENT_LIST_FILE}")

# Install public headers for the plugin
install(FILES "include/flutter_onnxruntime/flutter_onnxruntime_plugin.h"
        DESTINATION "${CMAKE_BINARY_DIR}/include/flutter_onnxruntime")

# Install utility header files with the proper path
install(FILES DESTINATION "${CMAKE_BINARY_DIR}/include")

# Also create symlinks in the build directory to ensure includes work during build
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/include/flutter_onnxruntime")

# Copy headers with error handling
file(
  COPY "${CMAKE_CURRENT_SOURCE_DIR}/include/flutter_onnxruntime/flutter_onnxruntime_plugin.h"
  DESTINATION "${CMAKE_BINARY_DIR}/include/flutter_onnxruntime/"
  FOLLOW_SYMLINK_CHAIN)

file(
  COPY "${CMAKE_CURRENT_SOURCE_DIR}/include/flutter_onnxruntime/export.h"
  DESTINATION "${CMAKE_BINARY_DIR}/include/flutter_onnxruntime/"
  FOLLOW_SYMLINK_CHAIN)

# Add include directories for the plugin
target_include_directories(${PLUGIN_NAME} PUBLIC $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
                                                 $<INSTALL_INTERFACE:include>)

# Add ONNX Runtime include directories
target_include_directories(${PLUGIN_NAME} PRIVATE ${ONNXRUNTIME_INCLUDE_DIRS})

target_link_libraries(${PLUGIN_NAME} PRIVATE flutter)
target_link_libraries(${PLUGIN_NAME} PRIVATE PkgConfig::GTK)

# The method handlers run on a std::thread (see src/serial_worker.h), which needs libpthread before glibc 2.34
find_package(Threads REQUIRED)
target_link_libraries(${PLUGIN_NAME} PRIVATE Threads::Threads)

# Link against ONNX Runtime
target_link_libraries(${PLUGIN_NAME} PRIVATE ${ONNXRUNTIME_LIBRARIES})

# Add a post-build command to copy ONNX Runtime libraries to the build directory
if(NOT USE_SYSTEM_ONNXRUNTIME AND ONNXRUNTIME_LIBRARY)
  add_custom_command(
    TARGET ${PLUGIN_NAME}
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ONNXRUNTIME_LIBRARY} $<TARGET_FILE_DIR:${PLUGIN_NAME}>
    COMMENT "Copying ONNX Runtime library to build directory")
endif()

# List of absolute paths to libraries that should be bundled with the plugin. This list could contain prebuilt
# libraries, or libraries created by an external build triggered from this build file.
if(NOT USE_SYSTEM_ONNXRUNTIME AND ONNXRUNTIME_LIBRARY)
  # When using the downloaded version, we need to bundle the library
  set(bundled_libs ${ONNXRUNTIME_LIBRARY})
else()
  # When using system library, don't bundle it
  set(bundled_libs "")
endif()

set(flutter_onnxruntime_bundled_libraries
    ${bundled_libs}
    PARENT_SCOPE)

# === Tests ===
# These unit tests can be run from a terminal after building the example.

# Only enable test builds when building the example (which sets this variable) so that plugin clients aren't building
# the tests.
if(${include_${PROJECT_NAME}_tests})
  if(${CMAKE_VERSION} VERSION_LESS "3.11.0")
    message("Unit tests require CMake 3.11.0 or later")
  else()
    set(TEST_RUNNER "${PROJECT_NAME}_test")
    enable_testing()

    # Add the Google Test dependency.
    include(FetchContent)
    FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/v1.17.0.zip
                                        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    # Prevent overriding the parent project's compiler/linker settings
    set(gtest_force_shared_crt
        ON
        CACHE BOOL "" FORCE)
    # Disable install commands for gtest so it doesn't end up in the bundle.
    set(INSTALL_GTEST
        OFF
        CACHE BOOL "Disable installation of googletest" FORCE)

    FetchContent_MakeAvailable(googletest)

    # The plugin's exported API is not very useful for unit testing, so build the sources directly into the test binary
    # rather than using the shared library.
    add_executable(${TEST_RUNNER} test/flutter_onnxruntime_plugin_test.cc test/serial_worker_test.cc ${PLUGIN_SOURCES})

    # Dedicated binary: the issue #73 regression only reproduces before any Ort::Env exists in the process, since the
    # ONNX operator schemas holding the affected constants are registered once per process. Compile only the source
    # under test so nothing else in this binary can create one first.
    set(LOCALE_TEST_RUNNER "${PROJECT_NAME}_locale_test")
    add_executable(${LOCALE_TEST_RUNNER} test/session_manager_locale_test.cc src/session_manager.cc)

    foreach(TARGET ${TEST_RUNNER} ${LOCALE_TEST_RUNNER})
      apply_standard_settings(${TARGET})
      target_include_directories(${TARGET} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" ${ONNXRUNTIME_INCLUDE_DIRS})
      target_link_libraries(${TARGET} PRIVATE flutter PkgConfig::GTK ${ONNXRUNTIME_LIBRARIES} Threads::Threads
                                              gtest_main gmock)
    endforeach()

    # Enable automatic test discovery.
    include(GoogleTest)
    gtest_discover_tests(${TEST_RUNNER})
    gtest_discover_tests(${LOCALE_TEST_RUNNER})

  endif() # CMake version check
endif() # include_${PROJECT_NAME}_tests
