# The Flutter tooling requires that developers have CMake 3.10 or later installed. You should not increase this version,
# as doing so will cause the plugin to fail to compile for some customers of the plugin.
cmake_minimum_required(VERSION 3.10)

# Project-level configuration.
set(PROJECT_NAME "flutter_onnxruntime")
project(${PROJECT_NAME} LANGUAGES CXX)

# This value is used when generating builds using this plugin, so it must not be changed.
set(PLUGIN_NAME "flutter_onnxruntime_plugin")

# === ONNX Runtime Configuration ===
# Option 1: Use pre-installed ONNX Runtime (preferred for system packages)
option(USE_SYSTEM_ONNXRUNTIME "Use system-installed ONNX Runtime" ON)

if(USE_SYSTEM_ONNXRUNTIME)
  # Try to find ONNX Runtime manually since pkg-config is less common on Windows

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

  # Determine architecture for download URL
  if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(ONNXRUNTIME_ARCH "x64")
  else()
    set(ONNXRUNTIME_ARCH "x86")
  endif()

  set(ONNXRUNTIME_ARCHIVE_NAME "onnxruntime-win-${ONNXRUNTIME_ARCH}-${ONNXRUNTIME_VERSION}")

  # Microsoft's GitHub release downloads have been gone since November 2026 (#80), so the archive comes from
  # masicai/onnxruntime-binaries, which repackages Microsoft's signed NuGet package in the same layout. The app can
  # download from elsewhere by setting ONNXRUNTIME_URL and pin that archive with ONNXRUNTIME_SHA256, the same way as
  # ONNXRUNTIME_VERSION. The archive must hold a top-level ${ONNXRUNTIME_ARCHIVE_NAME} directory, as Microsoft's do.
  set(ONNXRUNTIME_KNOWN_SHA256_onnxruntime-win-x64-1.28.0
      "ffd05aa16a0efab944671079d6a0d83c9740ee1d887b1c0f5ba280a32031c9a4")
  if("${ONNXRUNTIME_URL}" STREQUAL "")
    set(ONNXRUNTIME_URL
        "https://github.com/masicai/onnxruntime-binaries/releases/download/v${ONNXRUNTIME_VERSION}/${ONNXRUNTIME_ARCHIVE_NAME}.zip"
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
    set(ONNXRUNTIME_ARCHIVE "${ONNXRUNTIME_DOWNLOAD_DIR}/onnxruntime.zip")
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

  # Find the library files (.dll and .lib)
  if(EXISTS "${ONNXRUNTIME_EXTRACT_DIR}/lib/onnxruntime.lib")
    set(ONNXRUNTIME_LIBRARY "${ONNXRUNTIME_EXTRACT_DIR}/lib/onnxruntime.lib")
    set(ONNXRUNTIME_DLL "${ONNXRUNTIME_EXTRACT_DIR}/lib/onnxruntime.dll")
  else()
    # Try to find the library in case the structure changed
    file(GLOB_RECURSE ONNXRUNTIME_LIB_CANDIDATES "${ONNXRUNTIME_EXTRACT_DIR}/*onnxruntime*.lib")

    if(ONNXRUNTIME_LIB_CANDIDATES)
      list(GET ONNXRUNTIME_LIB_CANDIDATES 0 ONNXRUNTIME_LIBRARY)
      # Find the corresponding DLL
      get_filename_component(LIB_PATH ${ONNXRUNTIME_LIBRARY} DIRECTORY)
      file(GLOB ONNXRUNTIME_DLL_CANDIDATES "${LIB_PATH}/*onnxruntime*.dll")
      if(ONNXRUNTIME_DLL_CANDIDATES)
        list(GET ONNXRUNTIME_DLL_CANDIDATES 0 ONNXRUNTIME_DLL)
      endif()
      message(STATUS "Found ONNX Runtime library: ${ONNXRUNTIME_LIBRARY}")
      message(STATUS "Found ONNX Runtime DLL: ${ONNXRUNTIME_DLL}")
    else()
      message(FATAL_ERROR "Could not find ONNX Runtime library in extracted files")
    endif()
  endif()

  set(ONNXRUNTIME_LIBRARIES ${ONNXRUNTIME_LIBRARY})

  # Add to bundled libraries for distribution
  set(flutter_onnxruntime_bundled_libraries ${ONNXRUNTIME_DLL})
endif()

# Define Windows-specific preprocessor macros
add_definitions(-DWIN32_LEAN_AND_MEAN -DNOMINMAX -DUNICODE -D_UNICODE)

# Any new source files that you add to the plugin should be added here.
list(
  APPEND
  PLUGIN_SOURCES
  "src/session_manager.cc"
  "src/value_conversion.cc"
  "src/tensor_manager.cc"
  "src/windows_utils.cc"
  "src/platform_thread_pump.cc")

# Define the plugin library target. Its name must not be changed (see comment on PLUGIN_NAME above).
add_library(${PLUGIN_NAME} SHARED "flutter_onnxruntime_plugin.cpp" "flutter_onnxruntime_plugin.h" ${PLUGIN_SOURCES})

# Apply a standard set of build settings that are configured in the application-level CMakeLists.txt. This can be
# removed for plugins that want full control over build settings.
apply_standard_settings(${PLUGIN_NAME})

# Symbols are hidden by default to reduce the chance of accidental conflicts between plugins. This should not be
# removed; any symbols that should be exported should be explicitly exported with the FLUTTER_PLUGIN_EXPORT macro.
set_target_properties(${PLUGIN_NAME} PROPERTIES CXX_VISIBILITY_PRESET hidden)
target_compile_definitions(${PLUGIN_NAME} PRIVATE FLUTTER_PLUGIN_IMPL)

# Add WINDOWS_EXPORT_ALL_SYMBOLS to ensure the generation of the import library (.lib file)
set_target_properties(${PLUGIN_NAME} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

# Enable C++17 features
target_compile_features(${PLUGIN_NAME} PRIVATE cxx_std_17)

# Source include directories and library dependencies. Add any plugin-specific dependencies here.
target_include_directories(
  ${PLUGIN_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${FLUTTER_EPHEMERAL_DIR}"
                         "${CMAKE_CURRENT_SOURCE_DIR}/windows/include" "${ONNXRUNTIME_INCLUDE_DIRS}")

# Install debugging message
message(STATUS "Include directories: ${CMAKE_CURRENT_SOURCE_DIR}/include")
message(STATUS "Binary directory: ${CMAKE_CURRENT_BINARY_DIR}/include")
message(STATUS "This file: ${CMAKE_CURRENT_LIST_FILE}")

# Install public headers for the plugin
install(FILES "include/flutter_onnxruntime/flutter_onnxruntime_plugin.h" "include/flutter_onnxruntime/export.h"
        DESTINATION "${CMAKE_BINARY_DIR}/include/flutter_onnxruntime")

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

# Link against Flutter and other libraries
target_link_libraries(${PLUGIN_NAME} PRIVATE flutter flutter_wrapper_plugin)

# Link against ONNX Runtime
target_link_libraries(${PLUGIN_NAME} PRIVATE ${ONNXRUNTIME_LIBRARIES})

# Link against Windows Shell API library for PathRemoveFileSpecW
target_link_libraries(${PLUGIN_NAME} PRIVATE Shlwapi)

# Copy over ONNX Runtime DLL to the build directory
if(NOT USE_SYSTEM_ONNXRUNTIME AND ONNXRUNTIME_DLL)
  add_custom_command(
    TARGET ${PLUGIN_NAME}
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ONNXRUNTIME_DLL} $<TARGET_FILE_DIR:${PLUGIN_NAME}>
    COMMENT "Copying ONNX Runtime DLL to build directory")
endif()

# List of absolute paths to libraries that should be bundled with the plugin. This list could contain prebuilt
# libraries, or libraries created by an external build triggered from this build file.
set(flutter_onnxruntime_bundled_libraries
    "${flutter_onnxruntime_bundled_libraries}"
    PARENT_SCOPE)
