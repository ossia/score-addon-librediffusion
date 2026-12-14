# Ships the librediffusion runtime with ossia score.
#
# The object loads librediffusion through its C API at runtime and does nothing without it
# (librediffusion_loader.hpp). In a score build the library is installed where that loader finds
# it by its plain name:
#   * Windows: next to ossia-score.exe, the first place LoadLibrary looks;
#   * Linux:   in <prefix>/lib, which the AppImage's AppRun puts on LD_LIBRARY_PATH and which is
#              on the loader's path in a Flatpak (/app/lib) or a system install.
# The binary is the release of librediffusion matching the pinned submodule: the loader requires
# every symbol of the C API it was built against, so an older release would leave the node off.
# CUDA and TensorRT stay on the user's system, as does the C++ runtime the release links to
# (libstdc++ on Linux, the MSVC redistributable on Windows): without them the node stays off.

set(LRD_RUNTIME_VERSION 1.2.0)

set(_lrd_bundle_default ON)
if(SCORE_USE_SYSTEM_LIBRARIES)
  # Distributions package their own
  set(_lrd_bundle_default OFF)
endif()
option(LRD_BUNDLE_RUNTIME "Install the librediffusion ${LRD_RUNTIME_VERSION} runtime with ossia score"
       ${_lrd_bundle_default})

if(NOT LRD_BUNDLE_RUNTIME OR NOT COMMAND score_common_setup)
  return()
endif()

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
  message(STATUS "score-addon-librediffusion: no librediffusion runtime for ${CMAKE_SYSTEM_PROCESSOR}, not bundled")
  return()
endif()

if(WIN32)
  set(_lrd_asset "x86_64-pc-windows-msvc.zip")
  set(_lrd_sha256 df0194cea2900c8d29188efb59a80c74f4936386bcb1227c8c9c1554e3777d69)
  set(_lrd_library "librediffusion.dll")
  set(_lrd_destination "${SCORE_BIN_INSTALL_DIR}")
elseif(LINUX)
  set(_lrd_asset "x86_64-unknown-linux-gnu.zip")
  set(_lrd_sha256 43d3d4a77ca23b5285eb180a26775fa5ec5557df71d5fa8fbe2c5ba3f8729446)
  set(_lrd_library "liblibrediffusion.so")
  set(_lrd_destination "lib")
else()
  return()
endif()
if(NOT _lrd_destination)
  set(_lrd_destination ".")
endif()

set(_lrd_dir "${CMAKE_CURRENT_BINARY_DIR}/librediffusion-${LRD_RUNTIME_VERSION}")
set(_lrd_file "${_lrd_dir}/${_lrd_library}")
if(NOT EXISTS "${_lrd_file}")
  set(_lrd_archive "${_lrd_dir}/${_lrd_asset}")
  message(STATUS "score-addon-librediffusion: downloading librediffusion ${LRD_RUNTIME_VERSION} (${_lrd_asset})")
  file(DOWNLOAD
    "https://github.com/jcelerier/librediffusion/releases/download/v${LRD_RUNTIME_VERSION}/${_lrd_asset}"
    "${_lrd_archive}"
    TIMEOUT 300
    INACTIVITY_TIMEOUT 30
    STATUS _lrd_status)
  list(GET _lrd_status 0 _lrd_code)
  # EXPECTED_HASH would turn a failed download into a hard configure error
  if(_lrd_code EQUAL 0)
    file(SHA256 "${_lrd_archive}" _lrd_actual)
    if(NOT _lrd_actual STREQUAL _lrd_sha256)
      set(_lrd_code 1)
      set(_lrd_status "1;\"SHA256 mismatch: ${_lrd_actual}\"")
    endif()
  endif()
  if(_lrd_code EQUAL 0)
    # Only the library: the exporter is embedded in the plug-in already
    file(ARCHIVE_EXTRACT INPUT "${_lrd_archive}" DESTINATION "${_lrd_dir}" PATTERNS "${_lrd_library}")
  endif()
  file(REMOVE "${_lrd_archive}")
  if(NOT EXISTS "${_lrd_file}")
    # An offline configure must not take the whole host build down with it.
    message(WARNING "score-addon-librediffusion: could not get the librediffusion runtime (${_lrd_status}); "
                    "ossia score will be built without it, the node needs librediffusion installed")
    return()
  endif()
endif()

install(PROGRAMS "${_lrd_file}"
  DESTINATION "${_lrd_destination}"
  COMPONENT OssiaScore)
