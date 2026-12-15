cmake_minimum_required(VERSION 3.30)
set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum macOS version")
project(robust_weight_transfer VERSION 1.0.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
option(RWT_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
option(RWT_LTO "Enable link-time optimization in Release builds" ON)
if(RWT_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()
if(MSVC)
  add_compile_options(/fp:precise /EHsc)
  add_compile_definitions(NOMINMAX _USE_MATH_DEFINES)
endif()
if(RWT_LTO AND NOT RWT_SANITIZE)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT RWT_IPO_SUPPORTED LANGUAGES CXX)
  if(RWT_IPO_SUPPORTED)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
    # geometry-central's older policy baseline needs CMP0069 for IPO.
    set(CMAKE_POLICY_DEFAULT_CMP0069 NEW)
  else()
    message(WARNING "This toolchain does not support C++ link-time optimization")
  endif()
endif()
add_compile_definitions(EIGEN_DONT_PARALLELIZE)
include(FetchContent)
FetchContent_Declare(robust_laplacian
  URL https://files.pythonhosted.org/packages/source/r/robust-laplacian/robust_laplacian-1.1.0.tar.gz
  SOURCE_SUBDIR rwt-no-upstream-configure
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Declare(libigl
  URL https://codeload.github.com/libigl/libigl/tar.gz/refs/tags/v2.5.0
  SOURCE_SUBDIR rwt-no-upstream-configure
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Declare(eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  SOURCE_SUBDIR rwt-no-upstream-configure
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(robust_laplacian libigl eigen)
add_library(rwt_eigen INTERFACE)
add_library(Eigen3::Eigen ALIAS rwt_eigen)
target_include_directories(rwt_eigen SYSTEM INTERFACE "${eigen_SOURCE_DIR}")
set(SUITESPARSE OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GC_EIGEN_LOCATION "" CACHE STRING "" FORCE)
add_subdirectory("${robust_laplacian_SOURCE_DIR}/deps/geometry-central" "${CMAKE_BINARY_DIR}/geometry-central" EXCLUDE_FROM_ALL)
add_library(rwt_native SHARED
  native/src/match.cpp native/src/inpaint.cpp native/src/graph.cpp
  native/vendor/robust_laplacian.cpp
  "${robust_laplacian_SOURCE_DIR}/src/cpp/point_cloud_utilities.cpp")
target_include_directories(rwt_native PUBLIC native/include PRIVATE native/src native/vendor
  "${libigl_SOURCE_DIR}/include" "${robust_laplacian_SOURCE_DIR}/src/cpp"
  "${robust_laplacian_SOURCE_DIR}/deps/jc_voronoi/include")
target_link_libraries(rwt_native PRIVATE geometry-central Eigen3::Eigen)
target_compile_definitions(rwt_native PRIVATE RWT_BUILD)
set_target_properties(rwt_native PROPERTIES OUTPUT_NAME rwt_native PREFIX "")
if(APPLE)
  target_link_options(rwt_native PRIVATE "LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/native/cmake/exports.macos")
elseif(UNIX)
  target_link_options(rwt_native PRIVATE
    -static-libstdc++ -static-libgcc
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/native/cmake/exports.map"
    "$<$<AND:$<CONFIG:Release>,$<PLATFORM_ID:Linux>>:LINKER:--strip-all>")
endif()
include(CTest)
if(BUILD_TESTING)
  add_executable(rwt_abi_test native/tests/abi.cpp)
  target_link_libraries(rwt_abi_test PRIVATE rwt_native)
  add_test(NAME native_abi COMMAND rwt_abi_test)
  set_tests_properties(native_abi PROPERTIES TIMEOUT 60)
endif()
install(TARGETS rwt_native RUNTIME DESTINATION . LIBRARY DESTINATION .)
