# Define RCLCPP_LOG_MIN_SEVERITY=RCLCPP_LOG_MIN_SEVERITY_[DEBUG|INFO|WARN|ERROR|FATAL] in your build options to compile out anything below that severity. Use RCLCPP_LOG_MIN_SEVERITY_NONE to compile out all macros.
add_compile_definitions(RCLCPP_LOG_MIN_SEVERITY=RCLCPP_LOG_MIN_SEVERITY_DEBUG)

cmake_minimum_required(VERSION 3.5)
project(mocap_optitrack_client)

# Default to C++14
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(mocap_optitrack_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)

# Avoid warning about DOWNLOAD_EXTRACT_TIMESTAMP in CMake 3.24:
if (CMAKE_VERSION VERSION_GREATER_EQUAL "3.24.0")
  cmake_policy(SET CMP0135 NEW)
endif()

include(FetchContent)

if(WIN32)
cmake_policy(SET CMP0148 NEW)
cmake_policy(SET CMP0111 NEW)
  fetchcontent_declare(natnet_sdk_content
    URL https://d2mzlempwep3hb.cloudfront.net/NatNetSDK/NatNet_SDK_4.1.1.zip
  )
else()
  fetchcontent_declare(natnet_sdk_content
    URL https://s3.amazonaws.com/naturalpoint/software/NatNetSDKLinux/ubuntu/NatNet_SDK_4.0_ubuntu.tar
  )
endif()

fetchcontent_makeavailable(natnet_sdk_content)

add_library(natnet_sdk SHARED IMPORTED)

if(WIN32)
  set_target_properties(natnet_sdk PROPERTIES 
    IMPORTED_IMPLIB ${natnet_sdk_content_SOURCE_DIR}/lib/x64/NatNetLib.lib
    IMPORTED_LOCATION ${natnet_sdk_content_SOURCE_DIR}/lib/x64/NatNetLib.dll
  )
else()
  set_target_properties(natnet_sdk PROPERTIES 
    IMPORTED_LOCATION ${natnet_sdk_content_SOURCE_DIR}/lib/libNatNet.so
  )
endif()

target_include_directories(natnet_sdk INTERFACE ${natnet_sdk_content_SOURCE_DIR}/include)

# Include the headers for the MoCap class
include_directories(include/MoCapPublisher)
# Include the headers for the NatNet client
include_directories(include/MoCapNatNetClient)

# TARGETS
add_executable(mocap_optitrack_client src/MoCapNatNetClient.cpp src/MoCapPublisher.cpp)
target_include_directories(mocap_optitrack_client
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${mocap_optitrack_interfaces_INCLUDE_DIRS}
)
target_link_libraries(mocap_optitrack_client
  PUBLIC
    natnet_sdk
    rclcpp::rclcpp
    ${mocap_optitrack_interfaces_LIBRARIES}
)

# INSTALLATION
install(TARGETS
  mocap_optitrack_client
  DESTINATION lib/${PROJECT_NAME}
)

if(WIN32)
  install(
    FILES                 ${natnet_sdk_content_SOURCE_DIR}/lib/x64/NatNetLib.dll
    DESTINATION           ${CMAKE_INSTALL_PREFIX}/bin
  )
else()
  install(
    FILES                 ${natnet_sdk_content_SOURCE_DIR}/lib/libNatNet.so
    DESTINATION           lib
  )
endif()

# Add the configuration file to the binaries
install(DIRECTORY
  config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
