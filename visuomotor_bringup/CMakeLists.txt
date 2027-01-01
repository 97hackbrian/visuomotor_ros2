cmake_minimum_required(VERSION 3.8)
project(visuomotor_bringup)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Módulo Python puro con la lógica del xArm5 (visuomotor_bringup.xarm5_interface), testeable sin ROS
ament_python_install_package(${PROJECT_NAME})

# Bucles internos de self_collision.py: las distancias del brazo consigo mismo en cada ciclo del puente
add_library(self_collision SHARED src/self_collision.c)
target_compile_options(self_collision PRIVATE -O2)
target_link_libraries(self_collision PRIVATE m)
install(TARGETS self_collision LIBRARY DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY
  launch
  rviz
  urdf
  config
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/sixd_speed_limiter
  scripts/pose_smoother.py
  scripts/xarm5_bridge.py
  scripts/self_collision_benchmark.py
  scripts/xarm5_freedrive_recorder.py
  scripts/xarm5_teleop_marker.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
