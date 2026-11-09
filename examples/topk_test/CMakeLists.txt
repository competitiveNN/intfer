cmake_minimum_required(VERSION 3.20)

project(topk_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(topk_test topk_test.cpp)
target_link_libraries(topk_test PUBLIC intfer_sampling)