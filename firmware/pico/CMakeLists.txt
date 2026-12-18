cmake_minimum_required(VERSION 3.13)

set(PICO_BOARD pico2_w CACHE STRING "")
include(pico_sdk_import.cmake)

project(myolight_lamp C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
pico_sdk_init()

add_executable(myolight_lamp main.cpp)
target_include_directories(myolight_lamp PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_link_libraries(myolight_lamp
    pico_stdlib
    hardware_pwm
    pico_btstack_ble
    pico_btstack_cyw43
    pico_cyw43_arch_none)
pico_btstack_make_gatt_header(myolight_lamp PRIVATE ${CMAKE_CURRENT_LIST_DIR}/myolight.gatt)

pico_enable_stdio_usb(myolight_lamp 1)
pico_enable_stdio_uart(myolight_lamp 0)
pico_add_extra_outputs(myolight_lamp)
