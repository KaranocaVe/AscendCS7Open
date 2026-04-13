# set custom compile options
if ("${CMAKE_BUILD_TYPE}x" STREQUAL "Debugx")
    add_ops_compile_options(ALL OPTIONS -g -O0)
endif()

add_ops_compile_options(ALL OPTIONS -I/usr/include/c++/12 -I/usr/include/c++/12/aarch64-openEuler-linux)

add_kernels_compile()
