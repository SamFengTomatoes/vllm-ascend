set(CURRENT_CMAKE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# Catlass include (K@K^T 用 BlockMmadTla)
set(CATLASS_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/catlass/include")
get_filename_component(CATLASS_INCLUDE_DIR_ABS ${CATLASS_INCLUDE_DIR} ABSOLUTE)

# moe/common 公共头 (BlockMmadTla 偏特化实现在此)
set(COMMON_KERNEL_UTILS_DIR "${CMAKE_SOURCE_DIR}/moe/common")
get_filename_component(COMMON_KERNEL_UTILS_DIR_ABS ${COMMON_KERNEL_UTILS_DIR} ABSOLUTE)

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        ascendc_chunk_kkt_def.cpp
    )
endif()

# OP_NAME = OpDef 子类名 (PascalCase), snake_case = ascendc_chunk_kkt
add_ops_compile_options(
    OP_NAME AscendcChunkKkt
    OPTIONS
        --cce-auto-sync=off
        -Wno-deprecated-declarations
        -I${CATLASS_INCLUDE_DIR_ABS}
        -I${COMMON_KERNEL_UTILS_DIR_ABS}
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE ascendc_chunk_kkt ACLNNTYPE aclnn_exclude)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CATLASS_INCLUDE_DIR_ABS}
    )
endif()
