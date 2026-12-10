add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        mega_gdn_decode_strided_batch_v2_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME MegaGdnDecodeStridedBatchV2
    OPTIONS --cce-auto-sync=on
            -Wno-deprecated-declarations
            -Wno-error
            -I${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/pto-isa/include
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE mega_gdn_decode_strided_batch_v2 ACLNNTYPE aclnn)
endif()
