install(
  FILES __init__.py
  DESTINATION ${MOONCAKE_PYTHON_INSTALL_DIR}/_engram
  COMPONENT python)

install(
  DIRECTORY remote
  DESTINATION ${MOONCAKE_PYTHON_INSTALL_DIR}/_engram
  COMPONENT python
  FILES_MATCHING
  PATTERN "*.py"
  PATTERN "*.cpp"
  PATTERN "DEEP_EP_LICENSE"
  PATTERN "__pycache__" EXCLUDE)

if(USE_CUDA)
  add_subdirectory(local)
endif()

if(USE_MEMFABRIC AND TARGET memory_engine)
  nanobind_add_module(_engram_memory ${MOONCAKE_NANOBIND_ABI} memory_engine.cpp)
  target_link_libraries(_engram_memory PRIVATE memory_engine ascendcl)
  set_target_properties(_engram_memory PROPERTIES INSTALL_RPATH "$ORIGIN")
  install(TARGETS _engram_memory
          LIBRARY DESTINATION ${MOONCAKE_PYTHON_INSTALL_DIR} COMPONENT python)
  install(
    FILES $<TARGET_FILE:memory_engine> $<TARGET_FILE:tent_shared>
          $<TARGET_FILE:tent_metrics>
    DESTINATION ${MOONCAKE_PYTHON_INSTALL_DIR}
    COMPONENT python)
endif()
