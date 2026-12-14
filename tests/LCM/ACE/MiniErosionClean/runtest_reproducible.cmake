# Serial/parallel REPRODUCIBILITY driver (GitHub #128).
#
# Runs the reproducible-assembly erosion case in serial and on MPIMNP ranks,
# merges the per-rank Exodus output with epu, and requires the two results to
# be identical: exodiff with an absolute tolerance of zero on every variable,
# every time step and the coordinates.
#
# Expected variables:
#   SERIAL_PROG      - serial Albany
#   PARALLEL_PROG    - mpirun-wrapped Albany
#   TEST_ARGS        - input yaml (coupled_reproducible.yaml)
#   MPIMNP           - number of ranks
#   SEACAS_EPU       - path to epu
#   SEACAS_EXODIFF   - path to exodiff
#   OUTPUT_FILENAME  - exodus base name (reproducible.e)

if(NOT SEACAS_EPU)
  message(FATAL_ERROR "Cannot find epu")
endif()
if(NOT SEACAS_EXODIFF)
  message(FATAL_ERROR "Cannot find exodiff")
endif()

set(SERIAL_FILENAME serial_${OUTPUT_FILENAME})
file(GLOB OLD_OUTPUT ${OUTPUT_FILENAME} ${OUTPUT_FILENAME}.* ${SERIAL_FILENAME})
if(OLD_OUTPUT)
  file(REMOVE ${OLD_OUTPUT})
endif()

# 1. Serial run.
message("Running the command:")
message("${SERIAL_PROG} ${TEST_ARGS}")
execute_process(COMMAND ${SERIAL_PROG} ${TEST_ARGS} RESULT_VARIABLE HAD_ERROR)
if(HAD_ERROR)
  message(FATAL_ERROR "Serial Albany didn't run: test failed")
endif()
file(RENAME ${OUTPUT_FILENAME} ${SERIAL_FILENAME})

# 2. Parallel run, merged with epu.
message("Running the command:")
message("${PARALLEL_PROG} ${TEST_ARGS}")
execute_process(COMMAND ${PARALLEL_PROG} ${TEST_ARGS} RESULT_VARIABLE HAD_ERROR)
if(HAD_ERROR)
  message(FATAL_ERROR "Parallel Albany didn't run: test failed")
endif()
set(EPU_COMMAND ${SEACAS_EPU} -auto ${OUTPUT_FILENAME}.${MPIMNP}.0)
message("Running the command:")
message("${EPU_COMMAND}")
execute_process(COMMAND ${EPU_COMMAND} RESULT_VARIABLE HAD_ERROR)
if(HAD_ERROR)
  message(FATAL_ERROR "epu failed")
endif()

# 3. Identical results.
set(EXODIFF_TEST ${SEACAS_EXODIFF} -absolute -tolerance 0 -Floor 0 -coordinate_tolerance 0 ${SERIAL_FILENAME} ${OUTPUT_FILENAME})
message("Running the command:")
message("${EXODIFF_TEST}")
execute_process(COMMAND ${EXODIFF_TEST} RESULT_VARIABLE HAD_ERROR)
if(HAD_ERROR)
  message(FATAL_ERROR "Serial and parallel results differ: test failed")
endif()
