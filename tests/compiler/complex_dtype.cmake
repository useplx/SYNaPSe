execute_process(
  COMMAND "${compile}" "${vmfb}" "${devices}"
  RESULT_VARIABLE compile_result
  OUTPUT_VARIABLE compile_output
  ERROR_VARIABLE compile_diagnostic
)

if(NOT compile_result EQUAL 0)
  message(FATAL_ERROR "complex dtype compilation failed: ${compile_diagnostic}")
endif()

execute_process(
  COMMAND "${dump}" --output=metadata "${vmfb}"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE metadata
  ERROR_VARIABLE diagnostic
)

if(NOT result EQUAL 0)
  message(FATAL_ERROR "iree-dump-module failed: ${diagnostic}")
endif()

if(NOT metadata MATCHES "ops_complex_c64" OR
   NOT metadata MATCHES "ops_complex_c128" OR
   NOT metadata MATCHES "complex<f32>" OR
   NOT metadata MATCHES "complex<f64>")
  message(FATAL_ERROR "compiled VMFB does not preserve c64 and c128 signatures")
endif()
