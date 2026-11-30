# Vitis HLS 2023.2 build for the dataflow design, variant df_v1 (float, per-layer engines, DATAFLOW).
# UNTESTED: written on a machine without Vitis. The first person to run it: fix problems and log them in
# dataflow/docs/handoff/.
#
# Run from the repo root (same part and clock as every team variant):
#   vitis_hls -f dataflow/scripts/df_v1.tcl                           # csim + csynth
#   STEPS="csim csynth cosim" vitis_hls -f dataflow/scripts/df_v1.tcl   # cosim always together with csynth (solution is reset each run)
#   (Windows: cmd /c "set STEPS=csynth&& <Xilinx>\Vitis_HLS\2023.2\bin\vitis_hls.bat -f dataflow/scripts/df_v1.tcl")
# Output: dataflow/build/df_v1/ (ignored by dataflow/.gitignore).
#
# Note: Vitis uses its own <hls_stream.h>; dataflow/native/ is only for the g++ build. The threaded
# options of the testbench are native-only, so csim runs the plain sequential check.

set variant  df_v1
set part     xck26-sfvc784-2LV-c
set period   10    ;# ns -> 100 MHz, identical to the team's variants

set repo  [file normalize [pwd]]
set data  "$repo/data"
set steps [expr {[info exists ::env(STEPS)] ? $::env(STEPS) : "csim csynth"}]

open_project -reset "dataflow/build/$variant"
set_top df_top
add_files    "dataflow/src/df_top.cpp" -cflags "-std=c++14"
add_files -tb "dataflow/tb/tb_dataflow.cpp" -cflags "-std=c++14 -Wno-unknown-pragmas"

open_solution -reset "solution" -flow_target vivado
set_part $part
create_clock -period $period -name default

# Only the loops we pipeline explicitly are pipelined (same policy as v0, so the comparison is controlled).
config_compile -pipeline_loops 0

if {[lsearch $steps csim] >= 0} {
    csim_design -argv "$data --n-golden 10"
}
if {[lsearch $steps csynth] >= 0} {
    csynth_design
}
if {[lsearch $steps cosim] >= 0} {
    # Dataflow is fast enough that 2 images are practical; 2 images also show the per-image interval.
    cosim_design -argv "$data --n-golden 2" -trace_level none
}
if {[lsearch $steps export] >= 0} {
    export_design -format ip_catalog
}
exit
