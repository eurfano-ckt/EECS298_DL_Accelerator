# Vitis HLS 2023.2 build for any dataflow variant (same part and clock as the baseline).
#   df_v1  : float, the "Dataflow" design (df_config.h)
#   df_v1b : float, OG >= 8 config (df_config_v1b.h): the II=2 fix (not synthesized)
#   df_v2  : fixed point, mixed precision (df2_qparams.h) + the df_v1b config: "Dataflow + MP"
#
# Run from the repo root:
#   VARIANT=df_v2 STEPS="csim csynth" vitis_hls -f dataflow/scripts/df.tcl
#   VARIANT=df_v2 STEPS="csynth cosim" vitis_hls -f dataflow/scripts/df.tcl    # cosim always WITH csynth
#   Windows: cmd /c "set VARIANT=df_v2&& set STEPS=csim csynth&& <Xilinx>\Vitis_HLS\2023.2\bin\vitis_hls.bat -f dataflow/scripts/df.tcl"
# Output: dataflow/build/<variant>/solution/syn/report/<top>_csynth.rpt
#
# Reports of the synthesized designs: results/dataflow/ (df_v1), results/dataflow_mp/ (df_v2).

set part   xck26-sfvc784-2LV-c
set period 10    ;# ns -> 100 MHz

set variant [expr {[info exists ::env(VARIANT)] ? $::env(VARIANT) : "df_v1"}]
set steps   [expr {[info exists ::env(STEPS)] ? $::env(STEPS) : "csim csynth"}]
set repo    [file normalize [pwd]]
set data    "$repo/data"

switch $variant {
    df_v1  { set top df_top;  set src dataflow/src/df_top.cpp;  set tb dataflow/tb/tb_dataflow.cpp; set cf "-std=c++14" }
    df_v1b { set top df_top;  set src dataflow/src/df_top.cpp;  set tb dataflow/tb/tb_dataflow.cpp; set cf "-std=c++14 -DDF_CFG_V1B" }
    df_v2  { set top df2_top; set src dataflow/src/df2_top.cpp; set tb dataflow/tb/tb_df2.cpp;      set cf "-std=c++14" }
    default { puts "unknown VARIANT $variant (df_v1, df_v1b, df_v2)"; exit 1 }
}
puts "variant $variant, steps: $steps"

open_project -reset "dataflow/build/$variant"
set_top $top
add_files     $src -cflags $cf
add_files -tb $tb  -cflags "$cf -Wno-unknown-pragmas"

open_solution -reset "solution" -flow_target vivado
set_part $part
create_clock -period $period -name default
config_compile -pipeline_loops 0

if {[lsearch $steps csim] >= 0} {
    csim_design -argv "$data --n-golden 10"
}
if {[lsearch $steps csynth] >= 0} {
    csynth_design
}
if {[lsearch $steps cosim] >= 0} {
    cosim_design -argv "$data --n-golden 2" -trace_level none
}
if {[lsearch $steps export] >= 0} {
    export_design -format ip_catalog
}
exit
