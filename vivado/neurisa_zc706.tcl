# ================================================================================
# NeurISA - Vivado project, synthesis, implementation and bitstream for the ZC706
# ================================================================================
# usage (from the repository root, NEORV32 submodule checked out):
#   vivado -mode batch -source vivado/neurisa_zc706.tcl
# Outputs:
#   vivado/build/neurisa_zc706/               project (recreated on every run)
#   vivado/reports/*.rpt                      utilization, timing, power
#   vivado/build/neurisa_zc706/neurisa_zc706.runs/impl_1/neurisa_top.bit
# The earlier VHDL-only run in vivado/neurisa_zc706/ is left untouched.
#
# Mixed-language design:
#   NEORV32 core (VHDL)                  library neorv32, minus the CFU and CFS
#                                        templates that NeurISA replaces
#   rtl/neurisa/neorv32_*.vhd (VHDL)     bindings for the CFU and CFS slots
#   rtl/neurisa/*.v (Verilog)            NeurISA CFU and CNN accelerator
#   rtl/top/neurisa_soc.vhd (VHDL)       NEORV32 configuration
#   rtl/top/neurisa_top.v (Verilog)      board top level (clocking, LEDs, UART)
# ================================================================================

set project_name "neurisa_zc706"
set project_dir  "./vivado/build/${project_name}"
set report_dir   "./vivado/reports"
set part         "xc7z045ffg900-2"
set board        "xilinx.com:zc706:part0:1.4"

create_project ${project_name} ${project_dir} -part ${part} -force
if {[catch {set_property board_part ${board} [current_project]}]} {
  puts "INFO: ZC706 board files not installed; using the part only"
}
set_property target_language Verilog [current_project]

# ------------------------------------------------------------------------------
# NEORV32 core (VHDL-2008, library neorv32)
# ------------------------------------------------------------------------------
set core_files {}
foreach f [glob ./rtl/neorv32/rtl/core/*.vhd] {
  set name [file tail $f]
  if {$name ne "neorv32_cpu_alu_cfu.vhd" && $name ne "neorv32_cfs.vhd"} {
    lappend core_files $f
  }
}
add_files -fileset sources_1 $core_files
set_property library neorv32 [get_files $core_files]

# ------------------------------------------------------------------------------
# NeurISA: CFU / CFS bindings (VHDL) and logic (Verilog), library neorv32
# ------------------------------------------------------------------------------
set neurisa_files [list \
  ./rtl/neurisa/neorv32_cpu_alu_cfu.vhd \
  ./rtl/neurisa/neorv32_cfs.vhd \
  ./rtl/neurisa/neurisa_cfu.v \
  ./rtl/neurisa/neurisa_cfs_cnn.v \
  ./rtl/neurisa/cnn_controller.v \
  ./rtl/neurisa/cnn_conv_engine.v \
  ./rtl/neurisa/cnn_activation.v \
  ./rtl/neurisa/cnn_pool_engine.v ]
add_files -fileset sources_1 $neurisa_files
set_property library neorv32 [get_files $neurisa_files]

# ------------------------------------------------------------------------------
# processor configuration and board top level
# ------------------------------------------------------------------------------
add_files -fileset sources_1 [list ./rtl/top/neurisa_soc.vhd ./rtl/top/neurisa_top.v]
set_property top neurisa_top [current_fileset]
set_property file_type {VHDL 2008} [get_files *.vhd]

add_files -fileset constrs_1 ./vivado/constraints/zc706.xdc

# ------------------------------------------------------------------------------
# simulation sources (see vivado/sim.tcl)
# ------------------------------------------------------------------------------
add_files -fileset sim_1 [list ./tb/sim/cfu_tb.v ./tb/sim/cnn_cfs_tb.v]
set_property top cnn_cfs_tb [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]

update_compile_order -fileset sources_1

# ------------------------------------------------------------------------------
# synthesis and implementation
# ------------------------------------------------------------------------------
set_property strategy Flow_PerfOptimized_high [get_runs synth_1]
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]

launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
  puts "ERROR: synthesis failed"
  exit 1
}

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
  puts "ERROR: implementation failed"
  exit 1
}

# ------------------------------------------------------------------------------
# reports
# ------------------------------------------------------------------------------
open_run impl_1
file mkdir ${report_dir}
report_utilization -file ${report_dir}/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 6 -file ${report_dir}/utilization_hierarchical.rpt
report_timing_summary -file ${report_dir}/timing.rpt
report_power -file ${report_dir}/power.rpt

puts "NeurISA build complete"
puts "  bitstream: ${project_dir}/${project_name}.runs/impl_1/neurisa_top.bit"
puts "  reports:   ${report_dir}/"
