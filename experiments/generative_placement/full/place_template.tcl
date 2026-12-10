# Placement-only flow for the ChipDiffusion pilot. Floorplan and placement settings follow the routing study
# (routing_dsb_20261107/scripts/pnr_template.tcl, configs/physical.json: utilization 0.6, density 0.7); no routing.
# Substituted by place.py: NETLIST TOP OUTDIR UTIL DENSITY SEED
set platform /opt/OpenROAD-flow-scripts/flow/platforms/nangate45
read_lef $platform/lef/NangateOpenCellLibrary.tech.lef
read_lef $platform/lef/NangateOpenCellLibrary.macro.mod.lef
read_liberty $platform/lib/NangateOpenCellLibrary_typical.lib
read_verilog {NETLIST}
link_design {TOP}
set block [ord::get_db_block]
set dbu [expr double([$block getDbUnitsPerMicron])]
set area 0
foreach inst [$block getInsts] { set m [$inst getMaster]; set area [expr $area + double([$m getWidth]) * [$m getHeight]] }
set core_side [expr max(10.0, sqrt($area / $dbu / $dbu / {UTIL}))]
set ios [llength [$block getBTerms]]
set space [expr max(2.0, (0.42 * $ios / 4.0 - $core_side) / 2.0 + 1.0)]
set die [expr $core_side + 2 * $space]
puts "ELDA_FLOOR core_side=$core_side space=$space die=$die ios=$ios cell_area_um2=[expr $area/$dbu/$dbu] insts=[llength [$block getInsts]]"
initialize_floorplan -die_area "0 0 $die $die" -core_area "$space $space [expr $space + $core_side] [expr $space + $core_side]" -site FreePDK45_38x28_10R_NP_162NW_34O
source $platform/make_tracks.tcl
place_pins -hor_layers metal3 -ver_layers metal2 -random -random_seed {SEED}
global_placement -density {DENSITY}
detailed_placement
check_placement
write_def {OUTDIR}/placed.def
# Plain-text dump (all coordinates in microns): cells, IO pins, nets with absolute pin centres.
set fh [open {OUTDIR}/placement_dump.txt w]
set die_box [$block getDieArea]
puts $fh "D [expr [$die_box xMin]/$dbu] [expr [$die_box yMin]/$dbu] [expr [$die_box xMax]/$dbu] [expr [$die_box yMax]/$dbu]"
foreach inst [$block getInsts] {
  set m [$inst getMaster]; set b [$inst getBBox]
  puts $fh "I [$inst getName] [$m getName] [expr [$b xMin]/$dbu] [expr [$b yMin]/$dbu] [expr [$m getWidth]/$dbu] [expr [$m getHeight]/$dbu] [$inst getOrient]"
}
foreach bt [$block getBTerms] {
  set bb [$bt getBBox]
  puts $fh "P [$bt getName] [$bt getIoType] [expr ([$bb xMin]+[$bb xMax])/2.0/$dbu] [expr ([$bb yMin]+[$bb yMax])/2.0/$dbu]"
}
foreach net [$block getNets] {
  set st [$net getSigType]
  if {$st == "POWER" || $st == "GROUND"} { continue }
  set line "N [$net getName]"
  foreach it [$net getITerms] {
    set mt [$it getMTerm]; set bb [$it getBBox]
    append line " [[$it getInst] getName]:[$mt getName]:[$mt getIoType]:[expr ([$bb xMin]+[$bb xMax])/2.0/$dbu]:[expr ([$bb yMin]+[$bb yMax])/2.0/$dbu]"
  }
  foreach bt [$net getBTerms] {
    set bb [$bt getBBox]
    append line " PIN:[$bt getName]:[$bt getIoType]:[expr ([$bb xMin]+[$bb xMax])/2.0/$dbu]:[expr ([$bb yMin]+[$bb yMax])/2.0/$dbu]"
  }
  puts $fh $line
}
close $fh
puts "ELDA_PLACE_DONE"
exit
