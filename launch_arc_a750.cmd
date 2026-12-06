@echo off
rem Intel Arc A750 (8 GB) launcher: the fork's Arc A580 profile (Series S, XeSS Performance, no ray tracing)
rem plus the mesh-rest fix (see ARC_A750_NOTES.md). Usage:
rem   launch_arc_a750.cmd "X:\path\to\game_scarlett_master.exe"
rem   launch_arc_a750.cmd --prebuild-all "X:\path\to\game_scarlett_master.exe"   (full shader pre-build)
rem Unbind mesh pipelines before other work is recorded; without it the A750 hung (0x887A0006) after ~2 min.
if not defined VICTORY_MESH_REST set "VICTORY_MESH_REST=draw"
call "%~dp0launch_arc_a580.cmd" %*
