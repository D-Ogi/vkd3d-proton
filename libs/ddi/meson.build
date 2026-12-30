# Copyright (c) 2026 D-Ogi
# SPDX-License-Identifier: LGPL-2.1-or-later
# amdgpu_wddm_vkd3d.dll: vkd3d-proton as the engine behind the BC-250 system D3D12 user-mode driver
# (bc250_vkd3d_engine.h). Built only with -Denable_ddi_engine=true, on Windows.

# The engine is loaded into every D3D12 process: its C runtime is linked statically, so that it needs no
# VC++ runtime on the machine and shares no CRT state with the application.
if vkd3d_compiler.get_argument_syntax() == 'msvc'
  if get_option('b_vscrt') not in [ 'mt', 'static_from_buildtype' ]
    error('enable_ddi_engine needs the static C runtime: -Db_vscrt=mt')
  endif
endif

vkd3d_dll_entry_link_with = []
vkd3d_dll_entry_link_args = []
if vkd3d_compiler.get_argument_syntax() == 'msvc'
  vkd3d_dll_entry_lib = static_library('vkd3d_wddm2_dll_entry', 'vkd3d_dll_entry.c',
    install : false)
  vkd3d_dll_entry_link_with = [ vkd3d_dll_entry_lib ]
  if host_machine.cpu_family() == 'x86'
    vkd3d_dll_entry_link_args = [ '/ENTRY:vkd3d_wddm2_dll_entry@12' ]
  else
    vkd3d_dll_entry_link_args = [ '/ENTRY:vkd3d_wddm2_dll_entry' ]
  endif
endif

amdgpu_wddm_vkd3d_lib = shared_library('amdgpu_wddm_vkd3d', 'ddi_engine.c',
  name_prefix         : '',
  dependencies        : [ vkd3d_dep ],
  link_with           : vkd3d_dll_entry_link_with,
  link_args           : vkd3d_dll_entry_link_args,
  include_directories : vkd3d_private_includes,
  install             : true,
  vs_module_defs      : 'amdgpu_wddm_vkd3d.def')

# The test uses the SDK's d3d12.h and dxgi1_6.h, not vkd3d-proton's own D3D12 headers, as the shell will.
amdgpu_wddm_vkd3d_test = executable('amdgpu_wddm_vkd3d_engine_test', 'engine_test.c',
  include_directories : vkd3d_external_includes,
  dependencies        : [ vkd3d_compiler.find_library('dxgi'), vkd3d_compiler.find_library('psapi'),
                          vkd3d_compiler.find_library('bcrypt') ],
  install             : false)

# The disk cache decisions (ddi_cache_policy.h) and libvkd3d's file calls on a non-ANSI path; no GPU.
amdgpu_wddm_vkd3d_cache_test = executable('amdgpu_wddm_vkd3d_cache_policy_test', 'cache_policy_test.c',
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_common_dep ],
  install             : false)
test('ddi-cache-policy', amdgpu_wddm_vkd3d_cache_test, timeout : 30)

# The admission rules of the pipeline compile limiter and the V14 private data (BD-226); no GPU, no device.
amdgpu_wddm_vkd3d_admission_test = executable('amdgpu_wddm_vkd3d_compile_admission_test', 'compile_admission_test.c',
  include_directories : vkd3d_private_includes,
  install             : false)
test('ddi-compile-admission', amdgpu_wddm_vkd3d_admission_test, timeout : 30)

# The LUID search of ddi_physical_device.h and the step its miss report names (BD-331); no GPU, no driver.
amdgpu_wddm_vkd3d_physical_device_test = executable('amdgpu_wddm_vkd3d_physical_device_test', 'physical_device_test.c',
  include_directories : vkd3d_private_includes,
  install             : false)
test('ddi-physical-device', amdgpu_wddm_vkd3d_physical_device_test, timeout : 30)

# The placement rule of a texture on a CPU-visible heap (vkd3d_cpu_visible_texture.h, V16); no GPU, no device.
amdgpu_wddm_vkd3d_cpu_visible_texture_test = executable('amdgpu_wddm_vkd3d_cpu_visible_texture_test',
  'cpu_visible_texture_test.c',
  include_directories : vkd3d_private_includes,
  install             : false)
test('ddi-cpu-visible-texture', amdgpu_wddm_vkd3d_cpu_visible_texture_test, timeout : 30)

# Shader translation has no Vulkan/device dependency and runs in both driver flavours.
amdgpu_wddm_vkd3d_shader_test = executable('amdgpu_wddm_vkd3d_shader_test', 'engine_test_shader.c',
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-shader-compile', amdgpu_wddm_vkd3d_shader_test, timeout : 30)

# The rasterizer discard rule of a graphics pipeline (vkd3d_rasterizer_discard.h, BD-433); no GPU, no device.
amdgpu_wddm_vkd3d_rasterizer_discard_test = executable('amdgpu_wddm_vkd3d_rasterizer_discard_test',
  'rasterizer_discard_test.c',
  include_directories : vkd3d_private_includes,
  install             : false)
test('ddi-rasterizer-discard', amdgpu_wddm_vkd3d_rasterizer_discard_test, timeout : 30)

# The B8G8R8X8_* blend factor rewrite rule (vkd3d_blend_no_alpha.h, BD-457); no GPU, no device.
amdgpu_wddm_vkd3d_blend_no_alpha_test = executable('amdgpu_wddm_vkd3d_blend_no_alpha_test',
  'blend_no_alpha_test.c',
  include_directories : vkd3d_private_includes,
  install             : false)
test('ddi-blend-no-alpha', amdgpu_wddm_vkd3d_blend_no_alpha_test, timeout : 30)

# BD-480 IO signature matching and BD-482 GS InputPatch<1..32> / synthetic TCS+TES / VS+SO tests; no GPU.
amdgpu_wddm_vkd3d_patch_so_test = executable('amdgpu_wddm_vkd3d_patch_so_test',
  'patch_so_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-patch-so', amdgpu_wddm_vkd3d_patch_so_test, timeout : 30)

# BD-495 RT indirect DGC command signature, layout/tokens, and ExecuteIndirect tests; no GPU.
amdgpu_wddm_vkd3d_rt_dgc_test = executable('amdgpu_wddm_vkd3d_rt_dgc_test',
  'rt_dgc_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-rt-dgc', amdgpu_wddm_vkd3d_rt_dgc_test, timeout : 30)

# BD-496 State Object Creation collections, renaming, deferral, and NULL guard tests; no GPU.
amdgpu_wddm_vkd3d_rt_so_test = executable('amdgpu_wddm_vkd3d_rt_so_test',
  'rt_so_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-rt-so', amdgpu_wddm_vkd3d_rt_so_test, timeout : 30)

# BD-500 AtomicCopyBufferUINT/UINT64 SPIR-V, pipelines, barriers, predication, and COPY queue tests; no GPU.
amdgpu_wddm_vkd3d_atomic_copy_test = executable('amdgpu_wddm_vkd3d_atomic_copy_test',
  'atomic_copy_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-atomic-copy', amdgpu_wddm_vkd3d_atomic_copy_test, timeout : 30)

# BD-501 PIPELINE_STATISTICS1 and meshShaderQueries paired query heap tests; no GPU.
amdgpu_wddm_vkd3d_pipeline_stats1_test = executable('amdgpu_wddm_vkd3d_pipeline_stats1_test',
  'pipeline_stats1_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-pipeline-stats1', amdgpu_wddm_vkd3d_pipeline_stats1_test, timeout : 30)

# Batch 17 G5: Programmable Sample Positions Tier 1, View Instancing, deferred clears,
# CopyTiles hardening, and SW VRS Tier 1 contract plumbing; no GPU.
amdgpu_wddm_vkd3d_batch17_g5_test = executable('amdgpu_wddm_vkd3d_batch17_g5_test',
  'batch17_g5_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-batch17-g5', amdgpu_wddm_vkd3d_batch17_g5_test, timeout : 30)

# Batch 18: Planar YUV (NV12/P010/P016) CPU-visible surface query and create-time checks; no GPU.
amdgpu_wddm_vkd3d_batch18_planar_surface_test = executable('amdgpu_wddm_vkd3d_batch18_planar_surface_test',
  'batch18_planar_surface_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-batch18-planar-surface', amdgpu_wddm_vkd3d_batch18_planar_surface_test, timeout : 30)

# Root descriptor accesses that need a buffer size, against the descriptor heap mappings of real root signatures
# and the legacy translation; no GPU.
amdgpu_wddm_vkd3d_root_descriptor_size_query_test = executable('amdgpu_wddm_vkd3d_root_descriptor_size_query_test',
  'root_descriptor_size_query_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-root-descriptor-size-query', amdgpu_wddm_vkd3d_root_descriptor_size_query_test, timeout : 30)

# Root signature cost limits of the API and of the DDI engine, the parameter masks above index 63 and the root
# argument block; no GPU.
amdgpu_wddm_vkd3d_root_cost_test = executable('amdgpu_wddm_vkd3d_root_cost_test',
  'root_cost_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-root-cost', amdgpu_wddm_vkd3d_root_cost_test, timeout : 30)

# BD-572: Index buffer format vs strip cut value and VK_EXT_primitive_restart_index ordering; no GPU.
amdgpu_wddm_vkd3d_strip_cut_test = executable('amdgpu_wddm_vkd3d_strip_cut_test',
  'strip_cut_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-strip-cut', amdgpu_wddm_vkd3d_strip_cut_test, timeout : 30)

# 4a5f233e: Deferred clear flush and post-flush synchronization across copies, resolves, and barriers; no GPU.
amdgpu_wddm_vkd3d_deferred_clear_sync_test = executable('amdgpu_wddm_vkd3d_deferred_clear_sync_test',
  'deferred_clear_sync_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-deferred-clear-sync', amdgpu_wddm_vkd3d_deferred_clear_sync_test, timeout : 30)

# BD-560: Inline virtual query multi-RP segment lifecycle and interleaved ResolveQueryData; no GPU.
amdgpu_wddm_vkd3d_inline_query_lifecycle_test = executable('amdgpu_wddm_vkd3d_inline_query_lifecycle_test',
  'inline_query_lifecycle_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-inline-query-lifecycle', amdgpu_wddm_vkd3d_inline_query_lifecycle_test, timeout : 30)

# BD-574 #4: Legacy ALIASING barrier GPU-only sync for committed/placed resources, BEGIN/END_ONLY, and all queues; no GPU.
amdgpu_wddm_vkd3d_aliasing_barrier_test = executable('amdgpu_wddm_vkd3d_aliasing_barrier_test',
  'aliasing_barrier_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-aliasing-barrier', amdgpu_wddm_vkd3d_aliasing_barrier_test, timeout : 30)

# BD-558: CopyTiles and GetResourceTiling on non-reserved Placed/Committed 64KB-swizzled 2D/3D textures; no GPU.
amdgpu_wddm_vkd3d_placed_copy_tiles_test = executable('amdgpu_wddm_vkd3d_placed_copy_tiles_test',
  'placed_copy_tiles_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-placed-copy-tiles', amdgpu_wddm_vkd3d_placed_copy_tiles_test, timeout : 30)

# BD-506 Layer B: Engine ABI 1.15 timestamps, bundle timestamp replay, and annotated ExecuteCommandLists; no GPU.
amdgpu_wddm_vkd3d_history_markers_test = executable('amdgpu_wddm_vkd3d_history_markers_test',
  'history_markers_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-history-markers', amdgpu_wddm_vkd3d_history_markers_test,
  args                : [ amdgpu_wddm_vkd3d_lib ],
  timeout             : 30)

# Shader Model 6.10 baseline and Agility SDK 1.621 caps, BLAS position fetch, DebugBreak, and
# GroupSharedLimit validation; no GPU.
amdgpu_wddm_vkd3d_sm610_baseline_test = executable('amdgpu_wddm_vkd3d_sm610_baseline_test',
  'sm610_baseline_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-sm610-baseline', amdgpu_wddm_vkd3d_sm610_baseline_test, timeout : 30)

# HLSL Linear Algebra: the cooperative matrix capability cache that the tier decision and the
# FSR4 / AGS WMMA gate read, the retail 1.621 Linear Algebra IDL contract, the per-IP tier decision,
# the two capability queries and the conversion destination layout; no GPU, no device.
amdgpu_wddm_vkd3d_sm610_linalg_test = executable('amdgpu_wddm_vkd3d_sm610_linalg_test',
  'sm610_linalg_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-sm610-linalg', amdgpu_wddm_vkd3d_sm610_linalg_test,
  args                : [ amdgpu_wddm_vkd3d_lib ],
  timeout             : 30)

# BD-579 (RelaxedCasting R16_UINT/R16_SINT depth formats & CheckFormatSupport comparison guard) and
# BD-581 (VK_EXT_descriptor_heap MaxSamplerDescriptorHeapSize custom border color bank cap); no GPU.
amdgpu_wddm_vkd3d_relaxed_cast_sampler_heap_test = executable('amdgpu_wddm_vkd3d_relaxed_cast_sampler_heap_test',
  'relaxed_cast_sampler_heap_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-relaxed-cast-sampler-heap', amdgpu_wddm_vkd3d_relaxed_cast_sampler_heap_test, timeout : 30)

# BD-474 & BD-583: Effective SampleMask for attachment-free single-sample UAV-only and TIR pipelines; no GPU.
amdgpu_wddm_vkd3d_sample_mask_test = executable('amdgpu_wddm_vkd3d_sample_mask_test',
  'sample_mask_test.c',
  include_directories : vkd3d_private_includes,
  install             : false)
test('ddi-sample-mask', amdgpu_wddm_vkd3d_sample_mask_test, timeout : 30)
test('ddi-sample-mask-negative-control', amdgpu_wddm_vkd3d_sample_mask_test,
  args : [ '--negative-control' ], timeout : 30)

# Wave 1A + 1C: Inline barrier_batch overflow/OOM, SetPipelineState VS<->MS pure_heap_push, and ExecuteIndirect fast path; no GPU.
amdgpu_wddm_vkd3d_barrier_batch_and_indirect_fastpath_test = executable('amdgpu_wddm_vkd3d_barrier_batch_and_indirect_fastpath_test',
  'barrier_batch_and_indirect_fastpath_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-barrier-batch-and-indirect-fastpath', amdgpu_wddm_vkd3d_barrier_batch_and_indirect_fastpath_test, timeout : 30)

# Wave 5B: Inline retirement idle-queue/zero-pending skips, trylock, and lock-free memory transfer fast paths; no GPU.
amdgpu_wddm_vkd3d_inline_retire_fastpath_test = executable('amdgpu_wddm_vkd3d_inline_retire_fastpath_test',
  'inline_retire_fastpath_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-inline-retire-fastpath', amdgpu_wddm_vkd3d_inline_retire_fastpath_test, timeout : 30)

# P010 Rev 4 Phase 1 Fast-Path 1E: Coalesced vkCmdPushDataEXT and single-branch fast draw path; no GPU.
amdgpu_wddm_vkd3d_fast_draw_push_data_test = executable('amdgpu_wddm_vkd3d_fast_draw_push_data_test',
  'fast_draw_push_data_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-fast-draw-push-data', amdgpu_wddm_vkd3d_fast_draw_push_data_test, timeout : 30)

# Design B Part 2: Per-VkQueue inter-submit pipeline sync opt-in, barrier_command_buffer elision,
# fallback copy-queue cross-queue serialization, and cross-queue Wait/Signal preservation; no GPU.
amdgpu_wddm_vkd3d_queue_pipeline_sync_test = executable('amdgpu_wddm_vkd3d_queue_pipeline_sync_test',
  'queue_pipeline_sync_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-queue-pipeline-sync', amdgpu_wddm_vkd3d_queue_pipeline_sync_test, timeout : 30)

# GPU-Bound Perf #5a: Inline clear renderArea/stencil-only guards and explicit pre-rasterization stage
# expansion with srcStageMask-only TASK_SHADER_BIT_EXT gating; no GPU, no device.
amdgpu_wddm_vkd3d_clear_dsv_and_stage_narrow_test = executable('amdgpu_wddm_vkd3d_clear_dsv_and_stage_narrow_test',
  'clear_dsv_and_stage_narrow_test.c',
  include_directories : vkd3d_private_includes,
  install             : false)
test('ddi-clear-dsv-and-stage-narrow', amdgpu_wddm_vkd3d_clear_dsv_and_stage_narrow_test, timeout : 30)

# UAV primary VkImageMemoryBarrier2 emission (explicit UAV + cross-submit tracker) and deadlock guard; no GPU.
amdgpu_wddm_vkd3d_uav_primary_barrier_test = executable('amdgpu_wddm_vkd3d_uav_primary_barrier_test',
  'uav_primary_barrier_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-uav-primary-barrier', amdgpu_wddm_vkd3d_uav_primary_barrier_test, timeout : 30)

# Static POINT sampler feedback SPIR-V specialization and PSO cache isolation; no GPU.
amdgpu_wddm_vkd3d_static_sampler_feedback_cache_test = executable(
  'amdgpu_wddm_vkd3d_static_sampler_feedback_cache_test',
  'static_sampler_feedback_cache_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-static-sampler-feedback-cache', amdgpu_wddm_vkd3d_static_sampler_feedback_cache_test, timeout : 30)

# Work Graphs input sharing validation for read-only, plain RW, and RW-tracked node inputs; no GPU.
amdgpu_wddm_vkd3d_wg_share_input_test = executable(
  'amdgpu_wddm_vkd3d_wg_share_input_test',
  'wg_share_input_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-wg-share-input', amdgpu_wddm_vkd3d_wg_share_input_test, timeout : 30)

# P026.1 Variant 1 work graph layout, 64-bit W_unit, empty records, and 8-byte StartAddress; no GPU.
amdgpu_wddm_vkd3d_wg_v1_layout_test = executable('amdgpu_wddm_vkd3d_wg_v1_layout_test',
  'workgraph_v1_layout_test.c', vkd3d_build, vkd3d_version,
  include_directories : vkd3d_private_includes,
  dependencies        : [ vkd3d_dep, dxil_spirv_dep ],
  install             : false)
test('ddi-wg-v1-layout', amdgpu_wddm_vkd3d_wg_v1_layout_test, timeout : 30)

# Process-termination DLL_PROCESS_DETACH entry wrapper RED->GREEN deadlock test,
# shipped engine DLL smoke, and two-process shader disk cache durability test; no GPU.
if vkd3d_compiler.get_argument_syntax() == 'msvc'
  vkd3d_dll_detach_helper_unpatched = shared_library('vkd3d_dll_detach_helper_unpatched',
    'dll_detach_test_helper.c',
    name_prefix : '',
    install     : false)
  vkd3d_dll_detach_helper_patched = shared_library('vkd3d_dll_detach_helper_patched',
    'dll_detach_test_helper.c',
    name_prefix : '',
    link_with   : vkd3d_dll_entry_link_with,
    link_args   : vkd3d_dll_entry_link_args,
    install     : false)
  amdgpu_wddm_vkd3d_dll_detach_test = executable('amdgpu_wddm_vkd3d_dll_detach_test',
    'dll_detach_test.c', vkd3d_build, vkd3d_version,
    include_directories : vkd3d_private_includes,
    dependencies        : [ vkd3d_dep, vkd3d_shader_dep, dxil_spirv_dep ],
    install             : false)
  test('ddi-dll-detach', amdgpu_wddm_vkd3d_dll_detach_test,
    args    : [ amdgpu_wddm_vkd3d_lib, vkd3d_dll_detach_helper_patched, vkd3d_dll_detach_helper_unpatched ],
    timeout : 30)
endif
