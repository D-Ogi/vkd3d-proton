/* SPDX-License-Identifier: MIT
 *
 * Which cooperative matrix options the shader translator is given.
 *
 * The engine hands dxil-spirv one option per capability the target Vulkan device has. An option the
 * converter does not know is a compile failure, so the engine asks for an option only when the target
 * extensions of the device carry the capability. The decision is per device, not per shader. It is
 * pure, and lives here so that a test can cover it.
 */

#ifndef __VKD3D_COOPMAT_OPTIONS_H
#define __VKD3D_COOPMAT_OPTIONS_H

#include <stdbool.h>

/* Whether the engine must give dxil-spirv the cooperative matrix maintenance1 option at all.
 *
 * The option carries four sub-capabilities, and every one of them is false inside the converter until
 * the option sets it. An option with no sub-capability set therefore changes nothing. dxil-spirv marks
 * this option immediately deprecated and states that it will be removed, and the engine treats a
 * refused option as a compile failure. Handing over an option that asks for nothing would make every
 * shader compile fail on the day the option goes away, for a capability no shader uses.
 *
 * The parameters are the option's own fields, in the order the dxil-spirv header declares them, so that
 * a reader can check a call site against the structure. */
static inline bool vkd3d_coopmat_maintenance1_option_is_requested(bool reductions, bool conversions,
        bool per_element_operations, bool get_coordinate)
{
    return reductions || conversions || per_element_operations || get_coordinate;
}

#endif /* __VKD3D_COOPMAT_OPTIONS_H */
