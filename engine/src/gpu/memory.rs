// SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
//! The operator identifies HBM hardware. Neither Vulkan nor Metal identifies
//! the DRAM technology. Only use telemetry from the selected physical adapter.
use super::{invalid, w};
use std::io;

#[derive(Debug, Clone, Copy)]
struct Heap {
    budget: u64,
    used: u64,
}
impl Heap {
    fn safe_bytes(self) -> u64 {
        self.budget.saturating_sub(self.used).saturating_sub(
            ((self.budget as u128 * (100 - hyperl_memory::ceiling(80)) as u128).div_ceil(100))
                as u64,
        )
    }
}
fn admit(heap: Option<Heap>, dedicated: bool, hbm: bool, bytes: u64) -> io::Result<()> {
    if hbm && (!dedicated || heap.is_none()) {
        return Err(invalid(
            "HBM requires a dedicated adapter with live device memory telemetry",
        ));
    }
    // Small compatibility jobs still require a host reservation and the
    // operator's explicit tensor budget on devices without a telemetry API.
    let safe = heap
        .map(Heap::safe_bytes)
        .unwrap_or(32 * hyperl_memory::MIB);
    if bytes > safe {
        return Err(invalid("insufficient device memory after reserve"));
    }
    Ok(())
}

pub(super) fn check(
    adapter: &w::Adapter,
    device: &w::Device,
    hbm: bool,
    bytes: u64,
) -> io::Result<()> {
    let dedicated = adapter.get_info().device_type == w::DeviceType::DiscreteGpu;
    admit(observe(adapter, device), dedicated, hbm, bytes)
}

#[cfg(target_os = "macos")]
fn observe(_: &w::Adapter, device: &w::Device) -> Option<Heap> {
    // SAFETY: read-only counters under the device lock, no handle escapes.
    unsafe {
        device.as_hal::<w::hal::api::Metal, _, _>(|raw| {
            let native = raw?.raw_device().lock();
            let budget = native.recommended_max_working_set_size();
            (budget > 0).then(|| Heap {
                budget,
                used: native.current_allocated_size() as u64,
            })
        })
    }
}

#[cfg(any(target_os = "linux", target_os = "windows", target_os = "android"))]
fn observe(adapter: &w::Adapter, _: &w::Device) -> Option<Heap> {
    use ash::vk;
    // SAFETY: query the parent instance of this live adapter synchronously.
    // Only request the budget extension when the driver advertises it.
    unsafe {
        adapter.as_hal::<w::hal::api::Vulkan, _, _>(|raw| {
            let raw = raw?;
            let shared = raw.shared_instance();
            if shared.instance_api_version() < vk::API_VERSION_1_1 {
                return None;
            }
            let instance = shared.raw_instance();
            let physical = raw.raw_physical_device();
            let extensions = instance
                .enumerate_device_extension_properties(physical)
                .ok()?;
            if !extensions
                .iter()
                .any(|e| e.extension_name_as_c_str().ok() == Some(ash::ext::memory_budget::NAME))
            {
                return None;
            }
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut data = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            instance.get_physical_device_memory_properties2(physical, &mut data);
            let props = data.memory_properties;
            // Do not combine independent heaps or count shared CPU memory twice.
            let mut heaps = props.memory_heaps[..props.memory_heap_count as usize]
                .iter()
                .enumerate()
                .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
            let (idx, heap) = heaps.next()?;
            if heaps.next().is_some() {
                return None;
            }
            let cap = budget.heap_budget[idx].min(heap.size);
            (cap > 0).then_some(Heap {
                budget: cap,
                used: budget.heap_usage[idx],
            })
        })
    }
}
#[cfg(not(any(
    target_os = "linux",
    target_os = "windows",
    target_os = "android",
    target_os = "macos"
)))]
fn observe(_: &w::Adapter, _: &w::Device) -> Option<Heap> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hbm_requires_telemetry_and_dedicated_memory() {
        let observed = Some(Heap {
            budget: 1000,
            used: 600,
        });
        assert!(admit(observed, true, true, 200).is_ok());
        assert!(admit(observed, true, true, 201).is_err());
        assert!(admit(observed, false, true, 1).is_err());
        assert!(admit(None, true, true, 1).is_err());
        assert!(admit(
            Some(Heap {
                budget: 100,
                used: 101
            }),
            true,
            true,
            1
        )
        .is_err());
        assert!(admit(None, true, false, 33 * hyperl_memory::MIB).is_err());
    }
}
