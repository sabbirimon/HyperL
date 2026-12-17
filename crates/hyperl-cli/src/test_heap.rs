// SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
//! Last line of defense for direct cargo test runs, including parallel tests.
//! Only linked into the CLI unit-test executable. Never override a library user's allocator.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const LIMIT: usize = 512 * 1024 * 1024;
static USED: AtomicUsize = AtomicUsize::new(0);
struct TestHeap;
#[global_allocator]
static HEAP: TestHeap = TestHeap;

// SAFETY: System gets the original layouts and pointers. The default GlobalAlloc
// realloc and alloc_zeroed use these methods too. Accounting never allocates.
unsafe impl GlobalAlloc for TestHeap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let size = layout.size();
        let mut used = USED.load(Relaxed);
        loop {
            if size > LIMIT - used {
                return std::ptr::null_mut();
            }
            match USED.compare_exchange_weak(used, used + size, Relaxed, Relaxed) {
                Ok(_) => break,
                Err(new) => used = new,
            }
        }
        let ptr = unsafe { System.alloc(layout) };
        if ptr.is_null() {
            USED.fetch_sub(size, Relaxed);
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe {
            System.dealloc(ptr, layout);
        }
        USED.fetch_sub(layout.size(), Relaxed);
    }
}
#[test]
fn denies_before_allocating() {
    assert!(Vec::<u8>::new().try_reserve_exact(LIMIT + 1).is_err());
}
