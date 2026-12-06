//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
pub(crate) mod agility;
#[cfg(windows)]
mod ambient;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
#[cfg(windows)]
pub mod ffx;
pub mod fence;
#[cfg(windows)]
mod finals;
pub mod frame;
#[cfg(windows)]
pub mod heapfeed;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod formatviews;
#[cfg(windows)]
pub(crate) mod igdext;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod kept;
pub mod list;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod pool;
#[cfg(windows)]
mod poolheap;
#[cfg(windows)]
mod primitive;
#[cfg(windows)]
pub(crate) mod profiler;
pub mod query;
pub mod queue;
#[cfg(windows)]
mod reaper;
#[cfg(windows)]
pub(crate) mod residency;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
pub mod signature;
#[cfg(windows)]
pub mod slotfree;
#[cfg(windows)]
mod staging;
#[cfg(windows)]
pub mod streamed;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texback;
#[cfg(windows)]
mod texture;
#[cfg(windows)]
mod tiles;
#[cfg(windows)]
mod turbo;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod alias_pool;
mod wc;
#[cfg(windows)]
pub mod wcheap;
#[cfg(all(windows, feature = "xess"))]
pub mod xess;

#[cfg(windows)]
pub use host::on_failure;
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_view};
#[cfg(windows)]
pub use watch::{
    title_memory_reading, title_memory_remapped, title_memory_remapping, title_memory_written,
    writing as kernel_will_write,
};
#[cfg(windows)]
pub use alias_pool::{MappedPages, mapped_pages_from, title_memory_reservation};
pub use wc::{title_execute_read, title_memory_protection};

/// True once at least one 3D world frame (`draws >= 500`) has been presented.
#[cfg(windows)]
pub fn in_world() -> bool {
    host::in_world()
}
