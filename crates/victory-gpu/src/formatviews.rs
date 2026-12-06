//! Cross-family castable texture views (`VICTORY_FORMAT_VIEWS=1`, off by default).
//!
//! Adapted from `cnf` (`larp-gpu::formatviews`): GTA VI writes packed `R9G9B9E5`
//! lighting into `R32_UINT` UAV textures and reads them through placed `R9G9B9E5`
//! SRVs. When the host supports `ID3D12Device10` + `RelaxedFormatCastingSupported`,
//! those `R32_UINT` textures are created castable to `R9G9B9E5_SHAREDEXP` so placed
//! views read them directly without duplicate textures or per-frame `texture::alias` copies.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Device10;

/// `(written_format, read_format)` cross-family pairs: `(R32_UINT, R9G9B9E5_SHAREDEXP)`.
const CASTS: [(u32, u32); 1] = [(42, 67)];

fn parse_enabled(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1" | "on" | "true"))
}

#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("VICTORY_FORMAT_VIEWS").ok().as_deref()))
}

/// Host `ID3D12Device10` when `VICTORY_FORMAT_VIEWS=1` and the adapter reports
/// `D3D12_OPTIONS12.RelaxedFormatCastingSupported`.
pub(crate) fn casting() -> Option<&'static ID3D12Device10> {
    if !enabled() {
        return None;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    let host = crate::host::host()?;
    let (device, relaxed, device10) = host.format_casting();
    SAID.call_once(|| {
        tracing::info!(
            relaxed_format_casting = relaxed,
            device10,
            "formatviews (VICTORY_FORMAT_VIEWS=1): relaxed format casting probe"
        );
    });
    device
}

pub(crate) fn pair(written: u32, read: u32) -> bool {
    CASTS.contains(&(written, read))
}

/// Cross-family castable formats for a host texture of `format`, `flags`, `samples`.
pub(crate) fn casts_for(format: u32, flags: u32, samples: u32) -> Vec<u32> {
    if !enabled() {
        return Vec::new();
    }
    const DEPTH: u32 = 0x2;
    const UNORDERED: u32 = 0x4;
    if flags & UNORDERED != 0 && flags & DEPTH == 0 && samples <= 1 {
        CASTS.iter().filter(|c| c.0 == format).map(|c| c.1).collect()
    } else {
        Vec::new()
    }
}

#[derive(Clone, Copy)]
pub(crate) enum N {
    Made = 0,
    Alive = 1,
    AliveBytes = 2,
    AliveViewed = 3,
    NoCap = 4,
    Failed = 5,
    Views = 6,
    LeftShape = 7,
    LeftNotCastable = 8,
    Copies = 9,
    OtherFamily = 10,
}

const COUNTS: usize = 11;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn add(n: N, by: u64) {
    COUNT[n as usize].fetch_add(by, Relaxed);
}

pub(crate) fn sub(n: N, by: u64) {
    COUNT[n as usize].fetch_sub(by, Relaxed);
}

pub(crate) fn log_telemetry(frames: f64) {
    if !enabled() {
        return;
    }
    let made = COUNT[N::Made as usize].load(Relaxed);
    let views = COUNT[N::Views as usize].load(Relaxed);
    let copies = COUNT[N::Copies as usize].swap(0, Relaxed);
    if made == 0 && views == 0 && copies == 0 {
        return;
    }
    tracing::info!(
        "formatviews: made={} alive={} ({:.1}MiB) viewed={} views={} no_cap={} failed={} left(shape={} not_castable={}) alias_copies={:.1}/f other_family={}",
        made,
        COUNT[N::Alive as usize].load(Relaxed),
        COUNT[N::AliveBytes as usize].load(Relaxed) as f64 / (1024.0 * 1024.0),
        COUNT[N::AliveViewed as usize].load(Relaxed),
        views,
        COUNT[N::NoCap as usize].load(Relaxed),
        COUNT[N::Failed as usize].load(Relaxed),
        COUNT[N::LeftShape as usize].load(Relaxed),
        COUNT[N::LeftNotCastable as usize].load(Relaxed),
        copies as f64 / frames.max(1.0),
        COUNT[N::OtherFamily as usize].load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatviews_pair_and_flags() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("0")));
        assert!(parse_enabled(Some("1")));
        assert!(pair(42, 67));
        assert!(!pair(67, 42));
        assert!(!pair(28, 67));
    }

    #[test]
    fn live_d3d12_relaxed_format_casting_r32_to_r9g9b9e5() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let Some(host) = crate::host::host() else {
            return;
        };
        let (device10, relaxed, has_dev10) = host.format_casting();
        eprintln!("formatviews probe: relaxed={relaxed} device10={has_dev10}");
        let Some(device10) = device10 else {
            return;
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc1 = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let casts = [DXGI_FORMAT_R9G9B9E5_SHAREDEXP];
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: live device10 creating a 64x64 R32_UINT texture castable to R9G9B9E5.
        let hr = unsafe {
            device10.CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc1,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                None,
                None::<&ID3D12ProtectedResourceSession>,
                Some(&casts),
                &mut tex,
            )
        };
        assert!(hr.is_ok(), "CreateCommittedResource3 R32_UINT->R9G9B9E5 failed: {hr:?}");
        let tex = tex.expect("texture");
        let srv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: creating a 1-slot CPU heap to verify SRV creation in R9G9B9E5.
        let dh: ID3D12DescriptorHeap = unsafe { host.device.CreateDescriptorHeap(&srv_heap_desc) }
            .expect("descriptor heap");
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        // SAFETY: valid castable texture and CPU descriptor handle.
        unsafe {
            host.device.CreateShaderResourceView(
                &tex,
                Some(&srv),
                dh.GetCPUDescriptorHandleForHeapStart(),
            );
        }
        assert!(
            unsafe { host.device.GetDeviceRemovedReason() }.is_ok(),
            "device must stay healthy after R32_UINT -> R9G9B9E5 castable SRV"
        );
    }
}
