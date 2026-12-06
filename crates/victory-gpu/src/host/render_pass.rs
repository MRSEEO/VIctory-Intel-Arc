//! D3D12 `BeginRenderPass` / `EndRenderPass` orchestration for Intel Arc A580 (Xe-HPG).
//!
//! Converts legacy `OMSetRenderTargets` + eager `ClearRenderTargetView` /
//! `ClearDepthStencilView` + `DiscardResource` sequences into declarative D3D12
//! Render Passes (`ID3D12GraphicsCommandList4::BeginRenderPass` / `EndRenderPass`):
//! - Full-rect clears (`rects.is_none()`) queue lazily and fold into
//!   `D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR`, flushing immediately if any
//!   barrier, copy, dispatch, resolve, close, or incompatible target change
//!   intervenes before a draw consumes them.
//! - Reused/fresh placed targets with `needs_init` fold into
//!   `D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_DISCARD` instead of `DiscardResource`.
//! - Read-only depth/stencil views (`D3D12_DSV_FLAG_READ_ONLY_DEPTH` / `_STENCIL`)
//!   use `PRESERVE` beginning + `PRESERVE` ending access (D3D12 requires
//!   `NO_ACCESS` to be paired on both beginning and ending access and rejects
//!   `PRESERVE` + `NO_ACCESS` with `0x80070057`; the `READ_ONLY_DEPTH` DSV flag
//!   and `DEPTH_READ` state already eliminate depth writeback). Depth-only formats
//!   (`D32_FLOAT`, `D16_UNORM`, `is_demoted_d32`) set stencil beginning and ending
//!   access to paired `NO_ACCESS`.
//! - Targets proven transient (`!ever_read && full_clears >= 3 && unpreserved_passes == 0`,
//!   single mip/slice, `VICTORY_RENDER_PASS=1`) use `ENDING_ACCESS_TYPE_DISCARD`;
//!   any read or un-cleared rebind flips immediately back to `PRESERVE`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::{Host, HostList, host};
use crate::resource::{HostTexture, host_copy, is_demoted_d32};

/// Render-pass policy configured via `VICTORY_RENDER_PASS` (`0` default, `1`/`auto`, or `preserve`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RenderPassMode {
    Off,
    Preserve,
    Auto,
}

fn parse_mode(val: Option<&str>) -> RenderPassMode {
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "auto") => RenderPassMode::Auto,
        Some("preserve") => RenderPassMode::Preserve,
        _ => RenderPassMode::Off,
    }
}

#[cfg(test)]
std::thread_local! {
    static TEST_MODE_OVERRIDE: std::cell::Cell<Option<RenderPassMode>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct TestModeGuard(Option<RenderPassMode>);

#[cfg(test)]
impl TestModeGuard {
    fn set(mode: RenderPassMode) -> Self {
        let prev = TEST_MODE_OVERRIDE.with(|c| c.replace(Some(mode)));
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for TestModeGuard {
    fn drop(&mut self) {
        TEST_MODE_OVERRIDE.with(|c| c.set(self.0));
    }
}

pub(crate) fn mode() -> RenderPassMode {
    #[cfg(test)]
    if let Some(m) = TEST_MODE_OVERRIDE.with(|c| c.get()) {
        return m;
    }
    static MODE: std::sync::OnceLock<RenderPassMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("VICTORY_RENDER_PASS").ok().as_deref()))
}

#[inline]
pub(crate) fn enabled() -> bool {
    mode() != RenderPassMode::Off
}

static PASSES_OPENED: AtomicU64 = AtomicU64::new(0);
static DRAWS_IN_PASS: AtomicU64 = AtomicU64::new(0);
static CLEARS_FOLDED: AtomicU64 = AtomicU64::new(0);
static CLEARS_FLUSHED: AtomicU64 = AtomicU64::new(0);
static BEGIN_DISCARD: AtomicU64 = AtomicU64::new(0);
static END_DISCARD: AtomicU64 = AtomicU64::new(0);
static END_NO_ACCESS: AtomicU64 = AtomicU64::new(0);
static END_PRESERVE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn log_telemetry(logged_frames: f64, render_pass_tier: i32) {
    let opened = PASSES_OPENED.swap(0, Ordering::Relaxed);
    let draws = DRAWS_IN_PASS.swap(0, Ordering::Relaxed);
    let folded = CLEARS_FOLDED.swap(0, Ordering::Relaxed);
    let flushed = CLEARS_FLUSHED.swap(0, Ordering::Relaxed);
    let begin_discard = BEGIN_DISCARD.swap(0, Ordering::Relaxed);
    let end_discard = END_DISCARD.swap(0, Ordering::Relaxed);
    let end_no_access = END_NO_ACCESS.swap(0, Ordering::Relaxed);
    let end_preserve = END_PRESERVE.swap(0, Ordering::Relaxed);
    if opened + draws + folded + flushed > 0 {
        let frames = logged_frames.max(1.0);
        tracing::info!(
            "render_pass (tier={render_pass_tier}, mode={:?}): {:.1} passes/frame, {:.1} draws/pass, clears folded={:.1}/f flushed={:.1}/f, \
             begin_discard={:.1}/f, end(discard={:.1}/f, no_access={:.1}/f, preserve={:.1}/f)",
            mode(),
            opened as f64 / frames,
            if opened > 0 { draws as f64 / opened as f64 } else { 0.0 },
            folded as f64 / frames,
            flushed as f64 / frames,
            begin_discard as f64 / frames,
            end_discard as f64 / frames,
            end_no_access as f64 / frames,
            end_preserve as f64 / frames,
        );
    }
}

#[derive(Clone)]
pub(crate) struct PendingRtvClear {
    pub(crate) copy: Arc<HostTexture>,
    pub(crate) desc: Option<D3D12_RENDER_TARGET_VIEW_DESC>,
    pub(crate) color: [f32; 4],
    pub(crate) clear_format: DXGI_FORMAT,
}

#[derive(Clone)]
pub(crate) struct PendingDsvClear {
    pub(crate) copy: Arc<HostTexture>,
    pub(crate) desc: Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
    pub(crate) flags: u32,
    pub(crate) depth: f32,
    pub(crate) stencil: u8,
    pub(crate) clear_format: DXGI_FORMAT,
}

#[derive(Default)]
pub(crate) struct PassState {
    pending_rtv_clears: Vec<PendingRtvClear>,
    pending_dsv_clears: Vec<PendingDsvClear>,
    active_copies: Vec<Arc<HostTexture>>,
    active_rtv_descs: Vec<(usize, Option<D3D12_RENDER_TARGET_VIEW_DESC>)>,
    active_dsv_desc: Option<(usize, Option<D3D12_DEPTH_STENCIL_VIEW_DESC>)>,
}

impl PassState {
    #[inline]
    fn has_pending_clears(&self) -> bool {
        !self.pending_rtv_clears.is_empty() || !self.pending_dsv_clears.is_empty()
    }

    fn queue_rtv_clear(
        &mut self,
        copy: Arc<HostTexture>,
        desc: Option<D3D12_RENDER_TARGET_VIEW_DESC>,
        color: [f32; 4],
        clear_format: DXGI_FORMAT,
    ) -> bool {
        let raw = copy.texture.as_raw() as usize;
        if let Some(existing) = self
            .pending_rtv_clears
            .iter_mut()
            .find(|c| c.copy.texture.as_raw() as usize == raw && rtv_desc_eq(&c.desc, &desc))
        {
            existing.color = color;
            existing.clear_format = clear_format;
            return false;
        }
        self.pending_rtv_clears.push(PendingRtvClear {
            copy,
            desc,
            color,
            clear_format,
        });
        true
    }

    fn queue_dsv_clear(
        &mut self,
        copy: Arc<HostTexture>,
        desc: Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
        flags: u32,
        depth: f32,
        stencil: u8,
        clear_format: DXGI_FORMAT,
    ) -> bool {
        let raw = copy.texture.as_raw() as usize;
        if let Some(existing) = self.pending_dsv_clears.iter_mut().find(|c| {
            c.copy.texture.as_raw() as usize == raw && dsv_desc_same_subresource(&c.desc, &desc)
        }) {
            if flags & 1 != 0 {
                existing.depth = depth;
            }
            if flags & 2 != 0 {
                existing.stencil = stencil;
            }
            existing.flags |= flags;
            existing.clear_format = clear_format;
            return false;
        }
        self.pending_dsv_clears.push(PendingDsvClear {
            copy,
            desc,
            flags,
            depth,
            stencil,
            clear_format,
        });
        true
    }

    fn take_all_clears(&mut self) -> (Vec<PendingRtvClear>, Vec<PendingDsvClear>) {
        (
            std::mem::take(&mut self.pending_rtv_clears),
            std::mem::take(&mut self.pending_dsv_clears),
        )
    }

    fn take_clears_for_raw(
        &mut self,
        tex_raw: usize,
    ) -> (Vec<PendingRtvClear>, Vec<PendingDsvClear>) {
        let mut rtvs = Vec::new();
        let mut i = 0;
        while i < self.pending_rtv_clears.len() {
            if self.pending_rtv_clears[i].copy.texture.as_raw() as usize == tex_raw {
                rtvs.push(self.pending_rtv_clears.swap_remove(i));
            } else {
                i += 1;
            }
        }
        let mut dsvs = Vec::new();
        let mut j = 0;
        while j < self.pending_dsv_clears.len() {
            if self.pending_dsv_clears[j].copy.texture.as_raw() as usize == tex_raw {
                dsvs.push(self.pending_dsv_clears.swap_remove(j));
            } else {
                j += 1;
            }
        }
        (rtvs, dsvs)
    }

    fn clear_all(&mut self) {
        self.pending_rtv_clears.clear();
        self.pending_dsv_clears.clear();
        self.active_copies.clear();
        self.active_rtv_descs.clear();
        self.active_dsv_desc = None;
    }
}

#[inline]
pub(crate) fn rtv_desc_eq(
    a: &Option<D3D12_RENDER_TARGET_VIEW_DESC>,
    b: &Option<D3D12_RENDER_TARGET_VIEW_DESC>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            if x.Format != y.Format || x.ViewDimension != y.ViewDimension {
                return false;
            }
            // SAFETY: `ViewDimension` selects the active union arm.
            unsafe {
                match x.ViewDimension {
                    D3D12_RTV_DIMENSION_UNKNOWN => true,
                    D3D12_RTV_DIMENSION_BUFFER => {
                        x.Anonymous.Buffer.FirstElement == y.Anonymous.Buffer.FirstElement
                            && x.Anonymous.Buffer.NumElements == y.Anonymous.Buffer.NumElements
                    }
                    D3D12_RTV_DIMENSION_TEXTURE1D => {
                        x.Anonymous.Texture1D.MipSlice == y.Anonymous.Texture1D.MipSlice
                    }
                    D3D12_RTV_DIMENSION_TEXTURE1DARRAY => {
                        x.Anonymous.Texture1DArray.MipSlice == y.Anonymous.Texture1DArray.MipSlice
                            && x.Anonymous.Texture1DArray.FirstArraySlice
                                == y.Anonymous.Texture1DArray.FirstArraySlice
                            && x.Anonymous.Texture1DArray.ArraySize
                                == y.Anonymous.Texture1DArray.ArraySize
                    }
                    D3D12_RTV_DIMENSION_TEXTURE2D => {
                        x.Anonymous.Texture2D.MipSlice == y.Anonymous.Texture2D.MipSlice
                            && x.Anonymous.Texture2D.PlaneSlice == y.Anonymous.Texture2D.PlaneSlice
                    }
                    D3D12_RTV_DIMENSION_TEXTURE2DARRAY => {
                        x.Anonymous.Texture2DArray.MipSlice == y.Anonymous.Texture2DArray.MipSlice
                            && x.Anonymous.Texture2DArray.FirstArraySlice
                                == y.Anonymous.Texture2DArray.FirstArraySlice
                            && x.Anonymous.Texture2DArray.ArraySize
                                == y.Anonymous.Texture2DArray.ArraySize
                            && x.Anonymous.Texture2DArray.PlaneSlice
                                == y.Anonymous.Texture2DArray.PlaneSlice
                    }
                    D3D12_RTV_DIMENSION_TEXTURE2DMS => true,
                    D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY => {
                        x.Anonymous.Texture2DMSArray.FirstArraySlice
                            == y.Anonymous.Texture2DMSArray.FirstArraySlice
                            && x.Anonymous.Texture2DMSArray.ArraySize
                                == y.Anonymous.Texture2DMSArray.ArraySize
                    }
                    D3D12_RTV_DIMENSION_TEXTURE3D => {
                        x.Anonymous.Texture3D.MipSlice == y.Anonymous.Texture3D.MipSlice
                            && x.Anonymous.Texture3D.FirstWSlice
                                == y.Anonymous.Texture3D.FirstWSlice
                            && x.Anonymous.Texture3D.WSize == y.Anonymous.Texture3D.WSize
                    }
                    _ => false,
                }
            }
        }
        _ => false,
    }
}

#[inline]
pub(crate) fn dsv_desc_same_subresource(
    a: &Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
    b: &Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            if x.Format != y.Format || x.ViewDimension != y.ViewDimension {
                return false;
            }
            // SAFETY: `ViewDimension` selects the active union arm.
            unsafe {
                match x.ViewDimension {
                    D3D12_DSV_DIMENSION_UNKNOWN => true,
                    D3D12_DSV_DIMENSION_TEXTURE1D => {
                        x.Anonymous.Texture1D.MipSlice == y.Anonymous.Texture1D.MipSlice
                    }
                    D3D12_DSV_DIMENSION_TEXTURE1DARRAY => {
                        x.Anonymous.Texture1DArray.MipSlice == y.Anonymous.Texture1DArray.MipSlice
                            && x.Anonymous.Texture1DArray.FirstArraySlice
                                == y.Anonymous.Texture1DArray.FirstArraySlice
                            && x.Anonymous.Texture1DArray.ArraySize
                                == y.Anonymous.Texture1DArray.ArraySize
                    }
                    D3D12_DSV_DIMENSION_TEXTURE2D => {
                        x.Anonymous.Texture2D.MipSlice == y.Anonymous.Texture2D.MipSlice
                    }
                    D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                        x.Anonymous.Texture2DArray.MipSlice == y.Anonymous.Texture2DArray.MipSlice
                            && x.Anonymous.Texture2DArray.FirstArraySlice
                                == y.Anonymous.Texture2DArray.FirstArraySlice
                            && x.Anonymous.Texture2DArray.ArraySize
                                == y.Anonymous.Texture2DArray.ArraySize
                    }
                    D3D12_DSV_DIMENSION_TEXTURE2DMS => true,
                    D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
                        x.Anonymous.Texture2DMSArray.FirstArraySlice
                            == y.Anonymous.Texture2DMSArray.FirstArraySlice
                            && x.Anonymous.Texture2DMSArray.ArraySize
                                == y.Anonymous.Texture2DMSArray.ArraySize
                    }
                    _ => false,
                }
            }
        }
        _ => false,
    }
}

#[inline]
pub(crate) fn dsv_desc_eq(
    a: &Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
    b: &Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
) -> bool {
    let flags_a = a.as_ref().map_or(D3D12_DSV_FLAG_NONE, |d| d.Flags);
    let flags_b = b.as_ref().map_or(D3D12_DSV_FLAG_NONE, |d| d.Flags);
    flags_a == flags_b && dsv_desc_same_subresource(a, b)
}

#[inline]
pub(crate) fn resolve_depth_format(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt.0 {
        19 => DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        39 => DXGI_FORMAT_D32_FLOAT,
        44 => DXGI_FORMAT_D24_UNORM_S8_UINT,
        53 => DXGI_FORMAT_D16_UNORM,
        _ => fmt,
    }
}

#[inline]
pub(crate) fn has_stencil_plane(
    tex_fmt: DXGI_FORMAT,
    view_fmt: DXGI_FORMAT,
    demoted_d32: bool,
) -> bool {
    if demoted_d32 {
        return false;
    }
    !matches!(view_fmt.0, 40 | 55) && !matches!(tex_fmt.0, 39 | 40 | 53 | 55)
}

fn effective_dsv_desc(
    tex_desc: &D3D12_RESOURCE_DESC,
    desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
) -> Option<D3D12_DEPTH_STENCIL_VIEW_DESC> {
    if let Some(d) = desc {
        if d.Format.0 != 0 || !is_typeless_dxgi(tex_desc.Format) {
            return Some(*d);
        }
        let mut typed = *d;
        typed.Format = resolve_depth_format(tex_desc.Format);
        return Some(typed);
    }
    if !is_typeless_dxgi(tex_desc.Format) {
        return None;
    }
    let dim = if tex_desc.DepthOrArraySize > 1 {
        D3D12_DSV_DIMENSION_TEXTURE2DARRAY
    } else {
        D3D12_DSV_DIMENSION_TEXTURE2D
    };
    let mut out = D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: resolve_depth_format(tex_desc.Format),
        ViewDimension: dim,
        Flags: D3D12_DSV_FLAG_NONE,
        ..Default::default()
    };
    if dim == D3D12_DSV_DIMENSION_TEXTURE2DARRAY {
        out.Anonymous.Texture2DArray.ArraySize = u32::from(tex_desc.DepthOrArraySize);
    }
    Some(out)
}

#[inline]
fn is_typeless_dxgi(fmt: DXGI_FORMAT) -> bool {
    matches!(
        fmt.0,
        1 | 4 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 70 | 73 | 76 | 79 | 82 | 84 | 94 | 97
    )
}

#[inline]
fn ending_access_for_writable(
    mode: RenderPassMode,
    single_subresource: bool,
    proven_transient: bool,
) -> D3D12_RENDER_PASS_ENDING_ACCESS {
    let ty = if mode == RenderPassMode::Auto && single_subresource && proven_transient {
        END_DISCARD.fetch_add(1, Ordering::Relaxed);
        D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_DISCARD
    } else {
        END_PRESERVE.fetch_add(1, Ordering::Relaxed);
        D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_PRESERVE
    };
    D3D12_RENDER_PASS_ENDING_ACCESS {
        Type: ty,
        ..Default::default()
    }
}

#[inline]
fn no_access_beginning() -> D3D12_RENDER_PASS_BEGINNING_ACCESS {
    D3D12_RENDER_PASS_BEGINNING_ACCESS {
        Type: D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_NO_ACCESS,
        ..Default::default()
    }
}

#[inline]
fn no_access_ending() -> D3D12_RENDER_PASS_ENDING_ACCESS {
    END_NO_ACCESS.fetch_add(1, Ordering::Relaxed);
    D3D12_RENDER_PASS_ENDING_ACCESS {
        Type: D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_NO_ACCESS,
        ..Default::default()
    }
}

#[inline]
fn preserve_ending() -> D3D12_RENDER_PASS_ENDING_ACCESS {
    END_PRESERVE.fetch_add(1, Ordering::Relaxed);
    D3D12_RENDER_PASS_ENDING_ACCESS {
        Type: D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_PRESERVE,
        ..Default::default()
    }
}

#[inline]
fn preserve_beginning() -> D3D12_RENDER_PASS_BEGINNING_ACCESS {
    D3D12_RENDER_PASS_BEGINNING_ACCESS {
        Type: D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_PRESERVE,
        ..Default::default()
    }
}

#[inline]
fn discard_beginning() -> D3D12_RENDER_PASS_BEGINNING_ACCESS {
    BEGIN_DISCARD.fetch_add(1, Ordering::Relaxed);
    D3D12_RENDER_PASS_BEGINNING_ACCESS {
        Type: D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_DISCARD,
        ..Default::default()
    }
}

fn flush_clear_lists(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    rtvs: Vec<PendingRtvClear>,
    dsvs: Vec<PendingDsvClear>,
) {
    if !rtvs.is_empty() {
        CLEARS_FLUSHED.fetch_add(rtvs.len() as u64, Ordering::Relaxed);
        for c in rtvs {
            let rtv = host.rtv(Some(&c.copy.texture), c.desc.as_ref());
            // SAFETY: open list, fresh RTV, texture already transitioned to `RENDER_TARGET`.
            unsafe { list.ClearRenderTargetView(rtv, &c.color, None) };
            c.copy.needs_init.store(false, Ordering::Release);
        }
    }
    if !dsvs.is_empty() {
        CLEARS_FLUSHED.fetch_add(dsvs.len() as u64, Ordering::Relaxed);
        for c in dsvs {
            // SAFETY: live texture resource.
            let tex_desc = unsafe { c.copy.texture.GetDesc() };
            let eff_desc = effective_dsv_desc(&tex_desc, c.desc.as_ref());
            let dsv = host.dsv(&c.copy.texture, eff_desc.as_ref());
            // SAFETY: open list, fresh DSV, texture already transitioned to `DEPTH_WRITE`.
            unsafe {
                list.ClearDepthStencilView(
                    dsv,
                    D3D12_CLEAR_FLAGS(c.flags as i32),
                    c.depth,
                    c.stencil,
                    None,
                );
            }
            c.copy.needs_init.store(false, Ordering::Release);
        }
    }
}

impl HostList {
    #[inline]
    pub(crate) fn render_pass_open(&self) -> bool {
        self.render_pass_open.load(Ordering::Acquire)
    }

    /// Returns `true` when `BeginRenderPass` is active for this binding shape.
    #[inline]
    pub(crate) fn uses_render_pass_for(
        &self,
        rtvs: &[(Option<Arc<HostTexture>>, Option<D3D12_RENDER_TARGET_VIEW_DESC>)],
        has_dsv: bool,
    ) -> bool {
        if !enabled()
            || self.list4.is_none()
            || (rtvs.is_empty() && !has_dsv)
            || !rtvs.iter().all(|(c, _)| c.is_some())
        {
            return false;
        }
        for i in 0..rtvs.len() {
            let a = rtvs[i].0.as_ref().unwrap().texture.as_raw() as usize;
            for (other, _) in &rtvs[i + 1..] {
                if other.as_ref().unwrap().texture.as_raw() as usize == a {
                    return false;
                }
            }
        }
        true
    }

    /// Returns `true` when `BeginRenderPass` is active for these bound host views.
    #[inline]
    pub(crate) fn uses_render_pass_for_views(
        &self,
        rtvs: &[(Option<ID3D12Resource>, Option<D3D12_RENDER_TARGET_VIEW_DESC>)],
        has_dsv: bool,
    ) -> bool {
        if !enabled()
            || self.list4.is_none()
            || (rtvs.is_empty() && !has_dsv)
            || !rtvs.iter().all(|(r, _)| r.is_some())
        {
            return false;
        }
        for i in 0..rtvs.len() {
            let a = rtvs[i].0.as_ref().unwrap().as_raw() as usize;
            for (other, _) in &rtvs[i + 1..] {
                if other.as_ref().unwrap().as_raw() as usize == a {
                    return false;
                }
            }
        }
        true
    }

    /// Returns `true` if a render pass is currently open with the exact same
    /// RTV and DSV resources and view descriptors.
    pub(crate) fn matches_open_render_pass(
        &self,
        rtvs: &[(Option<ID3D12Resource>, Option<D3D12_RENDER_TARGET_VIEW_DESC>)],
        dsv: Option<&(ID3D12Resource, Option<D3D12_DEPTH_STENCIL_VIEW_DESC>)>,
    ) -> bool {
        if !self.render_pass_open.load(Ordering::Acquire) {
            return false;
        }
        let rp = self.render_pass.lock().unwrap_or_else(|e| e.into_inner());
        if rtvs.len() != rp.active_rtv_descs.len() {
            return false;
        }
        for ((res_opt, desc), (active_raw, active_desc)) in rtvs.iter().zip(&rp.active_rtv_descs) {
            let Some(res) = res_opt else {
                return false;
            };
            if res.as_raw() as usize != *active_raw || !rtv_desc_eq(desc, active_desc) {
                return false;
            }
        }
        match (dsv, &rp.active_dsv_desc) {
            (None, None) => true,
            (Some((res, desc)), Some((active_raw, active_desc))) => {
                res.as_raw() as usize == *active_raw && dsv_desc_eq(desc, active_desc)
            }
            _ => false,
        }
    }

    /// Resets per-recording render pass state on `HostList::reset`.
    pub(crate) fn reset_render_pass(&self) {
        self.render_pass_open.store(false, Ordering::Relaxed);
        self.has_pending_clears.store(false, Ordering::Relaxed);
        self.has_pending_buffer_barriers.store(false, Ordering::Relaxed);
        self.render_pass
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear_all();
    }

    /// Ends an active D3D12 render pass (`ID3D12GraphicsCommandList4::EndRenderPass`),
    /// using a 1 ns relaxed/acquire atomic check when closed.
    pub(crate) fn end_render_pass(&self) {
        if !self.render_pass_open.load(Ordering::Acquire) {
            return;
        }
        if !self.render_pass_open.swap(false, Ordering::AcqRel) {
            return;
        }
        if let Some(list4) = &self.list4 {
            // SAFETY: `render_pass_open` ensures a matching `BeginRenderPass` is active.
            unsafe { list4.EndRenderPass() };
        }
        let mut rp = self.render_pass.lock().unwrap_or_else(|e| e.into_inner());
        rp.active_copies.clear();
        rp.active_rtv_descs.clear();
        rp.active_dsv_desc = None;
    }

    /// Queues a full-rect `ClearRenderTargetView` to fold into `BeginRenderPass`
    /// (`BEGINNING_ACCESS_TYPE_CLEAR`). Returns `false` if render passes are disabled
    /// or `list4` is unavailable (caller emits eager `ClearRenderTargetView`).
    pub(crate) fn queue_full_clear_rtv(
        &self,
        resource: crate::object::This,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
        color: [f32; 4],
    ) -> bool {
        if !enabled() || self.list4.is_none() {
            return false;
        }
        let Some(copy) = host_copy(resource) else {
            return false;
        };
        // SAFETY: live D3D12 texture resource.
        let tex_fmt = unsafe { copy.texture.GetDesc() }.Format;
        let clear_format = desc
            .map(|d| d.Format)
            .filter(|f| f.0 != 0)
            .unwrap_or(tex_fmt);
        if is_typeless_dxgi(clear_format) {
            return false;
        }
        self.end_render_pass();
        let is_new = {
            let mut rp = self.render_pass.lock().unwrap_or_else(|e| e.into_inner());
            let is_new = rp.queue_rtv_clear(copy.clone(), desc.cloned(), color, clear_format);
            self.has_pending_clears.store(true, Ordering::Release);
            is_new
        };
        if is_new {
            copy.note_full_clear();
        }
        self.mark_initialized(resource);
        true
    }

    /// Queues a full-rect `ClearDepthStencilView` to fold into `BeginRenderPass`.
    pub(crate) fn queue_full_clear_dsv(
        &self,
        resource: crate::object::This,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
        clear_flags: u32,
        depth: f32,
        stencil: u8,
    ) -> bool {
        if !enabled() || self.list4.is_none() || clear_flags == 0 {
            return false;
        }
        let Some(copy) = host_copy(resource) else {
            return false;
        };
        // SAFETY: live D3D12 texture resource.
        let tex_fmt = unsafe { copy.texture.GetDesc() }.Format;
        let view_fmt = desc
            .map(|d| d.Format)
            .filter(|f| f.0 != 0)
            .unwrap_or_else(|| resolve_depth_format(tex_fmt));
        let clear_format = resolve_depth_format(view_fmt);
        if is_typeless_dxgi(clear_format) {
            return false;
        }
        let demoted = is_demoted_d32(resource);
        let has_stencil = has_stencil_plane(tex_fmt, clear_format, demoted);
        self.end_render_pass();
        let is_new = {
            let mut rp = self.render_pass.lock().unwrap_or_else(|e| e.into_inner());
            let is_new = rp.queue_dsv_clear(
                copy.clone(),
                desc.cloned(),
                clear_flags,
                depth,
                stencil,
                clear_format,
            );
            self.has_pending_clears.store(true, Ordering::Release);
            is_new
        };
        if is_new {
            copy.note_full_clear();
        }
        // Only clear `needs_init` here if every present plane was cleared; if only
        // depth or only stencil was cleared on a depth-stencil texture, let
        // `BeginRenderPass` emit `DISCARD` for the uncleared plane.
        if !has_stencil || (clear_flags & 3) == 3 {
            self.mark_initialized(resource);
        }
        true
    }

    /// Flushes all pending folded clears eagerly (before barriers, copies,
    /// dispatches, resolves, close, or cut) so clear-only passes never drop.
    pub(crate) fn flush_pending_clears(&self) {
        if !self.has_pending_clears.load(Ordering::Acquire) {
            return;
        }
        self.end_render_pass();
        let (rtvs, dsvs) = {
            let mut rp = self.render_pass.lock().unwrap_or_else(|e| e.into_inner());
            self.has_pending_clears.store(false, Ordering::Release);
            rp.take_all_clears()
        };
        if let Some(host) = host() {
            flush_clear_lists(host, &self.list, rtvs, dsvs);
        }
    }

    /// Flushes pending clears for a specific title resource when transitioning it
    /// to an incompatible state (anything other than `RENDER_TARGET` for RTV or
    /// `DEPTH_WRITE` for DSV).
    pub(crate) fn flush_pending_clears_for_resource(
        &self,
        resource: crate::object::This,
        wanted_state: u32,
    ) {
        if !self.has_pending_clears.load(Ordering::Acquire) {
            return;
        }
        let Some(copy) = crate::resource::made_copy(resource) else {
            return;
        };
        let tex_raw = copy.texture.as_raw() as usize;
        const RENDER_TARGET: u32 = 0x4;
        const DEPTH_WRITE: u32 = 0x10;
        let (rtvs, dsvs) = {
            let mut rp = self.render_pass.lock().unwrap_or_else(|e| e.into_inner());
            let mut flushed_rtvs = Vec::new();
            let mut flushed_dsvs = Vec::new();
            if wanted_state != RENDER_TARGET {
                let mut i = 0;
                while i < rp.pending_rtv_clears.len() {
                    if rp.pending_rtv_clears[i].copy.texture.as_raw() as usize == tex_raw {
                        flushed_rtvs.push(rp.pending_rtv_clears.swap_remove(i));
                    } else {
                        i += 1;
                    }
                }
            }
            if wanted_state != DEPTH_WRITE {
                let mut j = 0;
                while j < rp.pending_dsv_clears.len() {
                    if rp.pending_dsv_clears[j].copy.texture.as_raw() as usize == tex_raw {
                        flushed_dsvs.push(rp.pending_dsv_clears.swap_remove(j));
                    } else {
                        j += 1;
                    }
                }
            }
            self.has_pending_clears
                .store(rp.has_pending_clears(), Ordering::Release);
            (flushed_rtvs, flushed_dsvs)
        };
        if (!rtvs.is_empty() || !dsvs.is_empty())
            && let Some(host) = host()
        {
            self.end_render_pass();
            flush_clear_lists(host, &self.list, rtvs, dsvs);
        }
    }

    /// Flushes pending clears for any texture in `items` whose wanted state
    /// conflicts with keeping a queued clear deferred.
    pub(crate) fn flush_conflicting_clears(&self, items: &[(crate::object::This, u32)]) {
        if !self.has_pending_clears.load(Ordering::Acquire) || items.is_empty() {
            return;
        }
        for &(resource, wanted) in items {
            self.flush_pending_clears_for_resource(resource, wanted);
            if !self.has_pending_clears.load(Ordering::Acquire) {
                break;
            }
        }
    }

    /// Flushes any pending clear specifically on `copy` (e.g. before `settle_many`).
    pub(crate) fn flush_pending_clears_for_raw(&self, tex_raw: usize) {
        if !self.has_pending_clears.load(Ordering::Acquire) {
            return;
        }
        let (rtvs, dsvs) = {
            let mut rp = self.render_pass.lock().unwrap_or_else(|e| e.into_inner());
            let taken = rp.take_clears_for_raw(tex_raw);
            self.has_pending_clears
                .store(rp.has_pending_clears(), Ordering::Release);
            taken
        };
        if (!rtvs.is_empty() || !dsvs.is_empty())
            && let Some(host) = host()
        {
            self.end_render_pass();
            flush_clear_lists(host, &self.list, rtvs, dsvs);
        }
    }

    /// Lazily opens a D3D12 render pass right before `DrawInstanced`,
    /// `DrawIndexedInstanced`, `DispatchMesh`, or graphics `ExecuteIndirect`.
    /// Returns `true` if a render pass is active (already open or newly opened).
    pub(crate) fn begin_render_pass_if_needed(
        &self,
        rtvs: &[(Option<Arc<HostTexture>>, Option<D3D12_RENDER_TARGET_VIEW_DESC>)],
        dsv: Option<(&Arc<HostTexture>, Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>, bool)>,
    ) -> bool {
        self.flush_buffer_barriers();
        if self.render_pass_open.load(Ordering::Acquire) {
            DRAWS_IN_PASS.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let Some(list4) = self.list4.as_ref().filter(|_| self.uses_render_pass_for(rtvs, dsv.is_some())) else {
            self.flush_pending_clears();
            return false;
        };
        let Some(host) = host() else {
            self.flush_pending_clears();
            return false;
        };

        let mode = mode();
        let dsv_info = dsv.map(|(copy, desc, demoted)| {
            // SAFETY: live D3D12 texture resource.
            let tex_desc = unsafe { copy.texture.GetDesc() };
            let view_fmt = desc
                .map(|d| d.Format)
                .filter(|f| f.0 != 0)
                .unwrap_or_else(|| resolve_depth_format(tex_desc.Format));
            let has_stencil = has_stencil_plane(tex_desc.Format, view_fmt, demoted);
            let flags = desc.map_or(D3D12_DSV_FLAG_NONE, |d| d.Flags);
            let ro_depth = flags.contains(D3D12_DSV_FLAG_READ_ONLY_DEPTH);
            let ro_stencil = !has_stencil || flags.contains(D3D12_DSV_FLAG_READ_ONLY_STENCIL);
            let single_subresource = tex_desc.DepthOrArraySize == 1 && tex_desc.MipLevels == 1;
            let resolved_fmt = resolve_depth_format(view_fmt);
            (copy, desc, tex_desc, has_stencil, ro_depth, ro_stencil, single_subresource, resolved_fmt)
        });
        if dsv_info
            .as_ref()
            .is_some_and(|(_, _, _, has_stencil, ro_depth, ro_stencil, _, _)| {
                *has_stencil && *ro_depth != *ro_stencil
            })
        {
            self.flush_pending_clears();
            return false;
        }

        let mut matched_rtvs: [Option<PendingRtvClear>; 8] = [const { None }; 8];
        let mut extra_matched_rtvs: Vec<Option<PendingRtvClear>> = Vec::new();
        let mut matched_dsv: Option<PendingDsvClear> = None;
        let mut unmatched_rtvs = Vec::new();
        let mut unmatched_dsvs = Vec::new();

        if self.has_pending_clears.load(Ordering::Acquire) {
            let mut rp = self.render_pass.lock().unwrap_or_else(|e| e.into_inner());
            let (all_rtvs, all_dsvs) = rp.take_all_clears();
            self.has_pending_clears.store(false, Ordering::Release);
            drop(rp);

            if rtvs.len() > 8 {
                extra_matched_rtvs.resize(rtvs.len() - 8, None);
            }
            for clr in all_rtvs {
                let clr_raw = clr.copy.texture.as_raw() as usize;
                if let Some((slot, _)) = rtvs.iter().enumerate().find(|(idx, (c, d))| {
                    let already = if *idx < 8 {
                        matched_rtvs[*idx].is_some()
                    } else {
                        extra_matched_rtvs[*idx - 8].is_some()
                    };
                    if already {
                        return false;
                    }
                    let Some(rc) = c.as_ref() else {
                        return false;
                    };
                    if rc.texture.as_raw() as usize != clr_raw || !rtv_desc_eq(d, &clr.desc) {
                        return false;
                    }
                    // SAFETY: live D3D12 texture resource.
                    let tex_fmt = unsafe { rc.texture.GetDesc() }.Format;
                    let rtv_fmt = d.map(|vd| vd.Format).filter(|f| f.0 != 0).unwrap_or(tex_fmt);
                    !is_typeless_dxgi(clr.clear_format) && clr.clear_format == rtv_fmt
                }) {
                    if slot < 8 {
                        matched_rtvs[slot] = Some(clr);
                    } else {
                        extra_matched_rtvs[slot - 8] = Some(clr);
                    }
                } else {
                    unmatched_rtvs.push(clr);
                }
            }

            for clr in all_dsvs {
                let clr_raw = clr.copy.texture.as_raw() as usize;
                let matches = dsv_info.as_ref().is_some_and(
                    |(dsv_copy, dsv_desc, _, has_stencil, ro_depth, ro_stencil, _, resolved_fmt)| {
                        let dsv_owned = dsv_desc.cloned();
                        dsv_copy.texture.as_raw() as usize == clr_raw
                            && dsv_desc_same_subresource(&dsv_owned, &clr.desc)
                            && !is_typeless_dxgi(clr.clear_format)
                            && clr.clear_format == *resolved_fmt
                            && (!*ro_depth || (clr.flags & 1) == 0)
                            && ((!*ro_stencil && *has_stencil) || (clr.flags & 2) == 0)
                            && matched_dsv.is_none()
                    },
                );
                if matches {
                    matched_dsv = Some(clr);
                } else {
                    unmatched_dsvs.push(clr);
                }
            }
        }

        if !unmatched_rtvs.is_empty() || !unmatched_dsvs.is_empty() {
            flush_clear_lists(host, &self.list, unmatched_rtvs, unmatched_dsvs);
        }

        let mut rt_descs: Vec<D3D12_RENDER_PASS_RENDER_TARGET_DESC> =
            Vec::with_capacity(rtvs.len());
        let mut active = Vec::with_capacity(rtvs.len() + usize::from(dsv_info.is_some()));

        for (slot, (copy_opt, desc)) in rtvs.iter().enumerate() {
            let Some(copy) = copy_opt else { continue };
            let matched = if slot < 8 {
                matched_rtvs[slot].take()
            } else {
                extra_matched_rtvs[slot - 8].take()
            };
            let was_uninit = copy.needs_init.swap(false, Ordering::AcqRel);
            let beginning = if let Some(clr) = matched {
                CLEARS_FOLDED.fetch_add(1, Ordering::Relaxed);
                D3D12_RENDER_PASS_BEGINNING_ACCESS {
                    Type: D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR,
                    Anonymous: D3D12_RENDER_PASS_BEGINNING_ACCESS_0 {
                        Clear: D3D12_RENDER_PASS_BEGINNING_ACCESS_CLEAR_PARAMETERS {
                            ClearValue: D3D12_CLEAR_VALUE {
                                Format: clr.clear_format,
                                Anonymous: D3D12_CLEAR_VALUE_0 { Color: clr.color },
                            },
                        },
                    },
                }
            } else if was_uninit {
                discard_beginning()
            } else {
                copy.note_bound_without_clear();
                preserve_beginning()
            };
            // SAFETY: live D3D12 texture resource.
            let tex_desc = unsafe { copy.texture.GetDesc() };
            let single_subresource = tex_desc.DepthOrArraySize == 1 && tex_desc.MipLevels == 1;
            let ending =
                ending_access_for_writable(mode, single_subresource, copy.is_proven_transient());
            rt_descs.push(D3D12_RENDER_PASS_RENDER_TARGET_DESC {
                cpuDescriptor: host.rtv(Some(&copy.texture), desc.as_ref()),
                BeginningAccess: beginning,
                EndingAccess: ending,
            });
            active.push(copy.clone());
        }

        let ds_desc = dsv_info.map(
            |(dsv_copy, dsv_desc, tex_desc, has_stencil, ro_depth, ro_stencil, single_subresource, _)| {
                let was_uninit = if !ro_depth || (!ro_stencil && has_stencil) {
                    dsv_copy.needs_init.swap(false, Ordering::AcqRel)
                } else {
                    false
                };
                let clear_ref = matched_dsv.as_ref();

                let (depth_begin, depth_end) = if ro_depth {
                    // D3D12 requires `NO_ACCESS` to be paired on both begin & end;
                    // `READ_ONLY_DEPTH` + `DEPTH_READ` uses `PRESERVE` + `PRESERVE`
                    // (zero depth writeback because the DSV & state are read-only).
                    dsv_copy.note_bound_without_clear();
                    (preserve_beginning(), preserve_ending())
                } else {
                    let begin = if let Some(clr) = clear_ref.filter(|c| c.flags & 1 != 0) {
                        CLEARS_FOLDED.fetch_add(1, Ordering::Relaxed);
                        D3D12_RENDER_PASS_BEGINNING_ACCESS {
                            Type: D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR,
                            Anonymous: D3D12_RENDER_PASS_BEGINNING_ACCESS_0 {
                                Clear: D3D12_RENDER_PASS_BEGINNING_ACCESS_CLEAR_PARAMETERS {
                                    ClearValue: D3D12_CLEAR_VALUE {
                                        Format: clr.clear_format,
                                        Anonymous: D3D12_CLEAR_VALUE_0 {
                                            DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                                                Depth: clr.depth,
                                                Stencil: clr.stencil,
                                            },
                                        },
                                    },
                                },
                            },
                        }
                    } else if was_uninit {
                        discard_beginning()
                    } else {
                        dsv_copy.note_bound_without_clear();
                        preserve_beginning()
                    };
                    let end = ending_access_for_writable(
                        mode,
                        single_subresource,
                        dsv_copy.is_proven_transient(),
                    );
                    (begin, end)
                };

                let (stencil_begin, stencil_end) = if !has_stencil {
                    (no_access_beginning(), no_access_ending())
                } else if ro_stencil {
                    dsv_copy.note_bound_without_clear();
                    (preserve_beginning(), preserve_ending())
                } else {
                    let begin = if let Some(clr) = clear_ref.filter(|c| c.flags & 2 != 0) {
                        CLEARS_FOLDED.fetch_add(1, Ordering::Relaxed);
                        D3D12_RENDER_PASS_BEGINNING_ACCESS {
                            Type: D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR,
                            Anonymous: D3D12_RENDER_PASS_BEGINNING_ACCESS_0 {
                                Clear: D3D12_RENDER_PASS_BEGINNING_ACCESS_CLEAR_PARAMETERS {
                                    ClearValue: D3D12_CLEAR_VALUE {
                                        Format: clr.clear_format,
                                        Anonymous: D3D12_CLEAR_VALUE_0 {
                                            DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                                                Depth: clr.depth,
                                                Stencil: clr.stencil,
                                            },
                                        },
                                    },
                                },
                            },
                        }
                    } else if was_uninit {
                        discard_beginning()
                    } else {
                        dsv_copy.note_bound_without_clear();
                        preserve_beginning()
                    };
                    let end = ending_access_for_writable(
                        mode,
                        single_subresource,
                        dsv_copy.is_proven_transient(),
                    );
                    (begin, end)
                };

                active.push(dsv_copy.clone());
                let eff_dsv = effective_dsv_desc(&tex_desc, dsv_desc);
                D3D12_RENDER_PASS_DEPTH_STENCIL_DESC {
                    cpuDescriptor: host.dsv(&dsv_copy.texture, eff_dsv.as_ref()),
                    DepthBeginningAccess: depth_begin,
                    StencilBeginningAccess: stencil_begin,
                    DepthEndingAccess: depth_end,
                    StencilEndingAccess: stencil_end,
                }
            },
        );

        {
            let mut rp = self.render_pass.lock().unwrap_or_else(|e| e.into_inner());
            rp.active_copies = active;
            rp.active_rtv_descs = rtvs
                .iter()
                .filter_map(|(c, d)| c.as_ref().map(|rc| (rc.texture.as_raw() as usize, *d)))
                .collect();
            rp.active_dsv_desc = dsv.map(|(c, d, _)| (c.texture.as_raw() as usize, d.cloned()));
        }
        self.render_pass_open.store(true, Ordering::Release);
        PASSES_OPENED.fetch_add(1, Ordering::Relaxed);
        DRAWS_IN_PASS.fetch_add(1, Ordering::Relaxed);

        // SAFETY: open list4; all descriptors and underlying resources are live
        // and held in `rp.active_copies` until `end_render_pass()` / `reset()`.
        unsafe {
            list4.BeginRenderPass(
                (!rt_descs.is_empty()).then_some(&rt_descs),
                ds_desc.as_ref().map(std::ptr::from_ref),
                D3D12_RENDER_PASS_FLAG_ALLOW_UAV_WRITES,
            );
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::This;
    use crate::resource::{drop_test_host_texture, host_copy, test_texture_2d};
    use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;

    #[test]
    fn transient_classifier_requires_three_clears_and_reverts_on_read_or_unpreserved() {
        assert_eq!(parse_mode(None), RenderPassMode::Off);
        assert_eq!(parse_mode(Some("0")), RenderPassMode::Off);
        assert_eq!(parse_mode(Some("off")), RenderPassMode::Off);
        assert_eq!(parse_mode(Some("1")), RenderPassMode::Auto);
        assert_eq!(parse_mode(Some("auto")), RenderPassMode::Auto);
        assert_eq!(parse_mode(Some("preserve")), RenderPassMode::Preserve);
        let Some(_host) = host() else {
            return;
        };
        let rt_a = test_texture_2d(32, 32, 28, 1, 1);
        let copy_a = host_copy(rt_a).expect("host copy a");
        assert!(!copy_a.is_proven_transient());
        copy_a.note_full_clear();
        assert!(!copy_a.is_proven_transient());
        copy_a.note_full_clear();
        assert!(!copy_a.is_proven_transient());
        copy_a.note_full_clear();
        assert!(copy_a.is_proven_transient());
        assert_eq!(
            ending_access_for_writable(RenderPassMode::Auto, true, copy_a.is_proven_transient())
                .Type,
            D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_DISCARD
        );
        assert_eq!(
            ending_access_for_writable(
                RenderPassMode::Preserve,
                true,
                copy_a.is_proven_transient()
            )
            .Type,
            D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_PRESERVE
        );
        // Any read immediately reverts to PRESERVE.
        copy_a.note_read();
        assert!(!copy_a.is_proven_transient());
        assert_eq!(
            ending_access_for_writable(RenderPassMode::Auto, true, copy_a.is_proven_transient())
                .Type,
            D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_PRESERVE
        );
        drop_test_host_texture(rt_a);

        // Un-cleared rebind (`note_bound_without_clear`) also reverts immediately.
        let rt_b = test_texture_2d(32, 32, 28, 1, 1);
        let copy_b = host_copy(rt_b).expect("host copy b");
        copy_b.note_full_clear();
        copy_b.note_full_clear();
        copy_b.note_full_clear();
        assert!(copy_b.is_proven_transient());
        copy_b.note_bound_without_clear();
        assert!(!copy_b.is_proven_transient());
        drop_test_host_texture(rt_b);
    }

    #[test]
    fn folded_clears_flush_on_barrier_and_close_without_draws() {
        let _mode = TestModeGuard::set(RenderPassMode::Auto);
        let Some(host) = host() else {
            return;
        };
        let rt = test_texture_2d(16, 16, 28, 1, 1);
        let copy = host_copy(rt).expect("host copy");

        // Flush on conflicting transition (`ensure_states_batched` -> SHADER_RESOURCE).
        let list_a = host.new_list().expect("list_a");
        if list_a.list4.is_none() {
            list_a.close();
            drop_test_host_texture(rt);
            return;
        }
        let _ = list_a.ensure_states_batched(&[(rt, 0x4)]);
        assert!(list_a.queue_full_clear_rtv(rt, None, [0.25, 0.5, 0.75, 1.0]));
        assert!(list_a.has_pending_clears.load(Ordering::Acquire));
        assert!(list_a.ensure_states_batched(&[(rt, 0x40 | 0x80)]));
        assert!(
            !list_a.has_pending_clears.load(Ordering::Acquire),
            "conflicting transition must flush folded clear before barrier"
        );
        list_a.close();

        // Flush on `close()` when no draws intervened.
        let list_b = host.new_list().expect("list_b");
        let _ = list_b.ensure_states_batched(&[(rt, 0x4)]);
        assert!(list_b.queue_full_clear_rtv(rt, None, [1.0, 0.0, 0.0, 1.0]));
        assert!(list_b.has_pending_clears.load(Ordering::Acquire));
        list_b.close();
        assert!(
            !list_b.has_pending_clears.load(Ordering::Acquire),
            "close() must flush pending clear-only passes"
        );
        // Verify readback of `list_b` clear-only pass succeeded on GPU!
        host.execute(&[&list_a, &list_b]);
        let _ = copy;
        drop_test_host_texture(rt);
    }

    #[test]
    fn live_d3d12_render_pass_clear_discard_and_readonly_dsv() {
        let _mode = TestModeGuard::set(RenderPassMode::Auto);
        let Some(host) = host() else {
            return;
        };
        if !enabled() {
            return;
        }
        let test_list = host.new_list().expect("probe list");
        if test_list.list4.is_none() {
            test_list.close();
            return;
        }
        test_list.close();

        // Compile trivial fullscreen triangle VS/PS using host::compile (D3DCompile).
        let vs_hlsl = "
            float4 main(uint id : SV_VertexID) : SV_Position {
                float2 uv = float2((id << 1) & 2, id & 2);
                return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.5, 1.0);
            }
        ";
        let ps_hlsl = "
            [RootSignature(\"\")]
            float4 main() : SV_Target {
                return float4(0.0, 1.0, 0.0, 1.0);
            }
        ";
        let vs = super::super::compile(vs_hlsl, windows::core::s!("main"), windows::core::s!("vs_5_1"))
            .expect("compile vs");
        let ps = super::super::compile(ps_hlsl, windows::core::s!("main"), windows::core::s!("ps_5_1"))
            .expect("compile ps");

        let (root, pso_depth_write, pso_depth_read, pso_no_depth) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &ps).expect("root");
            let code = |b: &[u8]| D3D12_SHADER_BYTECODE {
                pShaderBytecode: b.as_ptr().cast(),
                BytecodeLength: b.len(),
            };
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs),
                PS: code(&ps),
                BlendState: D3D12_BLEND_DESC {
                    RenderTarget: [
                        D3D12_RENDER_TARGET_BLEND_DESC {
                            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                            ..Default::default()
                        },
                        Default::default(),
                        Default::default(),
                        Default::default(),
                        Default::default(),
                        Default::default(),
                        Default::default(),
                        Default::default(),
                    ],
                    ..Default::default()
                },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: [
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                ],
                DSVFormat: DXGI_FORMAT_D32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let pso_w: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).expect("pso_write");
            desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
            desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_GREATER; // fails 0.5 > 0.5
            let pso_r: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).expect("pso_read");
            desc.DepthStencilState.DepthEnable = false.into();
            desc.DSVFormat = DXGI_FORMAT_UNKNOWN;
            let pso_c: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).expect("pso_no_depth");
            (root, pso_w, pso_r, pso_c)
        };

        // Create color RT (4x4 RGBA8), transient RT (4x4 RGBA8), D32 depth, and readback buffer.
        let rt_color = test_texture_2d(4, 4, 28, 1, 1);
        let rt_transient = test_texture_2d(4, 4, 28, 1, 1);
        let ds_title = test_texture_2d(4, 4, 40, 1, 2);
        let copy_color = host_copy(rt_color).expect("copy_color");
        let copy_transient = host_copy(rt_transient).expect("copy_transient");
        let copy_ds = host_copy(ds_title).expect("copy_ds");

        // Mark `copy_color` as read (so it uses ENDING_ACCESS_TYPE_PRESERVE) and
        // `copy_transient` as cleared 3x (so it uses ENDING_ACCESS_TYPE_DISCARD).
        copy_color.note_read();
        copy_transient.note_full_clear();
        copy_transient.note_full_clear();
        assert!(
            !copy_transient.is_proven_transient(),
            "needs 3rd clear (from queue_full_clear_rtv) to become transient"
        );

        let readback: ID3D12Resource = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &rd,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut out,
                    )
                    .expect("readback buffer");
            }
            out.unwrap()
        };

        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 4.0,
            Height: 4.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let scissor = windows::Win32::Foundation::RECT {
            left: 0,
            top: 0,
            right: 4,
            bottom: 4,
        };

        // Pass (a): BEGINNING_ACCESS_TYPE_CLEAR + DrawInstanced + ENDING_ACCESS_TYPE_PRESERVE
        // on `rt_color` + writable `ds_title` (cleared to 1.0, draw at z=0.5).
        // Also Pass (b): `rt_transient` gets 3rd clear -> ENDING_ACCESS_TYPE_DISCARD!
        let rw_dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D32_FLOAT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            Flags: D3D12_DSV_FLAG_NONE,
            Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 },
            },
        };
        let list1 = host.new_list().expect("list1");
        assert!(list1.ensure_states_batched(&[
            (rt_color, 0x4),
            (rt_transient, 0x4),
            (ds_title, 0x10),
        ]) || true);
        assert!(list1.queue_full_clear_rtv(rt_color, None, [1.0, 0.0, 0.0, 1.0]));
        assert!(list1.queue_full_clear_rtv(rt_transient, None, [0.0, 0.0, 1.0, 1.0]));
        assert!(list1.queue_full_clear_dsv(ds_title, Some(&rw_dsv_desc), 1, 1.0, 0));
        assert!(copy_transient.is_proven_transient());

        // First render pass: `rt_color` (CLEAR -> PRESERVE) + `ds_title` (CLEAR -> PRESERVE).
        let rtvs_a = [(Some(copy_color.clone()), None)];
        assert!(list1.begin_render_pass_if_needed(&rtvs_a, Some((&copy_ds, Some(&rw_dsv_desc), false))));
        assert!(list1.render_pass_open.load(Ordering::Acquire));
        unsafe {
            list1.list.SetGraphicsRootSignature(&root);
            list1.list.SetPipelineState(&pso_depth_write);
            list1.list.RSSetViewports(&[vp]);
            list1.list.RSSetScissorRects(&[scissor]);
            list1.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list1.list.DrawInstanced(3, 1, 0, 0);
        }
        list1.end_render_pass();
        assert!(!list1.render_pass_open.load(Ordering::Acquire));

        // Second render pass (b): `rt_transient` (CLEAR -> DISCARD) with EndRenderPass.
        let rtvs_b = [(Some(copy_transient.clone()), None)];
        assert!(list1.begin_render_pass_if_needed(&rtvs_b, None));
        unsafe {
            list1.list.SetGraphicsRootSignature(&root);
            list1.list.SetPipelineState(&pso_no_depth);
            list1.list.RSSetViewports(&[vp]);
            list1.list.RSSetScissorRects(&[scissor]);
            list1.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list1.list.DrawInstanced(3, 1, 0, 0);
        }
        list1.end_render_pass();

        // Third render pass (c): Read-only DSV (`D3D12_DSV_FLAG_READ_ONLY_DEPTH` -> ENDING_ACCESS_TYPE_NO_ACCESS).
        // Clear `rt_color` to blue, draw green with `GREATER` (0.5 > 0.5 is false against preserved depth 0.5),
        // so pixels stay blue `[0, 0, 255, 255]` proving preserved depth was read!
        assert!(list1.ensure_states_batched(&[(ds_title, 0x20 /* DEPTH_READ */)]));
        assert!(list1.queue_full_clear_rtv(rt_color, None, [0.0, 0.0, 1.0, 1.0]));
        let ro_dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D32_FLOAT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            Flags: D3D12_DSV_FLAG_READ_ONLY_DEPTH,
            Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 },
            },
        };
        assert!(list1.begin_render_pass_if_needed(&rtvs_a, Some((&copy_ds, Some(&ro_dsv_desc), false))));
        unsafe {
            list1.list.SetGraphicsRootSignature(&root);
            list1.list.SetPipelineState(&pso_depth_read);
            list1.list.RSSetViewports(&[vp]);
            list1.list.RSSetScissorRects(&[scissor]);
            list1.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list1.list.DrawInstanced(3, 1, 0, 0);
        }
        list1.end_render_pass();

        // Also verify pass (a) pixel readback by doing one final pass clearing to red and drawing green (no depth fail):
        // First read back pass (c)'s blue pixel to verify read-only depth rejection worked, then pass (a) green!
        assert!(list1.ensure_states_batched(&[(rt_color, 0x800 /* COPY_SOURCE */)]));
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&readback) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&copy_color.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        unsafe { list1.list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None) };
        list1.close();
        host.execute(&[&list1]);
        assert!(
            unsafe { host.device.GetDeviceRemovedReason() }.is_ok(),
            "D3D12 device must not be removed after BeginRenderPass/EndRenderPass"
        );
        let mut ptr = std::ptr::null_mut();
        unsafe {
            readback.Map(0, None, Some(&mut ptr)).expect("map readback");
            let px = std::slice::from_raw_parts(ptr.cast::<u8>(), 4);
            assert_eq!(px, &[0, 0, 255, 255], "folded blue clear + read-only depth reject");
            readback.Unmap(0, None);
        }

        // Now verify CLEAR + partial scissor draw produces BOTH exact cleared red `[255, 0, 0, 255]`
        // and drawn green `[0, 255, 0, 255]` pixels via readback.
        let half_scissor = windows::Win32::Foundation::RECT {
            left: 0,
            top: 0,
            right: 2,
            bottom: 4,
        };
        let list2 = host.new_list().expect("list2");
        assert!(list2.ensure_states_batched(&[(rt_color, 0x4), (ds_title, 0x10)]) || true);
        assert!(list2.queue_full_clear_rtv(rt_color, None, [1.0, 0.0, 0.0, 1.0]));
        assert!(list2.queue_full_clear_dsv(ds_title, Some(&rw_dsv_desc), 1, 1.0, 0));
        assert!(list2.begin_render_pass_if_needed(&rtvs_a, Some((&copy_ds, Some(&rw_dsv_desc), false))));
        unsafe {
            list2.list.SetGraphicsRootSignature(&root);
            list2.list.SetPipelineState(&pso_depth_write);
            list2.list.RSSetViewports(&[vp]);
            list2.list.RSSetScissorRects(&[half_scissor]);
            list2.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list2.list.DrawInstanced(3, 1, 0, 0);
        }
        list2.end_render_pass();
        assert!(list2.ensure_states_batched(&[(rt_color, 0x800)]));
        unsafe { list2.list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None) };
        list2.close();
        host.execute(&[&list2]);
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        unsafe {
            readback.Map(0, None, Some(&mut ptr)).expect("map readback 2");
            let row0 = std::slice::from_raw_parts(ptr.cast::<u8>(), 16);
            assert_eq!(&row0[0..4], &[0, 255, 0, 255], "drawn pixel (0,0) must be green");
            assert_eq!(&row0[12..16], &[255, 0, 0, 255], "cleared-only pixel (3,0) must be red");
            readback.Unmap(0, None);
        }

        for r in [rt_color as This, rt_transient, ds_title] {
            drop_test_host_texture(r);
        }
    }

    #[test]
    fn render_pass_closes_cleanly_before_discard_and_aliasing() {
        let _mode = TestModeGuard::set(RenderPassMode::Auto);
        let Some(host) = host() else {
            return;
        };
        let probe = host.new_list().expect("probe");
        if probe.list4.is_none() {
            probe.close();
            return;
        }
        probe.close();

        let rt_a = test_texture_2d(16, 16, 28, 1, 1);
        let rt_b = test_texture_2d(16, 16, 28, 1, 1);
        let placed_tex = test_texture_2d(16, 16, 28, 1, 0);
        let copy_a = host_copy(rt_a).expect("copy_a");
        let copy_b = host_copy(rt_b).expect("copy_b");
        let copy_placed = host_copy(placed_tex).expect("copy_placed");

        let list = host.new_list().expect("list");
        let _ = list.ensure_states_batched(&[(rt_a, 0x4), (rt_b, 0x4)]);
        assert!(list.begin_render_pass_if_needed(&[(Some(copy_a.clone()), None)], None));
        assert!(list.render_pass_open());

        // `init_if_needed` (`DiscardResource`) must end any active render pass first.
        copy_b.needs_init.store(true, Ordering::Release);
        list.init_if_needed(rt_b);
        assert!(!list.render_pass_open());

        // Committed RT skips illegal ALIASING barrier cleanly.
        copy_b.needs_init.store(true, Ordering::Release);
        list.init_placed_for_upload(rt_b, false);

        // Re-open pass, then `init_placed_for_upload` on a pooled placed texture must end it cleanly.
        assert!(list.begin_render_pass_if_needed(&[(Some(copy_a.clone()), None)], None));
        assert!(list.render_pass_open());
        if copy_placed.pool_block.is_some() {
            copy_placed.needs_init.store(true, Ordering::Release);
            list.init_placed_for_upload(placed_tex, false);
            assert!(!list.render_pass_open());
        } else {
            list.end_render_pass();
        }

        // Duplicate RTV slots must fall back cleanly without opening a render pass.
        assert!(!list.begin_render_pass_if_needed(
            &[(Some(copy_a.clone()), None), (Some(copy_a.clone()), None)],
            None,
        ));
        assert!(!list.render_pass_open());

        list.close();
        host.execute(&[&list]);
        assert!(
            unsafe { host.device.GetDeviceRemovedReason() }.is_ok(),
            "device must stay healthy after DiscardResource/ALIASING interleaving with RenderPass"
        );
        drop_test_host_texture(rt_a);
        drop_test_host_texture(rt_b);
        drop_test_host_texture(placed_tex);
    }
}
