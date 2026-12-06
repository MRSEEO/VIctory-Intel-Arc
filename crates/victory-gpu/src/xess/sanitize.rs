//! Pre-XeSS HDR FP16 input sanitizer (`VICTORY_XESS_SANITIZE=1`, default on).
//!
//! Clamps `NaN`, `+/-Inf`, negative channels, and >FP16 values (`> 65000.0`) on
//! `R16G16B16A16_FLOAT` / `R11G11B10_FLOAT` color inputs before `xessD3D12Execute`
//! so isolated invalid texels cannot poison 4x4/8x8 XMX blocks.

use std::collections::HashMap;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Error, Interface, Result, s};

use crate::host::{HostList, host, transition};

const SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0), UAV(u0)), RootConstants(num32BitConstants=2, b0)"
Texture2D<float4> src : register(t0);
RWTexture2D<float4> dst : register(u0);
cbuffer Extent : register(b0) { uint width; uint height; }

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
    float4 c = src.Load(int3(id.xy, 0));
    uint4 bits = asuint(c);
    // Bit-mask IEEE-754 float32 exponent bits instead of `isnan`/`isinf` so fast-math cannot fold it out.
    bool4 finite = (bits & 0x7F800000u) != 0x7F800000u;
    c = float4(
        finite.x ? clamp(c.x, 0.0, 65000.0) : 0.0,
        finite.y ? clamp(c.y, 0.0, 65000.0) : 0.0,
        finite.z ? clamp(c.z, 0.0, 65000.0) : 0.0,
        finite.w ? clamp(c.w, 0.0, 1.0) : 1.0
    );
    dst[id.xy] = c;
}
"#;

pub(crate) fn parse_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("VICTORY_XESS_SANITIZE").ok().as_deref()))
}

struct Pipeline {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

// SAFETY: immutable D3D12 root signature and compute PSO are free-threaded.
unsafe impl Send for Pipeline {}
// SAFETY: as above.
unsafe impl Sync for Pipeline {}

fn pipeline() -> Option<&'static Pipeline> {
    static PIPELINE: OnceLock<Option<Pipeline>> = OnceLock::new();
    PIPELINE
        .get_or_init(|| match make_pipeline() {
            Ok(p) => Some(p),
            Err(error) => {
                tracing::warn!(%error, "xess-sr: could not create HDR color sanitizer pipeline");
                None
            }
        })
        .as_ref()
}

fn compile_shader() -> Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: static HLSL source string and valid output blob pointers.
    let res = unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("xess-sanitize"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(error) = res {
        if let Some(errors) = errors {
            // SAFETY: compiler error blob owns its bytes.
            let text = unsafe {
                std::slice::from_raw_parts(errors.GetBufferPointer().cast(), errors.GetBufferSize())
            };
            tracing::warn!(message = %String::from_utf8_lossy(text), "xess-sr: sanitizer shader compile failed");
        }
        return Err(error);
    }
    code.ok_or_else(Error::empty)
}

fn make_pipeline() -> Result<Pipeline> {
    let device = &host().ok_or_else(Error::empty)?.device;
    let code = compile_shader()?;
    // SAFETY: valid compiled root signature + CS bytecode.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pipeline = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Pipeline { root, pipeline })
    }
}

pub(crate) fn hdr_srv_format(fmt: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match fmt {
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => {
            Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        }
        DXGI_FORMAT_R11G11B10_FLOAT => Some(DXGI_FORMAT_R11G11B10_FLOAT),
        DXGI_FORMAT_R32G32B32A32_FLOAT | DXGI_FORMAT_R32G32B32A32_TYPELESS => {
            Some(DXGI_FORMAT_R32G32B32A32_FLOAT)
        }
        _ => None,
    }
}

struct CachedHeap {
    input: ID3D12Resource,
    heap: ID3D12DescriptorHeap,
}

const MAX_CACHED_HEAPS: usize = 16;

pub(crate) struct Scratch {
    tex: ID3D12Resource,
    width: u32,
    height: u32,
    heaps: HashMap<(usize, i32), CachedHeap>,
}

impl Scratch {
    fn allocate(width: u32, height: u32) -> Result<Self> {
        let device = &host().ok_or_else(Error::empty)?.device;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: valid 2D UAV resource created directly in `UNORDERED_ACCESS` (ULC clean).
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut tex,
            )?;
        }
        Ok(Self {
            tex: tex.ok_or_else(Error::empty)?,
            width,
            height,
            heaps: HashMap::new(),
        })
    }

    fn heap_for(
        &mut self,
        device: &ID3D12Device,
        input: &ID3D12Resource,
        srv_fmt: DXGI_FORMAT,
    ) -> Result<&CachedHeap> {
        let key = (input.as_raw() as usize, srv_fmt.0);
        if !self.heaps.contains_key(&key) {
            if self.heaps.len() >= MAX_CACHED_HEAPS {
                self.heaps.clear();
            }
            // SAFETY: creates a small 2-descriptor shader-visible heap for `[SRV(src), UAV(dst)]`.
            let heap: ID3D12DescriptorHeap = unsafe {
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })?
            };
            let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: srv_fmt,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    },
                },
            };
            // SAFETY: `input` and `self.tex` are live 2D textures matching these view descriptors.
            unsafe {
                let step = device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                let at = heap.GetCPUDescriptorHandleForHeapStart();
                device.CreateShaderResourceView(input, Some(&srv_desc), at);
                device.CreateUnorderedAccessView(
                    &self.tex,
                    None,
                    None,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: at.ptr + step as usize,
                    },
                );
            }
            self.heaps.insert(key, CachedHeap { input: input.clone(), heap });
        }
        Ok(&self.heaps[&key])
    }
}

/// Sanitizes `color_tex` (assumed in `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`) into an
/// internal `R16G16B16A16_FLOAT` scratch texture and transitions that scratch texture to
/// `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE` for XeSS. Caller MUST call
/// [`restore_uav`] after `xessD3D12Execute`.
pub(crate) fn record_color<'a>(
    list: &HostList,
    slot: &'a mut Option<Scratch>,
    color_tex: &ID3D12Resource,
    render_size: [u32; 2],
) -> Option<&'a ID3D12Resource> {
    if !enabled() {
        return None;
    }
    let pipe = pipeline()?;
    let device = &host()?.device;
    // SAFETY: live D3D12 color texture resource.
    let desc = unsafe { color_tex.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1 {
        return None;
    }
    let srv_fmt = hdr_srv_format(desc.Format)?;
    let tex_w = desc.Width as u32;
    let tex_h = desc.Height;
    let dispatch_w = render_size[0].min(tex_w);
    let dispatch_h = render_size[1].min(tex_h);
    if dispatch_w == 0 || dispatch_h == 0 {
        return None;
    }

    let needs_alloc = slot
        .as_ref()
        .is_none_or(|s| s.width != tex_w || s.height != tex_h);
    if needs_alloc {
        match Scratch::allocate(tex_w, tex_h) {
            Ok(new_scratch) => *slot = Some(new_scratch),
            Err(error) => {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    tracing::warn!(%error, tex_w, tex_h, "xess-sr: sanitizer scratch allocation failed");
                });
                return None;
            }
        }
    }

    let scratch = slot.as_mut()?;
    let heap = match scratch.heap_for(device, color_tex, srv_fmt) {
        Ok(entry) => {
            list.keep(&entry.input);
            entry.heap.clone()
        }
        Err(error) => {
            tracing::warn!(%error, "xess-sr: sanitizer descriptor heap creation failed");
            return None;
        }
    };

    list.end_render_pass();
    list.flush_pending_clears();
    list.flush_buffer_barriers();
    list.keep(&scratch.tex);
    list.keep(&heap);

    let constants = [dispatch_w, dispatch_h];
    let gpu_ev = list.prof_gpu_begin(crate::profiler::GpuOpKey::HostXessSanitize);
    // SAFETY: open host command list; `color_tex` is in `NON_PIXEL_SHADER_RESOURCE` and
    // `scratch.tex` enters in `UNORDERED_ACCESS`, then transitions directly to `NON_PIXEL_SHADER_RESOURCE`.
    unsafe {
        let l = &list.list;
        l.SetDescriptorHeaps(&[Some(heap.clone())]);
        l.SetComputeRootSignature(&pipe.root);
        l.SetPipelineState(&pipe.pipeline);
        l.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
        l.SetComputeRoot32BitConstants(1, 2, constants.as_ptr().cast(), 0);
        l.Dispatch(dispatch_w.div_ceil(8), dispatch_h.div_ceil(8), 1);
        l.ResourceBarrier(&[transition(
            &scratch.tex,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )]);
    }
    list.prof_gpu_end(gpu_ev);

    Some(&scratch.tex)
}

/// Restores the sanitized scratch texture from `NON_PIXEL_SHADER_RESOURCE` back to
/// `UNORDERED_ACCESS` after `xessD3D12Execute` without crossing `COMMON`.
pub(crate) fn restore_uav(list: &HostList, tex: &ID3D12Resource) {
    list.end_render_pass();
    list.flush_pending_clears();
    list.flush_buffer_barriers();
    // SAFETY: `tex` was transitioned to `NON_PIXEL_SHADER_RESOURCE` by `record_color`.
    unsafe {
        list.list.ResourceBarrier(&[transition(
            tex,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_heap_cache_owns_its_input_and_stays_bounded() {
        let Some(host) = host() else { return };
        let mut scratch = Scratch::allocate(16, 16).unwrap();
        let input = Scratch::allocate(16, 16).unwrap().tex;
        let format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let entry = scratch.heap_for(&host.device, &input, format).unwrap();
        assert_eq!(entry.input.as_raw(), input.as_raw());
        let heap = entry.heap.clone();
        assert_eq!(scratch.heap_for(&host.device, &input, format).unwrap().heap.as_raw(), heap.as_raw());
        for _ in 0..MAX_CACHED_HEAPS {
            let input = Scratch::allocate(16, 16).unwrap().tex;
            scratch.heap_for(&host.device, &input, format).unwrap();
        }
        assert_eq!(scratch.heaps.len(), 1);
        assert_ne!(scratch.heap_for(&host.device, &input, format).unwrap().heap.as_raw(), heap.as_raw());
    }

    #[test]
    fn sanitize_flag_defaults_on_and_honors_disable() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("true")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("false")));
    }

    #[test]
    fn hdr_srv_format_accepts_float_and_typeless_hdr_only() {
        assert_eq!(
            hdr_srv_format(DXGI_FORMAT_R16G16B16A16_FLOAT),
            Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        );
        assert_eq!(
            hdr_srv_format(DXGI_FORMAT_R16G16B16A16_TYPELESS),
            Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        );
        assert_eq!(
            hdr_srv_format(DXGI_FORMAT_R11G11B10_FLOAT),
            Some(DXGI_FORMAT_R11G11B10_FLOAT)
        );
        assert_eq!(hdr_srv_format(DXGI_FORMAT_R8G8B8A8_UNORM), None);
    }

    #[test]
    fn hdr_sanitizer_shader_compiles() {
        let code = compile_shader().expect("xess sanitizer cs_5_1 shader must compile");
        // SAFETY: valid compiled blob.
        let len = unsafe { code.GetBufferSize() };
        assert!(len > 0);
    }
}
