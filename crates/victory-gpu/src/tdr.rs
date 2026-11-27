//! Windows Timeout Detection and Recovery (TDR) registry audit for the host GPU.
//!
//! Logged once during host device creation so every run documents whether standard
//! 2-second Windows WDDM TDR is active (and warns if `TdrLevel` is 0 or 1, which
//! freezes the desktop or BSODs instead of producing a clean DRED/Breadcrumbs dump).

use windows_sys::Win32::Foundation::ERROR_SUCCESS;
use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RegGetValueW};

const KEY: &str = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers";

/// Windows GPU TDR registry values (`None` means Windows default: level=3, delay=2s, ddi_delay=5s).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tdr {
    pub(crate) level: Option<u32>,
    pub(crate) delay: Option<u32>,
    pub(crate) ddi_delay: Option<u32>,
}

impl Tdr {
    pub(crate) fn read() -> Self {
        Tdr {
            level: dword("TdrLevel"),
            delay: dword("TdrDelay"),
            ddi_delay: dword("TdrDdiDelay"),
        }
    }

    pub(crate) fn warning(&self) -> Option<&'static str> {
        match self.level {
            Some(0) => Some(
                "TdrLevel is 0: Windows never resets a hung GPU, so a GPU hang freezes \
                 the whole desktop instead of producing a DRED/Breadcrumbs device removal; \
                 restore TdrLevel=3 (default) and rely on world-entry single-submit",
            ),
            Some(1) => Some(
                "TdrLevel is 1: a GPU timeout triggers a bugcheck (BSOD) instead of \
                 clean device removal; restore TdrLevel=3 (default)",
            ),
            _ => None,
        }
    }
}

fn dword(name: &str) -> Option<u32> {
    let key = wide(KEY);
    let name = wide(name);
    let mut value = 0u32;
    let mut size = size_of::<u32>() as u32;
    // SAFETY: NUL-terminated UTF-16 strings and valid output buffer.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            (&raw mut value).cast(),
            &mut size,
        )
    };
    (status == ERROR_SUCCESS).then_some(value)
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn shown(value: Option<u32>, default_label: &str) -> String {
    value.map_or_else(|| default_label.to_owned(), |v| v.to_string())
}

/// Logs Windows TDR registry values once at host startup.
pub(crate) fn log() {
    let tdr = Tdr::read();
    tracing::info!(
        level = %shown(tdr.level, "default(3)"),
        delay_s = %shown(tdr.delay, "default(2)"),
        ddi_delay_s = %shown(tdr.ddi_delay, "default(5)"),
        "Windows GPU TDR settings"
    );
    if let Some(warning) = tdr.warning() {
        tracing::warn!("{warning}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_and_bugcheck_warn_while_default_and_recovery_do_not() {
        assert!(Tdr { level: Some(0), ..Default::default() }.warning().is_some());
        assert!(Tdr { level: Some(1), ..Default::default() }.warning().is_some());
        for l in [None, Some(2), Some(3)] {
            assert_eq!(Tdr { level: l, ..Default::default() }.warning(), None);
        }
    }

    #[test]
    fn missing_registry_value_returns_none() {
        assert_eq!(dword("VictoryTestNoSuchTdrValue"), None);
    }
}
