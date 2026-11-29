//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures). What may and may not be stored here
//! is defined in docs/asset-policy.md.

pub mod cityhash;
pub mod pipelines;
pub mod sgd5;
pub mod shaderpack;

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// Changes to its code made before it is mapped.
    pub patches: &'static [CodePatch],
}

/// A change to title code: at `rva`, the bytes `expect` (a short signature
/// checked before anything is written) become `write`.
#[derive(Debug, Clone, Copy)]
pub struct CodePatch {
    /// Our name for it, as logged.
    pub name: &'static str,
    pub rva: u32,
    pub expect: &'static [u8],
    pub write: &'static [u8],
}

/// Builds we know. `VICTORY_TITLE_PATCHES=0` applies none of their patches.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    patches: &[
        // The title's hang watchdog: a loop over 64 slots of threads'
        // last check-in times that, when a tunable (hash 0x89AEE1D6) says
        // it is on and a thread has been quiet past its limit, calls the
        // fatal error that writes 0x4D8BD421 to address 0 (+0x23cf683: an
        // access violation in the title's own code). Where frames take a
        // second or more and pipelines compile for seconds, a thread is
        // quiet that long sooner or later: on an Arc A750 it ended runs
        // after 43 s, 46 s, 9 and 18 minutes. The tunable's test
        // (`test al, al; je`) jumps always: the limit is never checked.
        CodePatch {
            name: "hang watchdog off",
            rva: 0x221_5bd4,
            expect: &[0x84, 0xc0, 0x74, 0x06],
            write: &[0x84, 0xc0, 0xeb, 0x06],
        },
        // And its main-loop heartbeat: once a second (a 1000 ms sleep) it
        // looks whether the main loop's time stamp moved, and after 30
        // looks without (`dec ebp; je` to the same fatal error) it ends the
        // title; at 1-2 fps a pipeline compile or a GPU stall holds the
        // main loop that long. The count is no longer taken down (`dec ebp;
        // je` become no-ops), in both forms of the loop.
        CodePatch {
            name: "hang watchdog off (main loop, 30 s)",
            rva: 0x221_5c6e,
            expect: &[0xff, 0xcd, 0x74, 0x04],
            write: &[0x66, 0x90, 0x66, 0x90],
        },
        CodePatch {
            name: "hang watchdog off (main loop, 30 s, second form)",
            rva: 0x221_5d82,
            expect: &[0xff, 0xcd, 0x74, 0x04],
            write: &[0x66, 0x90, 0x66, 0x90],
        },
    ],
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}
