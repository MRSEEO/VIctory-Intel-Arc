use std::process::Command;

use victory_shader::emit;

#[test]
fn runtime_mask_applies_the_same_filter_to_decimal_and_hex() {
    // Re-enter in a fresh process so each case reads its own OnceLock value.
    if let Ok(expected) = std::env::var("VICTORY_TEST_EXPECTED_SHADER_OPT") {
        let effective: u32 = expected.parse().unwrap();
        assert_eq!(emit::shader_opt(), effective);
        let key = emit::translation_discriminators();
        assert_eq!(key[2], effective);
        assert_eq!(key[1] & (1 << 9), 0, "WIDE_CS_ONLY is inactive with WIDE masked off");
        return;
    }

    for (requested, effective) in [("127", "63"), ("0x7f", "63"), ("0x40", "0"), ("invalid", "63")] {
        let output = Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("runtime_mask_applies_the_same_filter_to_decimal_and_hex")
            .env("VICTORY_SHADER_OPT", requested)
            .env("VICTORY_WIDE_CS_ONLY", "1")
            .env("VICTORY_TEST_EXPECTED_SHADER_OPT", effective)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "requested {requested}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}
