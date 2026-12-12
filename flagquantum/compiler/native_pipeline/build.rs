use std::env;

fn main() {
    if env::var_os("CARGO_FEATURE_WHEEL_MIMALLOC").is_none() {
        return;
    }
    if env::var("CARGO_CFG_TARGET_VENDOR").as_deref() != Ok("apple") {
        return;
    }
    let target = env::var("TARGET").expect("Cargo did not set TARGET");
    let flags = format!("CFLAGS_{target}");
    println!("cargo:rerun-if-env-changed={flags}");
    // Separate embedded mimalloc copies must have separate pthread keys.
    assert!(
        env::var(&flags).is_ok_and(|value| value.ends_with("-DMI_HAS_TLS_SLOT=0")),
        "wheel-mimalloc on Apple requires {flags} to end with -DMI_HAS_TLS_SLOT=0"
    );
}
