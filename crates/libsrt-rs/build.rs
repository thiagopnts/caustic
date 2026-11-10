//! Compiles the header-checked bridge to the system libsrt library.

fn main() {
    if std::env::var_os("CARGO_FEATURE_RUNTIME").is_none() {
        return;
    }
    let library = pkg_config::Config::new()
        .atleast_version("1.5")
        .probe("srt")
        .expect("libsrt-rs requires libsrt >= 1.5 development headers and pkg-config");
    cc::Build::new()
        .file("native/shim.c")
        .includes(&library.include_paths)
        .warnings(true)
        .compile("caustic_srt_shim");
    emit_dependencies();
}

#[allow(clippy::print_stdout)]
fn emit_dependencies() {
    println!("cargo:rerun-if-changed=native/shim.c");
    println!("cargo:rerun-if-changed=native/shim.h");
}
