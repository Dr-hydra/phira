use std::env;

fn main() {
    let target = env::var("TARGET").unwrap_or_else(|e| panic!("{}", e));

    println!("cargo:rustc-check-cfg=cfg(miniquad_vulkan)");
    if matches!(env::var("CARGO_CFG_TARGET_OS").as_deref(), Ok("windows" | "android" | "linux"))
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("ohos")
    {
        println!("cargo:rustc-cfg=miniquad_vulkan");
    }

    if target.contains("darwin") {
        println!("cargo:rustc-link-lib=framework=OpenGL");
    }

    if target.contains("ios") {
        println!("cargo:rustc-link-lib=framework=OpenGLES");
    }
    //ohos uses napi_build_ohos to make a napi module
    #[cfg(target_env = "ohos")]
    napi_build_ohos::setup();
}
