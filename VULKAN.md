# Phira Vulkan

本分支在 Android、Windows 和桌面 Linux 使用 wgpu 的 Vulkan 后端。应用名为 Phira Vulkan，安卓包名为 `org.phira.vulkan`，可以与原版共存。安装包只含 `arm64-v8a`，需要 Android 7.0 或更新版本以及可用的 Vulkan 图形驱动。游戏不会自动退回 OpenGL。

## 在 Windows 构建 APK

已验证的构建环境为 PowerShell 7、Rust stable、JDK 21、Android SDK Command-line Tools、Build Tools 36.0.0、NDK 27.2.12479018 和 CMake 3.22.1。SDK 还需安装一个 Android 平台。首次构建时，Cargo 获取项目依赖及上游的 FFmpeg 静态库，打包脚本通过 GitHub CLI 下载 [Phira 0.8.3 的 ARM64 APK](https://github.com/TeamFlos/phira/releases/tag/v0.8.3)。如果本机已有该文件，可通过 `-BaseApk` 指定路径。

```powershell
rustup target add aarch64-linux-android --toolchain stable
./scripts/build-android-vulkan.ps1 -Sdk C:\Android\Sdk
```

生成的安装包位于 `dist/Phira-Vulkan-arm64-v8a.apk`。打包脚本复用上游 APK 的 Android Activity、资源、DEX 和 C++ 运行库，替换 `libphira.so`，更新应用标识、权限、Provider 和 Vulkan 需求。脚本检查 APK 签名、16 KiB 对齐及启动入口。只需要重新打包时可运行 `scripts/package-android-vulkan.ps1`。

默认缓存目录为 `$env:LOCALAPPDATA/PhiraVulkan/android`，可用 `-CacheDir` 指定。该目录下的 `phira-vulkan-debug.p12` 是自动生成的本地调试密钥。保留它便于覆盖安装后续测试版。请勿提交密钥或将它用于分发签名。

## 安装与验证

```powershell
adb devices -l
$serial = '填入目标设备序列号'
adb -s $serial install -r dist/Phira-Vulkan-arm64-v8a.apk
adb -s $serial shell am start -W -n org.phira.vulkan/org.flos.phira.MainActivity
adb -s $serial logcat -d -s Phira:I | Select-String 'Phira renderer: Vulkan'
```

启动后检查日志中的设备名。进入本地曲库导入含视频的谱面，检查视频、音符、粒子、文字及判定线的位置，并确认切到后台再恢复后可以继续操作。

```powershell
cargo +stable test --locked -p phira -p prpr --lib --features video
cargo +stable test --locked -p miniquad --lib
# 在具有 Vulkan 设备的环境中额外验证 MSAA、裁剪、绘制顺序和像素读回
cargo +stable test --locked -p miniquad --lib -- --include-ignored
```

## 实现范围

- `vendor/miniquad` 基于 [Mivik/prpr-miniquad 138679c](https://github.com/Mivik/prpr-miniquad/tree/138679c)，保留原 MIT / Apache-2.0 许可证。工作区的 Cargo patch 让 macroquad 和 prpr 共用同一份渲染上下文。
- `src/vk` 负责 Vulkan 设备、窗口呈现、纹理、模板缓冲、MSAA 和后处理。离屏目标保留原有纹理坐标方向，呈现时翻转一次。视频亮度与色度平面各用一张 R8 纹理。
- 着色器转换覆盖游戏内置材质及常用 GLSL ES 1.00 谱面写法。第三方着色器使用特殊预处理、扩展指令或不受支持的 GLSL 语法时可能无法加载。
- 其他平台沿用上游图形后端。此构建使用公开源码，没有启用上游私有构建选项。
